"""dynamiqs adapter evidence on a visible CUDA device."""

import importlib.util
import json
import logging
import os
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tomli_w

from entanglix.engines import (
    Carrier,
    EvolutionInput,
    EvolutionInputError,
    QuTiPIntegrator,
    RotatingFrame,
    dynamiqs_jax,
)
from entanglix.engines.dynamiqs_jax import DynamiqsIntegrator, _qarrays, _stored
from entanglix.models import TensorTerm, load_system

ROOT = Path(__file__).resolve().parents[1] / "examples"
CACHE_SETTING = "JAX_COMPILATION_CACHE_DIR"


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("piecewise", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_dynamiqs_mixed_controls_and_carriers_reuse_compilation(
    opened, piecewise, device, caplog, record_property
):
    jax = pytest.importorskip("jax")
    system = load_system(ROOT / "two-level/system.toml")
    z = np.diag([1.0, -1.0]).astype(complex)
    system = replace(
        system,
        drive_terms={**system.drive_terms, "z_drive": (TensorTerm(1, (z,)),)},
        dissipator_terms={"relaxation": (system.operator_terms["lower"], 0.1)} if opened else {},
    )
    values = np.array([0.08, -0.03, 0.06]) if piecewise else 0.08
    request = EvolutionInput(
        np.array([1, 1j]) / np.sqrt(2),
        np.linspace(0.17, 2.17, 4),
        {"excited": (TensorTerm(1, (np.diag([0.0, 1.0]),)),)},
        {"x_drive": values, "z_drive": 0.017},
        carriers={"x_drive": Carrier(0.27, 0.31)},
    )
    engine = DynamiqsIntegrator(device)
    actual = engine.evolve(system, request)
    reference = QuTiPIntegrator().evolve(system, request)
    assert max(np.linalg.norm(a - b) for a, b in zip(actual.states, reference.states)) < 1e-7
    np.testing.assert_allclose(
        actual.expectations["excited"], reference.expectations["excited"], atol=1e-7
    )
    # Change numeric values and dictionary order while preserving the array shapes.
    repeated = replace(
        request,
        drive_amplitudes_ghz={"z_drive": 0.018, "x_drive": values * 0.9},
        carriers={"x_drive": Carrier(0.28, 0.32)},
    )
    with caplog.at_level(logging.WARNING), jax.log_compiles(True):
        engine.evolve(system, repeated)
        engine.evolve_jax(system, repeated).states.block_until_ready()
    assert not [record.message for record in caplog.records if "Compiling " in record.message]
    record_property("device", actual.device)
    record_property("device_kind", actual.diagnostics["device_kind"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_dynamiqs_jitted_carrier_gradient_with_traced_scalar_control(device):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    system = load_system(ROOT / "two-level/system.toml")
    z = np.diag([1.0, -1.0]).astype(complex)
    system = replace(
        system,
        drive_terms={**system.drive_terms, "z_drive": (TensorTerm(1, (z,)),)},
    )
    request = EvolutionInput(
        np.array([1, 1j]) / np.sqrt(2),
        np.linspace(0.13, 1.13, 4),
        {"excited": (TensorTerm(1, (np.diag([0.0, 1.0]),)),)},
        carriers={"x_drive": Carrier(0.37, 0.29)},
    )
    engine = DynamiqsIntegrator(device)

    def objective(intervals, scalar):
        return (
            engine.evolve_jax(
                system, request, drive_amplitudes_ghz={"x_drive": intervals, "z_drive": scalar}
            )
            .expectations["excited"][-1]
            .real
        )

    controls = np.array([0.08, 0.11, -0.04])
    value, (gradient, scalar_gradient) = jax.jit(jax.value_and_grad(objective, argnums=(0, 1)))(
        jnp.asarray(controls), jnp.asarray(0.02)
    )
    flat = np.r_[controls, 0.02]
    expected = []
    for index in range(len(flat)):
        displacement = np.zeros_like(flat)
        displacement[index] = 1e-5
        values = []
        for candidate in (flat + displacement, flat - displacement):
            result = QuTiPIntegrator().evolve(
                system,
                replace(
                    request,
                    drive_amplitudes_ghz={"x_drive": candidate[:3], "z_drive": candidate[3]},
                ),
            )
            values.append(result.expectations["excited"][-1].real)
        expected.append((values[0] - values[1]) / 2e-5)
    np.testing.assert_allclose(
        np.r_[np.asarray(gradient), float(scalar_gradient)], expected, rtol=1e-4, atol=1e-6
    )
    assert np.isfinite(float(value))


@pytest.mark.parametrize("zero", ["neither", "hamiltonian", "drive"])
def test_operators_kept_by_diagonals_evolve_and_differentiate(zero):
    """A zero operator stores no diagonal, so it is given one."""
    jax = pytest.importorskip("jax")
    dynamiqs = pytest.importorskip("dynamiqs")
    system = load_system(ROOT / "lossy-oscillator/system.toml")
    none = (TensorTerm(0, (None,)),)
    if zero == "hamiltonian":
        system = replace(system, hamiltonian_terms=none)
    if zero == "drive":
        system = replace(system, drive_terms={"position_drive": none})
    operators = [system.hamiltonian_ghz, system.drives["position_drive"]]
    [stored] = _stored([operators])
    for array, operator in zip(_qarrays(stored, system.dimensions), operators, strict=True):
        assert array.layout is dynamiqs.dia
        np.testing.assert_allclose(np.asarray(array.to_jax()), operator.full(), atol=1e-14)
    request = EvolutionInput(
        np.eye(6)[1],
        np.linspace(0, 2, 3),
        {"n": (TensorTerm(1, (np.diag(np.arange(6.0)),)),)},
        {"position_drive": 0.05},
    )
    engine = DynamiqsIntegrator("cpu")
    actual, reference = engine.evolve(system, request), QuTiPIntegrator().evolve(system, request)
    np.testing.assert_allclose(actual.expectations["n"], reference.expectations["n"], atol=1e-7)

    def objective(amplitude):
        result = engine.evolve_jax(
            system, request, drive_amplitudes_ghz={"position_drive": amplitude}
        )
        return result.expectations["n"][-1].real

    gradient = float(jax.grad(objective)(0.05))
    assert (gradient == 0) == (zero == "drive") and np.isfinite(gradient)


@pytest.mark.parametrize("piecewise", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_drive_gradient_through_evolution(device, piecewise, record_property):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    jax.config.update("jax_enable_x64", True)
    system = load_system(ROOT / "two-level/system.toml")
    zero = np.zeros((2, 2), dtype=complex)
    system = replace(
        system,
        hamiltonian_terms=(TensorTerm(1, (zero,)),),
        dissipator_terms={"relaxation": (system.operator_terms["lower"], 0.3)} if piecewise else {},
    )
    request = EvolutionInput(
        np.array([1, 0]), np.linspace(0, 1, 3), {"excited": (TensorTerm(1, (np.diag([0, 1]),)),)}
    )
    engine = DynamiqsIntegrator(device_kind=device)

    def objective(amplitude):
        return (
            engine.evolve_jax(system, request, drive_amplitudes_ghz={"x_drive": amplitude})
            .expectations["excited"][-1]
            .real
        )

    amplitude = jnp.array([0.08, 0.13]) if piecewise else jnp.array(0.1)
    value, derivative = jax.value_and_grad(objective)(amplitude)
    derivative = np.asarray(derivative)
    assert np.all(np.abs(derivative) > 1e-3)
    errors = []
    for epsilon in (1e-3, 1e-4):
        finite = []
        for index in range(amplitude.size):
            displacement = np.zeros(amplitude.shape)
            displacement.flat[index] = epsilon
            values = []
            for control in (
                np.asarray(amplitude) + displacement,
                np.asarray(amplitude) - displacement,
            ):
                result = QuTiPIntegrator().evolve(
                    system, replace(request, drive_amplitudes_ghz={"x_drive": control})
                )
                values.append(result.expectations["excited"][-1].real)
            finite.append((values[0] - values[1]) / (2 * epsilon))
        finite = np.asarray(finite).reshape(amplitude.shape)
        np.testing.assert_allclose(derivative, finite, rtol=1e-4, atol=1e-6)
        errors.append(float(np.max(np.abs(derivative - finite))))
    if not piecewise:
        analytic = 2 * np.pi * np.sin(4 * np.pi * float(amplitude))
        np.testing.assert_allclose(derivative, analytic, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(value, np.sin(2 * np.pi * float(amplitude)) ** 2, atol=1e-8)
    assert engine.capabilities().differentiable
    record_property("gradient_fd_max_error", max(errors))
    record_property("gradient_units", "expectation/GHz")
    record_property("device", "cuda" if device == "gpu" else "cpu")
    record_property("gradient_dtype", str(derivative.dtype))


def readouts(ng, coupling, **changes):
    """The readout example at each offset charge and coupling."""
    document = tomllib.loads((ROOT / "readout/system.toml").read_text())
    systems = []
    for charge, strength in zip(ng, coupling, strict=True):
        document["model"]["subsystems"][0]["ng"] = charge
        document["model"]["interactions"][0]["coefficient"]["value"] = strength
        content = tomli_w.dumps(document).encode()
        system = load_system(ROOT / "readout/system.toml", content=content)
        systems.append(replace(system, **changes))
    return systems


def readout_request(system, drive, **changes):
    ket = np.zeros(system.dimensions, dtype=complex)
    ket[0, 0] = ket[1, 0] = 2**-0.5
    request = EvolutionInput(
        ket.ravel(),
        np.linspace(0, 4, 5),
        {"photons": system.operator_terms["r.number"]},
        {"readout": drive},
        carriers={"readout": Carrier(7.0)},
        frame=RotatingFrame({"q": 7.0, "r": 7.0}, True),
        final_only=True,
    )
    return replace(request, **changes)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "case", ["last state", "every state", "one value per interval", "lab", "kets"]
)
def test_a_batch_agrees_with_separate_solves(case, device):
    """At ng = 0 the charge operator lacks diagonals that it has elsewhere."""
    pytest.importorskip("dynamiqs")
    lossless = {"dissipator_terms": {}} if case == "kets" else {}
    systems = readouts([0.0, 0.2, 0.5], [0.075, 0.0, 0.075], **lossless)
    charges = [
        _stored([[system.drives["readout"], system.hamiltonian_ghz]])[0][1] for system in systems
    ]
    assert len(set(map(len, charges))) > 1
    drives, changes = [0.0, 0.01, 0.02], {}
    if case == "every state":
        changes = {"final_only": False}
    if case == "one value per interval":
        drives = [np.linspace(0, drive, 4) for drive in drives]
    if case == "lab":
        changes = {"frame": None, "times_ns": np.linspace(0, 1, 3)}
    if case == "kets":
        changes = {"kets": True}
    members = [
        (system, readout_request(system, drive, **changes))
        for system, drive in zip(systems, drives, strict=True)
    ]
    engine = DynamiqsIntegrator(device)
    results = engine.evolve_batch(members)
    for result, member in zip(results, members, strict=True):
        alone = engine.evolve(*member)
        assert len(result.states) == len(alone.states)
        np.testing.assert_allclose(result.states, alone.states, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            result.expectations["photons"], alone.expectations["photons"], rtol=0, atol=1e-9
        )
        for name in ("times_ns", "states", "expectations"):
            object.__setattr__(result, name, None), object.__setattr__(alone, name, None)
        assert result == alone


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_later_batches_reuse_compilation(device, caplog, monkeypatch):
    """A smaller batch is filled up, and diagonals that it lacks are kept as zeros."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    monkeypatch.setattr(dynamiqs_jax, "_earlier_batches", {})
    systems = readouts([0.2, 0.3, 0.1, 0.0, 0.5], [0.075] * 5)
    members = [(system, readout_request(system, 0.01)) for system in systems]
    engine = DynamiqsIntegrator(device)
    engine.evolve_batch(members[:3])
    with caplog.at_level(logging.WARNING), jax.log_compiles(True):
        results = engine.evolve_batch(members[3:]) + engine.evolve_batch(members[4:])
    assert not [record.message for record in caplog.records if "Compiling " in record.message]
    assert len(results) == 3
    for result, member in zip(results, [*members[3:], members[4]], strict=True):
        np.testing.assert_allclose(result.states, engine.evolve(*member).states, rtol=0, atol=1e-9)


def test_a_batch_shares_its_terms_times_and_settings():
    pytest.importorskip("dynamiqs")
    [first, second] = readouts([0.0, 0.2], [0.075] * 2)
    engine, request = DynamiqsIntegrator("cpu"), readout_request(first, 0.01)
    for changes in (
        {"times_ns": np.linspace(0, 3, 5)},
        {"rtol": 1e-8},
        {"max_steps": 7},
        {"final_only": False},
        {"frame": None},
    ):
        with pytest.raises(EvolutionInputError, match="a batch shares"):
            engine.evolve_batch([(first, request), (second, replace(request, **changes))])
    with pytest.raises(ValueError):
        engine.evolve_batch([(first, request), (replace(second, dissipator_terms={}), request)])


def test_differentiable_controls_validate_names_shapes_and_values():
    pytest.importorskip("dynamiqs")
    from entanglix.evolution import EvolutionInputError

    system = load_system(ROOT / "two-level/system.toml")
    request = EvolutionInput(np.array([1, 0]), np.array([0.0, 1.0, 2.0]))
    engine = DynamiqsIntegrator(device_kind="cpu")
    for controls, message in (
        ({"unknown": 0.1}, "unknown drive"),
        ({"x_drive": np.ones(3)}, "scalar or one value per output interval"),
        ({"x_drive": np.nan}, "finite"),
    ):
        with pytest.raises(EvolutionInputError, match=message):
            engine.evolve_jax(system, request, drive_amplitudes_ghz=controls)


def test_compiled_code_is_kept_for_later_processes(tmp_path):
    pytest.importorskip("dynamiqs")
    script = f"""
import jax, json, numpy as np
from collections import Counter
from entanglix.engines import EvolutionInput
from entanglix.engines.dynamiqs_jax import DynamiqsIntegrator
from entanglix.models import load_system

seen = Counter()
jax.monitoring.register_event_listener(lambda name, **_: seen.update([name.rsplit("/", 1)[-1]]))
system = load_system({str(ROOT / "two-level/system.toml")!r})
request = EvolutionInput(np.array([0, 1]), np.linspace(0, 1, 3))
result = DynamiqsIntegrator(device_kind="cpu").evolve(system, request)
state = np.asarray(result.states[-1])
print(json.dumps([seen["cache_hits"], seen["cache_misses"], state.real.tolist()]))
"""
    kept, chosen, blocked = tmp_path / "kept", tmp_path / "chosen", tmp_path / "blocked"
    blocked.write_text("a file where the folder would go")

    def solve(**settings):
        environment = {key: value for key, value in os.environ.items() if key != CACHE_SETTING}
        done = subprocess.run(
            [sys.executable, "-c", script],
            env=environment | {"JAX_PLATFORMS": "cpu"} | settings,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.splitlines()[-1])

    hits, misses, state = solve(XDG_CACHE_HOME=str(kept))
    assert hits == 0 and misses > 0 and any((kept / "entanglix/jax").iterdir())
    assert solve(XDG_CACHE_HOME=str(kept)) == [misses, 0, state]
    # The user's own folder comes first, and a folder that cannot be made stops nothing.
    assert solve(XDG_CACHE_HOME=str(blocked), **{CACHE_SETTING: str(chosen)})[2] == state
    assert solve(XDG_CACHE_HOME=str(blocked))[2] == state


def test_dynamiqs_cpu_matches_reference():
    if importlib.util.find_spec("dynamiqs") is None:
        pytest.skip("install the differentiable extra for the CPU JAX check")
    system = load_system(ROOT / "two-level/system.toml")
    request = EvolutionInput(
        np.array([0, 1]), np.linspace(0, 10, 5), {"excited": (TensorTerm(1, (np.diag([0, 1]),)),)}
    )
    reference = QuTiPIntegrator().evolve(system, request)
    result = DynamiqsIntegrator(device_kind="cpu").evolve(system, request)
    assert result.device.startswith("cpu:")
    assert result.dtype == "complex128"
    assert result.diagnostics["max_steps"] == request.max_steps
    assert result.diagnostics["step_limit_scope"] == "per_solve"
    assert all(np.linalg.norm(a - b) < 1e-6 for a, b in zip(result.states, reference.states))
    # JAX wraps the solver's step-limit error in its runtime error type.
    limited = EvolutionInput(np.array([1, 1j]) / np.sqrt(2), np.array([0.0, 1.0]), max_steps=1)
    with pytest.raises(Exception, match="maximum number of solver steps"):
        DynamiqsIntegrator(device_kind="cpu").evolve(system, limited)


@pytest.mark.gpu
def test_dynamiqs_matches_cpu_for_open_piecewise_and_composite(gpu_names):
    pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    gpu = DynamiqsIntegrator()
    cpu = QuTiPIntegrator()
    assert gpu.capabilities().open_system and gpu.capabilities().device_kind == "cuda"
    system = load_system(ROOT / "two-level/system.toml")
    requests = (
        EvolutionInput(
            np.array([0, 1]),
            np.linspace(0, 10, 5),
            {"excited": (TensorTerm(1, (np.diag([0, 1]),)),)},
        ),
        EvolutionInput(
            np.array([1, 0]),
            np.array([0.0, 1.0, 2.0]),
            {"excited": (TensorTerm(1, (np.diag([0, 1]),)),)},
            {"x_drive": np.array([0.125, 0.0])},
        ),
    )
    for request in requests:
        reference = cpu.evolve(system, request)
        result = gpu.evolve(system, request)
        assert result.engine == "dynamiqs" and result.device.startswith("cuda:")
        assert result.dtype == "complex128"
        assert result.diagnostics["device_kind"] in gpu_names
        assert all(
            np.linalg.norm(actual - expected) < 1e-6
            for actual, expected in zip(result.states, reference.states)
        )
    closed = replace(system, dissipator_terms={})
    coherent = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    request = EvolutionInput(coherent, np.linspace(0, 2, 5))
    reference = cpu.evolve(closed, request)
    result = gpu.evolve(closed, request)
    assert all(np.linalg.norm(a - b) < 1e-6 for a, b in zip(result.states, reference.states))
    composite = load_system(ROOT / "qubit-resonator/system.toml")
    initial = np.zeros(30)
    initial[1] = 1
    request = EvolutionInput(initial, np.array([0.0, 0.1]))
    reference = cpu.evolve(composite, request)
    result = gpu.evolve(composite, request)
    assert all(np.linalg.norm(a - b) < 1e-6 for a, b in zip(result.states, reference.states))


@pytest.mark.gpu
def test_dynamiqs_composite_matches_exact_liouvillian(composite_evolution_reference):
    pytest.importorskip("jax")
    pytest.importorskip("dynamiqs")
    system, request, expected = composite_evolution_reference
    result = DynamiqsIntegrator().evolve(system, request)
    residual = max(np.linalg.norm(a - b) for a, b in zip(result.states, expected))
    assert residual < 1e-7, residual
    assert result.diagnostics["max_steps"] == request.max_steps
    assert result.diagnostics["step_limit_scope"] == "per_solve"
