"""cuDensityMat adapter evidence on a visible CUDA device."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qutip.solver.integrator import IntegratorException

from entanglix.engines import EvolutionInput, QuTiPIntegrator
from entanglix.engines.cudensitymat import CuQuantumIntegrator
from entanglix.evolution import Carrier
from entanglix.models import ConstructedSystem, TensorTerm, load_system

pytestmark = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[1] / "examples"


def test_cudensitymat_matches_cpu_for_open_piecewise_and_composite(gpu_names):
    pytest.importorskip("cupy")
    pytest.importorskip("qutip_cuquantum")
    gpu = CuQuantumIntegrator()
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
        assert result.engine == "cudensitymat" and result.device == "cuda:0"
        assert result.dtype == "complex128" and result.diagnostics["state_storage"] == "CuState"
        assert result.diagnostics["gpu_name"] in gpu_names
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


def test_cudensitymat_composite_matches_exact_liouvillian(composite_evolution_reference):
    pytest.importorskip("cupy")
    pytest.importorskip("qutip_cuquantum")
    system, request, expected = composite_evolution_reference
    result = CuQuantumIntegrator().evolve(system, request)
    residual = max(np.linalg.norm(a - b) for a, b in zip(result.states, expected))
    assert residual < 1e-7, residual
    assert result.diagnostics["max_steps"] == request.max_steps
    assert result.diagnostics["step_limit_scope"] == "per_output_interval"


def test_cudensitymat_applies_step_limit():
    pytest.importorskip("cupy")
    pytest.importorskip("qutip_cuquantum")
    system = load_system(ROOT / "two-level/system.toml")
    request = EvolutionInput(np.array([1, 1j]) / np.sqrt(2), np.array([0.0, 1.0]), max_steps=1)
    with pytest.raises(IntegratorException, match="nsteps"):
        CuQuantumIntegrator().evolve(system, request)


def test_one_engine_solves_different_points_as_new_engines_do(tmp_path, monkeypatch):
    pytest.importorskip("cupy")
    pytest.importorskip("qutip_cuquantum")
    import cuquantum.densitymat as cudm
    import qutip as qt

    text = (ROOT / "readout/system.toml").read_text()

    def point(old="", new="", amplitude=0.04, kets=False):
        assert old in text
        source = tmp_path / "system.toml"
        source.write_text(text.replace(old, new) if old else text)
        system = load_system(source)
        return system, EvolutionInput(
            np.eye(30)[0],
            np.linspace(0, 0.5, 6),
            {"photons": system.operator_terms["r.number"]},
            {"readout": amplitude},
            carriers={"readout": Carrier(6.9, 0.3)},
            kets=kets,
        )

    lossless = ("rate = { value = 0.03", "rate = { value = 0.0")
    two_level = load_system(ROOT / "two-level/system.toml")
    points = [
        point(),
        point(amplitude=0.0),
        point("value = 13.5", "value = 14.5"),
        point("ng = 0.0", "ng = 0.1"),
        point("value = 0.075", "value = 0.0"),
        point("rate = { value = 0.03", "rate = { value = 0.1"),
        point(*lossless),
        point(*lossless, kets=True),
        (two_level, EvolutionInput(np.array([0, 1]), np.linspace(0, 1, 3))),
        point(),
    ]
    expected = [CuQuantumIntegrator().evolve(*item) for item in points]
    # A user's own QuTiP options hold during a solve, too.
    monkeypatch.setitem(qt.settings.core.options, "default_dtype", "csr")
    made, new = [], cudm.WorkStream
    monkeypatch.setattr(
        cudm, "WorkStream", lambda **options: (made.append(options), new(**options))[1]
    )

    def switched(value):
        raise AssertionError("a solve switched QuTiP's default data type")

    monkeypatch.setitem(qt.CoreOptions._properties, "default_dtype", switched)

    def settings():
        return dict(qt.settings.core.options), qt.settings.cuDensity["ctx"]

    before, engine = settings(), CuQuantumIntegrator()
    for item, separate in zip(points, expected, strict=True):
        together = engine.evolve(*item)
        np.testing.assert_allclose(together.states, separate.states, rtol=0, atol=1e-12)
        for name, values in separate.expectations.items():
            np.testing.assert_allclose(together.expectations[name], values, rtol=0, atol=1e-12)
        assert settings() == before
    # Each solver also has a workspace of its own, which qutip-cuquantum makes.
    assert len(made) == 1
    with pytest.raises(IntegratorException, match="nsteps"):
        engine.evolve(points[0][0], replace(points[0][1], max_steps=1))
    assert settings() == before


@pytest.mark.parametrize("kind", ["circuit", "dense", "banded"])
def test_cudensitymat_matches_cpu_at_more_levels(tmp_path, kind):
    pytest.importorskip("cupy")
    pytest.importorskip("qutip_cuquantum")
    if kind == "circuit":
        text = (ROOT / "lc-circuit/system.toml").read_text().replace("theta1 = 30", "theta1 = 40")
        source = tmp_path / "system.toml"
        source.write_text(text.replace("retained_levels = 6", "retained_levels = 17"))
        system = load_system(source)
    else:
        size = 20 if kind == "dense" else 17
        matrix = np.diag(np.linspace(0, 0.2, size)) + (
            np.ones((size, size)) * 0.001
            if kind == "dense"
            else 0.01 * (np.eye(size, k=1) + np.eye(size, k=-1))
        )
        system = ConstructedSystem(
            id=kind,
            dimensions=(size,),
            basis="declared",
            provenance={},
            hamiltonian_terms=(TensorTerm(1, (matrix,)),),
        )
    size = system.dimensions[0]
    initial = np.exp(1j * np.arange(size)) / np.sqrt(size)
    request = EvolutionInput(initial, np.linspace(0, 0.5, 3))
    result = CuQuantumIntegrator().evolve(system, request)
    reference = QuTiPIntegrator().evolve(system, request)
    assert all(np.linalg.norm(a - b) < 1e-7 for a, b in zip(result.states, reference.states))


def solvers_of(monkeypatch, system, request):
    """The QuTiP solvers that the adapter makes for a request, and its result."""
    import qutip as qt

    made, start = [], qt.MESolver.start
    monkeypatch.setattr(
        qt.MESolver, "start", lambda self, *args: (made.append(self), start(self, *args))[1]
    )
    return made, CuQuantumIntegrator().evolve(system, request)


def test_the_operator_holds_few_products_of_local_factors_and_acts_as_the_model(monkeypatch):
    cp = pytest.importorskip("cupy")
    qcu = pytest.importorskip("qutip_cuquantum")
    from cuquantum.densitymat import WorkStream

    system = load_system(ROOT / "readout/system.toml")
    carrier, amplitude, t = Carrier(6.9, 0.3), 0.04, 0.37
    request = EvolutionInput(
        np.eye(30)[0],
        np.array([0.0, 0.01]),
        drive_amplitudes_ghz={"readout": amplitude},
        carriers={"readout": carrier},
    )
    [solver], _ = solvers_of(monkeypatch, system, request)
    with qcu.CuQuantumBackend(WorkStream()):
        built = qcu.CuQobjEvo(solver.rhs)
        # Each subsystem and the coupling on both sides, and the loss; then the drive on each side.
        assert [len(products) for _, products in built.parts] == [7, 1, 1]
        for _, products in built.parts:
            for product in products:
                assert len({modes for modes, _ in product.factors}) == len(product.factors) <= 2
                for modes, factor in product.factors:
                    factor = factor if isinstance(factor, np.ndarray) else factor.toarray()
                    assert len(modes) == 1
                    assert not np.allclose(factor, factor[0, 0] * np.eye(len(factor)))

        rng = np.random.default_rng(3)
        state = rng.normal(size=(30, 30)) + 1j * rng.normal(size=(30, 30))
        acted = built.matmul_data(t, qcu.CuState(cp.asarray(state), system.dimensions)).to_array()
    wave = amplitude * np.cos(2 * np.pi * carrier.frequency_ghz * t + carrier.phase_rad)
    hamiltonian = 2 * np.pi * (system.hamiltonian_ghz + wave * system.drives["readout"]).full()
    expected = -1j * (hamiltonian @ state - state @ hamiltonian)
    for operator, rate in system.dissipators.values():
        operator = operator.full()
        squared = operator.conj().T @ operator
        expected += rate * (
            operator @ state @ operator.conj().T - (squared @ state + state @ squared) / 2
        )
    np.testing.assert_allclose(acted, expected, rtol=0, atol=1e-11 * abs(expected).max())


def test_one_solver_serves_a_piecewise_drive_and_unused_drives_are_not_formed(monkeypatch):
    pytest.importorskip("cupy")
    pytest.importorskip("qutip_cuquantum")
    from qutip_cuquantum.recorded import RecordedRungeKutta

    built, build = [], RecordedRungeKutta._build
    monkeypatch.setattr(
        RecordedRungeKutta, "_build", lambda self, *args: (built.append(self), build(self, *args))
    )
    system = replace(
        load_system(ROOT / "two-level/system.toml"),
        hamiltonian_terms=(TensorTerm(1, (np.zeros((2, 2)),)),),
        dissipator_terms={},
    )
    excited = {"excited": (TensorTerm(1, (np.diag([0, 1]),)),)}
    request = EvolutionInput(
        np.array([1, 0]),
        np.arange(5.0),
        excited,
        {"x_drive": np.array([0.125, 0.0, 0.25, -0.125])},
    )
    made, result = solvers_of(monkeypatch, system, request)
    assert len(made) == len(built) == 1 and result.diagnostics["segments"] == 4
    np.testing.assert_allclose(result.expectations["excited"], [0, 0.5, 0.5, 0.5, 1], atol=2e-8)

    last = CuQuantumIntegrator().evolve(system, replace(request, final_only=True))
    assert len(last.states) == 1 and len(last.expectations["excited"]) == 5
    np.testing.assert_allclose(last.states[0], result.states[-1], rtol=0, atol=1e-14)

    made.clear()
    idle = replace(request, drive_amplitudes_ghz={"x_drive": 0.0})
    _, result = solvers_of(monkeypatch, system, idle)
    assert made[0].rhs.isconstant
    np.testing.assert_allclose(result.states[-1], np.diag([1, 0]), rtol=0, atol=1e-14)
