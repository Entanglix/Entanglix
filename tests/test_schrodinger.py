"""Schrödinger evolution of kets: engines, admission, storage and checks."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomli_w
from test_simulate import ROOT, protocol_files
from test_simulate import gpu_repository as gpu_repository
from test_sweep import check_report

from entanglix.corrector import load_policy
from entanglix.corrector.checks import trace_distance
from entanglix.corrector.dynamics import refined_segments
from entanglix.corrector.verification import check_run, integrity
from entanglix.engines import QuTiPIntegrator
from entanglix.engines.cudensitymat import CuQuantumIntegrator
from entanglix.engines.selection import EngineSelectionError, select_engine
from entanglix.evolution import Carrier, EvolutionInput, EvolutionInputError, RotatingFrame
from entanglix.models import load_system
from entanglix.protocols.plans import load_plan
from entanglix.protocols.simulate import compile_simulation, simulate
from entanglix.protocols.sweep import compile_sweep, sweep
from entanglix.runner import _load_record, read_run, rerun

ENGINES = [
    "qutip-cpu",
    "dynamiqs",
    pytest.param("cudensitymat", marks=pytest.mark.gpu),
    pytest.param("dynamiqs-gpu", marks=pytest.mark.gpu),
]


def engine(name):
    if name.startswith("dynamiqs"):
        pytest.importorskip("dynamiqs")
        from entanglix.engines.dynamiqs_jax import DynamiqsIntegrator

        return DynamiqsIntegrator(device_kind="gpu" if name.endswith("gpu") else "cpu")
    if name == "cudensitymat":
        pytest.importorskip("qutip_cuquantum")
        return CuQuantumIntegrator()
    return QuTiPIntegrator()


@pytest.mark.parametrize("frame", ["lab", "rotating"])
@pytest.mark.parametrize("drive", ["constant", "intervals"])
@pytest.mark.parametrize("name", ENGINES)
def test_kets_agree_with_the_density_matrix_of_the_lossless_model(name, drive, frame):
    system = load_system(ROOT / "examples/readout/system.toml")
    lossless = replace(system, dissipator_terms={})
    psi = np.zeros(30, dtype=complex)
    psi[0], psi[6] = 1 / np.sqrt(2), 1j / np.sqrt(2)
    times = np.linspace(0.3, 8.3, 9)
    frequency = 7.0022
    request = EvolutionInput(
        psi,
        times,
        {"n": system.operator_terms["r.number"], "a": system.operator_terms["r.annihilation"]},
        {"readout": 0.01 if drive == "constant" else np.linspace(0.005, 0.02, 8)},
        carriers={"readout": Carrier(frequency, 0.3)},
        frame=RotatingFrame({"q": frequency, "r": frequency}, rwa=True)
        if frame == "rotating"
        else None,
    )
    density = QuTiPIntegrator().evolve(lossless, request)
    kets = engine(name).evolve(lossless, replace(request, kets=True))
    assert {state.shape for state in kets.states} == {(30,)} and len(kets.states) == 9
    np.testing.assert_allclose(kets.states[0], psi, atol=1e-12)
    for ket, rho in zip(kets.states, density.states, strict=True):
        np.testing.assert_allclose(np.outer(ket, ket.conj()), rho, atol=5e-8)
    for key, values in density.expectations.items():
        np.testing.assert_allclose(kets.expectations[key], values, atol=5e-8)


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("kets", [False, True])
@pytest.mark.parametrize(
    "drive", [0.01, np.linspace(0.005, 0.02, 8)], ids=["constant", "intervals"]
)
def test_only_the_last_state_is_kept_when_only_it_is_wanted(name, kets, drive):
    system = replace(load_system(ROOT / "examples/readout/system.toml"), dissipator_terms={})
    psi = np.eye(30, dtype=complex)[6]
    request = EvolutionInput(
        psi,
        np.linspace(0, 4, 9),
        # The rotating frame changes the second one with time.
        {"n": system.operator_terms["r.number"], "a": system.operator_terms["r.annihilation"]},
        {"readout": drive},
        carriers={"readout": Carrier(7.0)},
        frame=RotatingFrame({"q": 7.0, "r": 7.0}, rwa=True),
        kets=kets,
    )
    every = engine(name).evolve(system, request)
    final = engine(name).evolve(system, replace(request, final_only=True))
    assert len(every.states) == 9 and len(final.states) == 1
    tolerance = 0 if name == "qutip-cpu" else 1e-13
    np.testing.assert_allclose(final.states[0], every.states[-1], rtol=0, atol=tolerance)
    for key, values in every.expectations.items():
        assert np.ptp(np.abs(values)) > 1e-3
        np.testing.assert_allclose(final.expectations[key], values, rtol=0, atol=tolerance)


@pytest.mark.parametrize("name", ENGINES)
def test_kets_on_a_dissipative_model_are_refused_by_every_engine(name):
    system = load_system(ROOT / "examples/lossy-oscillator/system.toml")
    dimension = len(system.hamiltonian_ghz.full())
    request = EvolutionInput(np.eye(dimension)[1], np.linspace(0, 4, 5), kets=True)
    with pytest.raises(EvolutionInputError, match="positive rate: \\['photon_loss'\\]"):
        engine(name).evolve(system, request)
    terms, _ = system.dissipator_terms["photon_loss"]
    lossless = replace(system, dissipator_terms={"photon_loss": (terms, 0.0)})
    assert engine(name).evolve(lossless, request).states[-1].shape == (dimension,)


def test_the_selector_reads_kets_from_the_request(monkeypatch):
    system = replace(
        load_system(ROOT / "examples/qubit-resonator/system.toml"), dissipator_terms={}
    )
    request = EvolutionInput(np.eye(30)[0], np.array([0.0, 1.0]), kets=True)
    available = {"qutip-cpu", "cudensitymat"}
    chosen = select_engine(system, request, available_engines=available, device="cuda")
    assert chosen.engine == "cudensitymat"
    assert select_engine(system, request, available_engines=available).engine == "qutip-cpu"
    integrator = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(device_kind="cuda", open_system=True)
    )
    monkeypatch.setattr("entanglix.engines.selection.load_engine", lambda name: (integrator, {}))
    named = {"available_engines": available, "device": "cuda", "engine": "older"}
    with pytest.raises(EngineSelectionError, match="does not support Schrödinger evolution"):
        select_engine(system, request, **named)
    assert select_engine(system, replace(request, kets=False), **named).engine == "older"


def ket_files(root, **changes):
    """The lossless two-oscillator protocol, driven so that the state leaves the first levels."""
    path, spec = protocol_files(root)
    document = _load_record(root / "system.toml")
    document["model"]["subsystems"][0]["retained_levels"] = 8
    document["parameters"] = {"rate": {"value": 0.0, "unit": "1/ns"}}
    document["dissipators"][0]["rate"] = {"parameter": "rate"}
    document["drives"] = [{"id": "drive", "factors": ["r.position"]}]
    (root / "system.toml").write_text(tomli_w.dumps(document))
    spec.update(kind="schrodinger", parameters={"rate": 0.0})
    spec["evolution"].update(
        initial_state=[0, 0],
        times_ns={"start": 0, "stop": 4, "count": 9},
        drive_amplitudes_ghz={"drive": 0.02},
        carriers={"drive": {"frequency_ghz": 0.2}},
    )
    spec.update(changes)
    path.write_text(tomli_w.dumps(spec))
    return path, spec


def compiled(root, path):
    (root / "compiled").mkdir()
    gate = compile_simulation(path, root / "compiled", [], ROOT)
    return gate, load_plan(root / "compiled/system.toml", root / "compiled/plan.toml")


@pytest.mark.parametrize("gradients", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_ket_simulation_is_checked_and_replayed(tmp_path, request, device, gradients):
    fixture = "differentiable_repository" if device == "cpu" else "gpu_repository"
    repository = request.getfixturevalue(fixture)
    path, _ = ket_files(tmp_path, needs={"device": device, "gradients": gradients})
    job = simulate(path, runs_root=tmp_path / "runs", repository=repository)
    run = Path(job["path"])
    record = read_run(run)
    assert job["exit_code"] == 0, record["log_tail"]
    assert record["result"]["kind"] == "schrodinger"
    chosen = "qutip-cpu" if device == "cpu" else "cudensitymat"
    assert record["result"]["engine"] == ("dynamiqs" if gradients else chosen)
    assert record["result"]["device"] == device
    with np.load(run / "artifacts/output.npz") as archive:
        assert archive["states"].shape == (9, 16)
    assert record["check_listing"]["checks"][1]["tolerance"] == 1e-4
    names = ("integrity", "segments", "diagnostics")
    checking = check_run(run, names, repository=repository)
    report = read_run(Path(checking["path"]))["result"]["report"]["checks"]
    assert [item.get("outcome") for item in report] == ["pass", "pass", None]
    assert "norm" in {item["name"] for item in report[0]["checks"]}
    assert {item["name"] for item in report[1]["segments"][0]["checks"]} == {
        "stored_norm",
        "norm",
        "trace_distance",
    }
    assert rerun(run, repository=repository)["exit_code"] == 0


@pytest.mark.parametrize("bad", ["rate", "density", "engine"])
def test_admission_refuses_what_schrodinger_evolution_cannot_run(tmp_path, monkeypatch, bad):
    changes, message = {}, ""
    if bad == "rate":
        changes, message = {"parameters": {"rate": 0.1}}, "positive rate: \\['loss'\\]"
    elif bad == "engine":
        changes, message = {"engine": "older"}, "does not support Schrödinger evolution"
        capabilities = SimpleNamespace(device_kind="cpu", open_system=True)
        integrator = SimpleNamespace(capabilities=lambda: capabilities)
        monkeypatch.setattr(
            "entanglix.engines.selection.load_engine", lambda name: (integrator, {})
        )
    path, spec = ket_files(tmp_path, **changes)
    if bad == "density":
        message = "starts from a ket"
        np.savez(tmp_path / "state.npz", rho=np.diag(np.eye(16)[0]))
        spec["evolution"].update(array_file="state.npz", initial_state="rho")
        path.write_text(tomli_w.dumps(spec))
    with pytest.raises(ValueError, match=message):
        compiled(tmp_path, path)


def test_a_plugin_engine_that_declares_kets_is_admitted(tmp_path, monkeypatch):
    capabilities = SimpleNamespace(device_kind="cpu", open_system=False, kets=True)
    integrator = SimpleNamespace(capabilities=lambda: capabilities)
    monkeypatch.setattr("entanglix.engines.selection.load_engine", lambda name: (integrator, {}))
    path, _ = ket_files(tmp_path, engine="newer")
    assert compiled(tmp_path, path)[0]["engine"] == "newer"


def test_a_sweep_point_with_a_positive_rate_refuses_the_sweep(tmp_path):
    path, _ = ket_files(tmp_path)
    grid = {
        "format_version": "0.2.0",
        "base": path.name,
        "axes": [{"id": "rate", "target": "parameters.rate", "values": [0.0, 0.1]}],
    }
    (tmp_path / "sweep.toml").write_text(tomli_w.dumps(grid))
    (tmp_path / "compiled").mkdir()
    with pytest.raises(ValueError, match="point 1: Schrödinger evolution takes no dissipator"):
        compile_sweep(tmp_path / "sweep.toml", tmp_path / "compiled", [], ROOT)


@pytest.mark.parametrize("store", ["final", "all"])
def test_a_ket_sweep_stores_kets(tmp_path, runner_repository, store):
    path, _ = ket_files(tmp_path)
    grid = {
        "format_version": "0.2.0",
        "base": path.name,
        "store": store,
        "axes": [
            {"id": "a", "target": "evolution.drive_amplitudes_ghz.drive", "values": [0.0, 0.02]}
        ],
    }
    (tmp_path / "sweep.toml").write_text(tomli_w.dumps(grid))
    launched = sweep(
        tmp_path / "sweep.toml", runs_root=tmp_path / "runs", repository=runner_repository
    )
    run = Path(launched["path"])
    assert launched["status"] == "completed", read_run(run)["log_tail"]
    with np.load(run / "artifacts/points/000001/output.npz") as archive:
        if store == "final":
            assert archive["final_state"].shape == (16,)
        else:
            assert archive["states"].shape == (9, 16)
    names = ("integrity", "segments", "diagnostics")
    checks, segments, _ = check_report(run, names, runner_repository)
    assert checks["outcome"] == "pass"
    assert segments["outcome"] == ("pass" if store == "all" else "inapplicable")


def solved(tmp_path, **changes):
    _, loaded = compiled(tmp_path, ket_files(tmp_path, **changes)[0])
    result = QuTiPIntegrator().evolve(loaded.system, loaded.request)
    arrays = {"times_ns": result.times_ns, "states": np.asarray(result.states)}
    arrays.update({f"observable.{name}": value for name, value in result.expectations.items()})
    return loaded, arrays


def outcomes(report):
    """Each comparison's outcome, a failure in any window first."""
    items = [item for entry in report["segments"] for item in entry["checks"]]
    items.sort(key=lambda item: item["outcome"], reverse=True)
    return {item["name"]: item["outcome"] for item in items}


def test_segments_compare_kets_by_the_state_and_report_their_norm(tmp_path):
    policy = load_policy()
    loaded, arrays = solved(tmp_path)
    assert refined_segments(loaded, arrays, policy)["outcome"] == "pass"
    # A global phase is the same state; a norm error is reported and not read as a distance.
    phase = np.exp(1j * np.arange(9))[:, None]
    assert refined_segments(loaded, {"states": arrays["states"] * phase}, policy)["outcome"] == (
        "pass"
    )
    found = outcomes(refined_segments(loaded, {"states": arrays["states"] * 1.001}, policy))
    assert found.pop("stored_norm") == "fail" and set(found.values()) == {"pass"}
    turned = arrays["states"].copy()
    turned[4] += 1e-3 * np.eye(16)[6]
    turned[4] /= np.linalg.norm(turned[4])
    found = outcomes(refined_segments(loaded, {"states": turned}, policy))
    assert found["trace_distance"] == "fail" and found["stored_norm"] == "pass"
    broken = arrays["states"].copy()
    broken[4] = np.nan
    assert refined_segments(loaded, {"states": broken}, policy)["outcome"] == "fail"


@pytest.mark.parametrize(
    ("levels", "tolerance", "outcome"),
    [(8, None, "pass"), (8, 1e-14, "fail"), (3, None, "fail"), (3, 1.0, "pass")],
)
def test_the_segment_tolerance_is_the_users_to_set(tmp_path, levels, tolerance, outcome):
    changes = {} if tolerance is None else {"segment_tolerance": tolerance}
    path, spec = ket_files(tmp_path, **changes)
    system = _load_record(tmp_path / "system.toml")
    system["model"]["subsystems"][0]["retained_levels"] = levels
    (tmp_path / "system.toml").write_text(tomli_w.dumps(system))
    if levels == 3:
        spec["evolution"]["drive_amplitudes_ghz"] = {"drive": 0.1}
        path.write_text(tomli_w.dumps(spec))
    _, loaded = compiled(tmp_path, path)
    states = np.asarray(QuTiPIntegrator().evolve(loaded.system, loaded.request).states)
    report = refined_segments(loaded, {"states": states}, load_policy())
    assert outcomes(report)["trace_distance"] == outcome


@pytest.mark.parametrize("change", ["norm", "initial", "shape", "expectation"])
def test_integrity_detects_faults_in_stored_kets(tmp_path, change):
    loaded, arrays = solved(tmp_path)
    result = {"metrics": {"number": arrays["observable.number"][-1].real}}
    result["metrics"]["excited"] = arrays["observable.excited"][-1].real
    policy = load_policy()
    assert integrity(loaded, arrays, result, policy)["outcome"] == "pass"
    if change == "norm":
        arrays["states"] = arrays["states"] * 1.00001
    elif change == "initial":
        arrays["states"][0] = np.eye(16)[2]
    elif change == "shape":
        arrays["states"] = np.einsum("ti,tj->tij", arrays["states"], arrays["states"].conj())
    else:
        arrays["observable.number"] = arrays["observable.number"] + 0.01
    report = integrity(loaded, arrays, result, policy)
    assert report["outcome"] == "fail"
    failing = {item["name"] for item in report["checks"] if item["outcome"] == "fail"}
    expected = {
        "norm": "norm",
        "initial": "initial_state",
        "shape": "state_shape",
        "expectation": "observable_consistency",
    }[change]
    assert expected in failing


def test_trace_distance_of_kets_keeps_precision_near_zero():
    rng = np.random.default_rng(3)
    ket = rng.normal(size=40) + 1j * rng.normal(size=40)
    ket /= np.linalg.norm(ket)
    other = rng.normal(size=40) + 1j * rng.normal(size=40)
    other -= ket * np.vdot(ket, other)
    other /= np.linalg.norm(other)
    for angle in (0.0, 1e-9, 1e-5, 0.3):
        turned = np.cos(angle) * ket + np.sin(angle) * other
        expected = np.sin(angle)
        # A norm error of 1e-10 would read as 1e-5 through 1 - |overlap|^2.
        assert trace_distance(ket, turned * (1 + 1e-10)) == pytest.approx(expected, abs=1e-15)
        projectors = [np.outer(item, item.conj()) for item in (ket, turned)]
        assert trace_distance(*projectors) == pytest.approx(expected, abs=1e-14)
