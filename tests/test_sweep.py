"""Serial grids, requested coverage, partial results, replay and GPU dispatch."""

import json
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import replace
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tomli_w
from test_simulate import ROOT, protocol_files, wait_for
from test_simulate import gpu_repository as gpu_repository

from entanglix.corrector.verification import check_run
from entanglix.engines.selection import EngineSelectionError
from entanglix.models import choose_solver, load_system
from entanglix.protocols import set_target
from entanglix.protocols.sweep import compile_sweep, load_sweep, sweep
from entanglix.runner import _digest, _load_record, publish_toml, read_run, rerun


def sweep_files(root, *, kind="lindblad", device="cpu", axes=2):
    base, spec = protocol_files(root, kind=kind, device=device)
    document = _load_record(root / "system.toml")
    document["parameters"] = {f"f{i}": {"value": 0.2, "unit": "GHz"} for i in range(axes)}
    document["model"]["subsystems"][0]["frequency"] = {"parameter": "f0"}
    (root / "system.toml").write_text(tomli_w.dumps(document))
    spec["parameters"] = {f"f{i}": 0.2 for i in range(axes)}
    if kind == "spectrum":
        # The two uncoupled oscillators provide an exact chi=0 spectral companion.
        spec["levels"] = 5
        spec["quantities"] = {"chi": {"kind": "dispersive_shift", "qubit": "r", "resonator": "s"}}
    else:
        spec["evolution"]["drive_amplitudes_ghz"] = {}
    base.write_text(tomli_w.dumps(spec))
    grid = {
        "format_version": "0.2.0",
        "base": base.name,
        "axes": [
            {
                "id": f"f{i}",
                "target": f"parameters.f{i}",
                "values": [0.3, 0.35] if kind == "spectrum" else [0.2, 0.3],
            }
            for i in range(axes)
        ],
        # Segments restart from stored states, which a sweep keeps when asked.
        **({"store": "all"} if kind == "lindblad" else {}),
    }
    path = root / "sweep.toml"
    path.write_text(tomli_w.dumps(grid))
    return path, grid


def check_report(run, names, repository):
    job = check_run(run, names, repository=repository)
    record = read_run(Path(job["path"]))
    assert job["exit_code"] == 0, record["log_tail"]
    return record["result"]["report"]["checks"]


@pytest.mark.parametrize("kind", ["lindblad", "spectrum"])
def test_static_and_dynamic_grids_replay_frozen_inputs(tmp_path, runner_repository, kind):
    path, _ = sweep_files(tmp_path, kind=kind)
    first = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(first["path"])
    record = read_run(run)
    assert first["exit_code"] == 0, record["log_tail"]
    assert record["manifest"]["protocol"] == "sweep" and record["verification"] == []
    assert record["result"]["shape"] == [2, 2]
    assert record["sweep_progress"]["completed_count"] == 4
    rows = record["sweep_progress"]["completed_points"]
    assert [row["coordinate"] for row in rows] == [[0, 0], [0, 1], [1, 0], [1, 1]]
    values = record["result"]["metrics"]["chi" if kind == "spectrum" else "excited"]
    np.testing.assert_allclose(values, 0 if kind == "spectrum" else np.exp(-0.1), atol=1e-9)
    names = (
        ("spectral_refinement",) if kind == "spectrum" else ("integrity", "segments", "diagnostics")
    )
    checks = check_report(run, names, runner_repository)
    assert all(item.get("outcome", "pass") == "pass" for item in checks)
    assert checks[0]["coverage"]["checked_points"] == [0, 1, 2, 3]
    path.unlink()
    (tmp_path / "system.toml").unlink()
    replay = rerun(run, repository=runner_repository)
    assert replay["exit_code"] == 0
    repeated = read_run(Path(replay["path"]))
    assert repeated["manifest"]["parent_run_ids"] == [run.name]
    assert repeated["result"]["metrics"] == record["result"]["metrics"]
    frozen = run / "spec/points/000000/plan.toml"
    frozen.chmod(0o644)
    frozen.write_text(frozen.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        rerun(run, repository=runner_repository)


def test_cli_preview_and_altered_aggregate(tmp_path, runner_repository):
    path, grid = sweep_files(tmp_path, axes=1)
    grid["axes"][0]["values"] = [0.3, 0.2, 0.25]
    path.write_text(tomli_w.dumps(grid))
    environment = os.environ | {"PYTHONPATH": str(runner_repository / "src")}
    command = [
        sys.executable,
        "-m",
        "entanglix",
        "sweep",
        str(path),
        "--runs-root",
        str(tmp_path / "runs"),
    ]
    dry = subprocess.run([*command, "--dry-run"], capture_output=True, text=True, env=environment)
    assert dry.returncode == 0, dry.stderr
    assert json.loads(dry.stdout)["preview"]["grid"]["shape"] == [3]
    assert not (tmp_path / "runs").exists()
    launched = subprocess.run(command, capture_output=True, text=True, env=environment)
    assert launched.returncode == 0, launched.stderr
    run = Path(json.loads(launched.stdout)["path"])
    assert check_report(run, ("integrity",), runner_repository)[0]["outcome"] == "pass"
    # Spoof a contradictory aggregate grid, updating its digest as an authored job could.
    output = run / "artifacts/output.npz"
    with np.load(output) as archive:
        grids = {name: archive[name] for name in archive.files}
    grids["observable.excited"] = np.array([0.8, 0.5, 0.6])
    np.savez(output, **grids)
    result = _load_record(run / "result.toml")
    result["artifacts"]["output"]["sha256"] = _digest(output.read_bytes())
    publish_toml(run / "result.toml", result, replace=True)
    assert check_report(run, ("integrity",), runner_repository)[0]["outcome"] == "fail"


def test_corner_bound_never_restricts_grid(tmp_path, runner_repository):
    path, _ = sweep_files(tmp_path, axes=4)
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    assert launched["exit_code"] == 0
    assert read_run(run)["sweep_progress"]["completed_count"] == 16
    checks = check_report(run, ("integrity", "segments"), runner_repository)
    assert checks[0]["outcome"] == "pass"
    assert checks[1]["outcome"] == "inapplicable" and "corners" in checks[1]["reason"]


def test_warning_selection_stays_bounded(tmp_path, runner_repository):
    path, grid = sweep_files(tmp_path, axes=1)
    grid["axes"][0]["values"] = np.linspace(0.2, 0.4, 12).tolist()
    path.write_text(tomli_w.dumps(grid))
    base = _load_record(tmp_path / "simulate.toml")
    base["evolution"]["initial_state"] = [1, 1]
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    checks = check_report(run, ("segments", "diagnostics"), runner_repository)
    assert checks[0]["outcome"] == "pass"
    assert len(checks[0]["coverage"]["checked_points"]) <= 8
    assert checks[0]["coverage"]["uncovered_warning_points"]
    assert len(checks[1]["points"]) == 12 and "outcome" not in checks[1]


def test_linked_axis_values_and_invalid_targets(tmp_path, monkeypatch):
    path, grid = sweep_files(tmp_path, axes=2)
    grid["axes"] = [grid["axes"][0]]
    grid["axes"][0]["linked_values"] = {"parameters.f1": [0.4, 0.5]}
    path.write_text(tomli_w.dumps(grid))
    target = tmp_path / "compiled"
    target.mkdir()
    compile_sweep(path, target, [], ROOT)
    monkeypatch.chdir(tmp_path)
    loaded = load_sweep(Path("compiled"))
    assert [point.definition.evolution.times_ns for point in loaded.points] == [[0, 0.5, 1]] * 2
    for index in range(2):
        assert (
            _load_record(target / "points" / f"{index:06d}" / "system.toml")["parameters"]["f1"][
                "value"
            ]
            == [0.4, 0.5][index]
        )
        assert not (target / "points" / f"{index:06d}" / "simulate.toml").exists()
    grid["axes"][0]["target"] = "evolution.unknown"
    path.write_text(tomli_w.dumps(grid))
    other = tmp_path / "invalid"
    other.mkdir()
    with pytest.raises(ValueError, match="unsupported sweep target"):
        compile_sweep(path, other, [], ROOT)


@pytest.mark.parametrize("stop", ["abort", "loss"])
def test_partial_points_survive_and_rerun_recomputes_grid(tmp_path, runner_repository, stop):
    path, _ = sweep_files(tmp_path, axes=1)
    worker = runner_repository / "src/entanglix/protocols/_sweep_job.py"
    worker.write_text(
        worker.read_text().replace(
            "rows[index] = values",
            'rows[index] = values\n        if index == 0 and not _load_record(run / "run.toml")["parent_run_ids"]:\n            import time\n            (run / "artifacts/ready").touch()\n            time.sleep(30)',
        )
    )
    runs = tmp_path / "runs"
    supervisor = subprocess.Popen(
        [sys.executable, "-m", "entanglix", "sweep", str(path), "--runs-root", str(runs)],
        env=os.environ | {"PYTHONPATH": str(runner_repository / "src")},
        cwd=runner_repository,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    run = None
    try:
        run = wait_for(
            lambda: next((p.parent.parent for p in runs.glob("*/*/artifacts/ready")), None)
        )
        from entanglix.runner import abort_run, record_reconciliation

        if stop == "loss":
            supervisor.kill()
            supervisor.communicate(timeout=10)
        abort_run(run)
        if stop == "loss":
            wait_for(lambda: read_run(run)["status"] == "interrupted")
            record_reconciliation(run, last_observed_state="runner lost; job stopped")
        else:
            supervisor.communicate(timeout=10)
        assert read_run(run)["sweep_progress"]["completed_count"] == 1
        assert not (run / "result.toml").exists()
        replay = rerun(run, repository=runner_repository)
        assert replay["exit_code"] == 0
        assert read_run(Path(replay["path"]))["sweep_progress"]["completed_count"] == 2
    finally:
        if run is not None and read_run(run)["status"] == "active":
            os.killpg(read_run(run)["start"]["process_group"], signal.SIGKILL)
        if supervisor.poll() is None:
            supervisor.kill()
        supervisor.communicate(timeout=10)


@pytest.mark.gpu
def test_gpu_sweep_checks_and_replay(tmp_path, gpu_repository):
    path, _ = sweep_files(tmp_path, axes=1, device="cuda")
    job = sweep(path, runs_root=tmp_path / "runs", repository=gpu_repository)
    run = Path(job["path"])
    record = read_run(run)
    assert job["exit_code"] == 0, record["log_tail"]
    assert record["result"]["engine"] == "cudensitymat"
    assert record["finished"]["usage"]["gpu_seconds"] > 0 and record["verification"] == []
    assert all(
        item["outcome"] == "pass"
        for item in check_report(run, ("integrity", "segments"), gpu_repository)
    )
    assert rerun(run, repository=gpu_repository)["exit_code"] == 0


def spectral_points(root, device="cpu"):
    """A sweep of a spectrum with room for its levels on a GPU, over three frequencies."""
    path, grid = sweep_files(root, kind="spectrum", axes=1, device=device)
    document = _load_record(root / "system.toml")
    for subsystem, size in zip(document["model"]["subsystems"], (12, 10)):
        subsystem["retained_levels"] = size
    (root / "system.toml").write_text(tomli_w.dumps(document))
    grid["axes"][0]["values"] = [0.3, 0.32, 0.35]
    path.write_text(tomli_w.dumps(grid))
    return path


@pytest.mark.gpu
def test_gpu_spectral_sweep_agrees_with_cpu(tmp_path, gpu_repository):
    """JAX solves the points one at a time, in batches of two, or in a batch that it chooses."""
    results = []
    for device, batch, sizes in (
        ("cpu", {}, [None] * 3),
        ("cuda", {}, [None] * 3),
        ("cuda", {"batch": 2}, [2, 2, 1]),
        ("cuda", {"batch": "auto"}, [3, 3, 3]),
    ):
        path = spectral_points(tmp_path / str(len(results)), device)
        path.write_text(tomli_w.dumps(_load_record(path) | batch))
        job = sweep(path, runs_root=tmp_path / "runs", repository=gpu_repository)
        record = read_run(Path(job["path"]))
        assert job["exit_code"] == 0, record["log_tail"]
        engine = {"cpu": "scipy", "cuda": "jax-filter"}[device]
        method = {"cpu": "scipy-eigh", "cuda": "jax-eigh"}[device]
        assert record["result"]["engine"] == engine
        assert record["result"].get("batch") == sizes[0]
        points = [Path(job["path"]) / f"artifacts/points/{index:06d}" for index in range(3)]
        for point, size in zip(points, sizes, strict=True):
            found = _load_record(point / "result.toml")
            assert (found["method"], found.get("batch")) == (method, size)
        results.append([dict(np.load(point / "output.npz")) for point in points])
    for other in results[1:]:
        for expected, found in zip(results[0], other, strict=True):
            for name in expected:
                np.testing.assert_allclose(found[name], expected[name], rtol=0, atol=1e-9)
    checks = check_report(Path(job["path"]), ("spectral_refinement",), gpu_repository)
    assert all(item["outcome"] == "pass" for item in checks)
    replay = rerun(Path(job["path"]), repository=gpu_repository)
    assert read_run(Path(replay["path"]))["result"]["batch"] == 3


def test_readout_coherence_and_dressed_frequency_conventions():
    from entanglix.evolution import expectations
    from entanglix.models import load_system
    from entanglix.quantities import (
        Coherence,
        DispersiveShift,
        evaluate,
        observable_terms,
        reported_values,
        solve_spectrum,
    )

    system = load_system(ROOT / "examples/readout/system.toml")
    psi = np.zeros(30, dtype=complex)
    psi[0], psi[6] = 1 / np.sqrt(2), 1j / np.sqrt(2)
    terms = observable_terms(system, Coherence(kind="coherence", subsystem="q"))
    [expectation] = expectations(terms, psi[None], system.dimensions)
    assert expectation == pytest.approx(-0.5j)
    # The operator is not Hermitian, so its expectation is reported as a complex value.
    reported = reported_values({"c": terms}, {"observable.c": np.array([expectation])})
    assert reported["observable.c"] == pytest.approx(-0.5j)
    definitions = {"chi": DispersiveShift(kind="dispersive_shift", qubit="q", resonator="r")}
    spectrum = solve_spectrum(system, 5)
    labels = [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [spectrum.dressed_index(label) for label in labels] == [0, 2, 1, 4]
    arrays, unavailable = evaluate(definitions, spectrum, {})
    assert unavailable == [] and arrays["overlap.chi"] > 0.99
    assert arrays["quantity.chi"] == pytest.approx(-0.0005591160933464678, abs=1e-10)
    e00, e01, e10, e11 = spectrum.energies_ghz[[0, 2, 1, 4]]
    frequency = (e01 - e00 + e11 - e10) / 2
    grid = _load_record(ROOT / "examples/readout/dephasing.toml")
    assert grid["axes"][0]["linked_values"]["evolution.carriers.readout.frequency_ghz"][
        1
    ] == pytest.approx(frequency, abs=1e-12)


@pytest.mark.parametrize("frame", ["lab", "rotating"])
def test_driven_sweep_in_both_frames_with_complex_coherence(tmp_path, runner_repository, frame):
    path, grid = sweep_files(tmp_path, axes=1)
    document = _load_record(tmp_path / "system.toml")
    document["drives"] = [{"id": "drive", "factors": ["r.position"]}]
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    base = _load_record(tmp_path / "simulate.toml")
    psi = np.zeros(6, dtype=complex)
    psi[0], psi[2] = 1 / np.sqrt(2), 1j / np.sqrt(2)
    np.savez(tmp_path / "state.npz", psi=psi)
    base["evolution"].update(
        initial_state="psi",
        array_file="state.npz",
        drive_amplitudes_ghz={"drive": 0.0},
        carriers={"drive": {"frequency_ghz": 0.2, "phase_rad": 0.3}},
    )
    base["evolution"]["observables"]["coherence"] = {"kind": "coherence", "subsystem": "r"}
    if frame == "rotating":
        base["evolution"]["frame"] = {"rwa": True, "frequencies_ghz": {"r": 0.2}}
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    grid["axes"][0].update(
        id="amplitude", target="evolution.drive_amplitudes_ghz.drive", values=[0.0, 0.001]
    )
    path.write_text(tomli_w.dumps(grid))
    result = sweep(path, repository=runner_repository, runs_root=tmp_path / "runs")
    run = Path(result["path"])
    assert result["exit_code"] == 0, read_run(run)["log_tail"]
    record = read_run(run)["result"]
    # A complex value stays in the archive, with neither a metric nor an extremum.
    assert record["archived_only"] == ["coherence"]
    assert "coherence" not in record["metrics"] and "coherence" not in record["summary"]
    with np.load(run / "artifacts/output.npz") as archive:
        coherence = archive["observable.coherence"]
    assert coherence.dtype.kind == "c"
    assert 2 * abs(coherence[0]) == pytest.approx(np.exp(-0.05), abs=1e-8)
    report = check_report(run, ("integrity", "segments"), runner_repository)
    assert all(item["outcome"] == "pass" for item in report)
    assert report[1]["coverage"]["checked_points"] == [0, 1]
    assert "evidence_points" not in check_run(run)["checks"][1]


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate_axis",
        "duplicate_target",
        "nonfinite",
        "linked_length",
        "store_kind",
        "store_nothing",
        "removed_field",
        "path",
    ],
)
def test_invalid_sweeps_reject_before_admission(tmp_path, runner_repository, bad):
    path, grid = sweep_files(tmp_path)
    if bad == "duplicate_axis":
        grid["axes"][1]["id"] = grid["axes"][0]["id"]
    elif bad == "duplicate_target":
        grid["axes"][1]["target"] = grid["axes"][0]["target"]
    elif bad == "nonfinite":
        grid["axes"][0]["values"] = [float("nan")]
    elif bad == "linked_length":
        grid["axes"][0]["linked_values"] = {"parameters.f2": [0.2]}
    elif bad == "store_kind":
        grid["store"] = "energies"
    elif bad == "store_nothing":
        path, grid = sweep_files(tmp_path, kind="spectrum")
        base = _load_record(tmp_path / "simulate.toml")
        del base["quantities"]
        (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
        grid["store"] = "quantities"
    elif bad == "removed_field":
        grid["evidence_metric"] = "excited"
    else:
        grid["base"] = "../simulate.toml"
    path.write_text(tomli_w.dumps(grid))
    with pytest.raises(ValueError):
        sweep(path, repository=runner_repository, runs_root=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_dynamiqs_sweep_uses_declared_engine_for_cpu_segments(tmp_path, differentiable_repository):
    path, _ = sweep_files(tmp_path, axes=1)
    base = _load_record(tmp_path / "simulate.toml")
    base["needs"]["gradients"] = True
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    result = sweep(path, repository=differentiable_repository, runs_root=tmp_path / "runs")
    run = Path(result["path"])
    assert result["exit_code"] == 0, read_run(run)["log_tail"]
    assert read_run(run)["result"]["engine"] == "dynamiqs"
    checks = check_report(run, ("integrity", "segments"), differentiable_repository)
    assert all(item["outcome"] == "pass" for item in checks)
    assert {
        segment["engine"] for point in checks[1]["points"] for segment in point["segments"]
    } == {"dynamiqs"}


@pytest.mark.parametrize("kind", ["lindblad", "spectrum"])
def test_bounded_checks_select_the_corners(tmp_path, runner_repository, kind):
    path, _ = sweep_files(tmp_path, kind=kind)
    launched = sweep(path, repository=runner_repository, runs_root=tmp_path / "runs")
    assert launched["exit_code"] == 0
    run = Path(launched["path"])
    listing = check_run(run)
    assert "points" not in listing
    names = ("segments", "diagnostics") if kind == "lindblad" else ("spectral_refinement",)
    reports = check_report(run, names, runner_repository)
    assert reports[0]["outcome"] == "pass"
    assert reports[0]["coverage"]["checked_points"] == [0, 1, 2, 3]
    assert all(
        "corner" in reasons for reasons in reports[0]["coverage"]["selection_reasons"].values()
    )


@pytest.mark.parametrize("shape", [(1, 3), (3, 1), (1, 1), (1, 2, 3)])
def test_metric_plot_uses_varying_axes(shape):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from entanglix.protocols._sweep_job import draw_metric
    from entanglix.protocols.sweep import Axis

    grid_axes = [
        Axis(id=f"a{i}", target=f"parameters.a{i}", values=list(range(size)))
        for i, size in enumerate(shape)
    ]
    values = np.arange(np.prod(shape)).reshape(shape)
    figure, axes = plt.subplots()
    try:
        draw_metric(axes, grid_axes, values, "metric")
        varying = [axis for axis in grid_axes if len(axis.values) > 1]
        if len(varying) == 2:
            assert axes.collections[0].get_array().size == values.size
            assert axes.get_xlabel() == varying[0].id
            assert axes.get_ylabel() == varying[1].id
        else:
            np.testing.assert_array_equal(axes.lines[0].get_ydata(), values.ravel())
            if varying:
                np.testing.assert_array_equal(axes.lines[0].get_xdata(), varying[0].values)
                assert axes.get_xlabel() == varying[0].id
    finally:
        plt.close(figure)


def failing_sweep(
    root,
    repository,
    indices,
    *,
    place="point = points[index]",
    axes=1,
    fault='raise MemoryError("injected")',
    workers=None,
):
    """A sweep of three points, or 2×2, whose job fails at some, in building or in solving."""
    path, grid = sweep_files(root, axes=axes)
    if axes == 1:
        grid["axes"][0]["values"] = [0.2, 0.25, 0.3]
    if workers is not None:
        grid["workers"] = workers
    path.write_text(tomli_w.dumps(grid))
    worker = repository / "src/entanglix/protocols/_sweep_job.py"
    source = worker.read_text()
    assert place in source
    worker.write_text(
        source.replace(
            place,
            f"if index in {indices}:\n            {fault}\n        {place}",
        )
    )
    return path, grid


def test_a_failure_at_point_zero_leaves_the_other_points_usable(
    tmp_path, runner_repository, capsys
):
    from entanglix.catalog import register_result
    from entanglix.cli import main
    from entanglix.mcp_views import attempt_data, run_view

    path, _ = failing_sweep(tmp_path, runner_repository, (0,))
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    record = read_run(run)
    assert launched["status"] == record["status"] == "completed", record["log_tail"]
    assert launched["failed_count"] == record["failed_count"] == 1
    result = record["result"]
    assert result["record_version"] == 2
    [failure] = result["failed_points"]
    assert failure["index"] == 0 and failure["coordinate"] == [0]
    assert failure["error"] == "out of memory: MemoryError: injected"
    values = result["metrics"]["excited"]
    # JSON has no nan, so replies give the missing entry as null and the archive keeps nan.
    assert values[0] is None and np.isfinite(values[1:]).all()
    with np.load(run / "artifacts/output.npz") as archive:
        np.testing.assert_array_equal(np.isnan(archive["observable.excited"]), [True, False, False])
    capsys.readouterr()
    assert main(["read-run", str(run)]) == 0
    reply = json.loads(
        capsys.readouterr().out, parse_constant=lambda name: pytest.fail(f"{name} in the reply")
    )
    assert reply["result"]["metrics"]["excited"] == values
    attempt = {"path": str(run), "base": None, "status": "completed", "varied_values": []}
    study = {"path": str(run.parent.parent / "_investigations/study"), "attempts": [attempt]}
    for view in (record, run_view(record), attempt_data(study)):
        json.dumps(view, default=str, allow_nan=False)
    assert result["summary"]["excited"]["minimum_point"] in {1, 2}
    progress = record["sweep_progress"]
    assert progress["failed_points"][0]["error"] == failure["error"]
    assert [row["coordinate"] for row in progress["completed_points"]] == [[1], [2]]
    assert "Traceback" in record["log_tail"]
    names = ("integrity", "segments", "diagnostics")
    assert set(names) <= {item["name"] for item in check_run(run)["checks"]}
    reports = check_report(run, names, runner_repository)
    for item in reports:
        assert item.get("outcome", "pass") == "pass"
        # Segments take the corners, and a failed corner is not replaced.
        corners = item["name"] == "segments"
        assert item["coverage"]["checked_points"] == ([2] if corners else [1, 2])
        assert item["coverage"]["uncovered_points"] == ([0, 1] if corners else [0])
        assert item["coverage"]["failed_points"] == [0]
    assert register_result(run, "device", claim="the middle point", point=1)
    with pytest.raises(ValueError, match="sweep point 0 failed: out of memory"):
        register_result(run, "device", claim="the failed point", point=0)
    replay = rerun(run, repository=runner_repository)
    assert replay["status"] == "completed" and replay["failed_count"] == 1


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("system.toml", "content + b'#'"),
        ("system.toml", "b'['"),
        ("plan.toml", "content + b'#'"),
        ("system.toml", None),
    ],
)
def test_a_frozen_input_changed_during_the_run_fails_the_sweep(
    tmp_path, runner_repository, name, content
):
    from entanglix.catalog import register_result

    change = (
        "changed.unlink()"
        if content is None
        else f"content = changed.read_bytes(); changed.chmod(0o644); changed.write_bytes({content})"
    )
    path, _ = failing_sweep(
        tmp_path,
        runner_repository,
        (1,),
        fault=f'changed = run / "spec/points/000001/{name}"; {change}',
    )
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    record = read_run(run)
    assert launched["status"] == record["status"] == "failed"
    reason = "No such file" if content is None else "frozen input digest mismatch"
    assert f"{reason}" in record["log_tail"] and f"points/000001/{name}" in record["log_tail"]
    # The finished point stays readable, the changed one is no point failure, and none follows.
    progress = record["sweep_progress"]
    assert [item["coordinate"] for item in progress["completed_points"]] == [[0]]
    assert progress["failed_points"] == [] and launched["failed_count"] == 0
    assert "result" not in record
    with pytest.raises(ValueError, match="completed"):
        check_run(run, ("integrity",), repository=runner_repository)
    with pytest.raises(ValueError, match="needs a completed run"):
        register_result(run, "device", claim="the finished point", point=0)


def test_an_engine_changed_during_the_run_fails_the_sweep(tmp_path, runner_repository):
    path, _ = failing_sweep(
        tmp_path,
        runner_repository,
        (1,),
        place="arrays, details = compute(",
        fault='raise EngineSelectionError("engine installation changed")',
    )
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    progress = read_run(Path(launched["path"]))["sweep_progress"]
    assert launched["status"] == "failed" and launched["failed_count"] == 0
    assert progress["completed_count"] == 1


def test_failed_evidence_points_leave_a_bounded_check_inapplicable(tmp_path, runner_repository):
    path, _ = failing_sweep(tmp_path, runner_repository, (0, 2), place="arrays, details = compute(")
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    assert launched["status"] == "completed" and launched["failed_count"] == 2
    integrity, segments = check_report(run, ("integrity", "segments"), runner_repository)
    assert integrity["outcome"] == "pass"
    assert integrity["coverage"]["checked_points"] == [1]
    assert segments["outcome"] == "inapplicable"
    assert segments["reason"] == "every point this check selects failed"
    assert segments["coverage"]["checked_points"] == []


@pytest.mark.parametrize("rates", [[0.0], [0.0, 0.02]])
def test_a_point_the_selected_engine_cannot_run_refuses_the_sweep(tmp_path, monkeypatch, rates):
    path, grid = sweep_files(tmp_path, axes=1)
    document = _load_record(tmp_path / "system.toml")
    document["parameters"]["rate"] = {"value": 0.0, "unit": "1/ns"}
    document["dissipators"][0]["rate"] = {"parameter": "rate"}
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    base = _load_record(tmp_path / "simulate.toml")
    base["parameters"]["rate"] = 0.0
    base["engine"] = "closed"
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    grid["axes"][0].update(target="parameters.rate", values=rates)
    path.write_text(tomli_w.dumps(grid))
    closed = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(device_kind="cpu", open_system=False)
    )
    monkeypatch.setattr("entanglix.engines.selection.load_engine", lambda name: (closed, {}))
    target = tmp_path / "compiled"
    target.mkdir()
    if len(rates) == 1:
        assert compile_sweep(path, target, [], ROOT)["engine"] == "closed"
        return
    with pytest.raises(ValueError, match="point 1: engine closed does not support open-system"):
        compile_sweep(path, target, [], ROOT)


def four_points(root, rates=None, **fields):
    """A compiled sweep of four points, with ``fields`` in its base spec, and its tasks."""
    path, grid = sweep_files(root, axes=1)
    grid["axes"][0]["values"] = [0.2, 0.25, 0.3, 0.35]
    if rates:
        document = _load_record(root / "system.toml")
        document["parameters"]["rate"] = {"value": 0.1, "unit": "1/ns"}
        document["dissipators"][0]["rate"] = {"parameter": "rate"}
        (root / "system.toml").write_text(tomli_w.dumps(document))
        fields["parameters"] = {"f0": 0.2, "rate": 0.1}
        grid["axes"][0]["linked_values"] = {"parameters.rate": rates}
    path.write_text(tomli_w.dumps(grid))
    base = root / grid["base"]
    base.write_text(tomli_w.dumps(_load_record(base) | fields))
    target = root / "compiled"
    target.mkdir()
    compile_sweep(path, target, [], ROOT)
    loaded = load_sweep(target)
    return loaded, [(root / "run", "all", None, entry, {}) for entry in loaded.manifest["points"]]


def test_a_sweep_keeps_its_engine_until_a_point_fails(tmp_path, monkeypatch):
    from entanglix.engines import QuTiPIntegrator
    from entanglix.protocols import _sweep_job

    (loaded, tasks), engines, used = four_points(tmp_path), [], []

    class Engine(QuTiPIntegrator):
        def __init__(self):
            engines.append(self)

        def evolve(self, system, request):
            used.append(engines.index(self))
            if len(used) == 2:
                raise RuntimeError("injected")
            return super().evolve(system, request)

    monkeypatch.setattr(_sweep_job, "create_engine", lambda definition: Engine())
    monkeypatch.setattr(_sweep_job, "check_frozen", lambda *args: None)
    errors = [error for *_, error, _ in _sweep_job.computed(loaded, tasks)]
    assert used == [0, 0, 1, 1]
    assert [bool(error) for error in errors] == [False, True, False, False]


def batched_points(
    root, monkeypatch, batch, *, rates=None, errors=(), stopped=(), built=(), events=None
):
    """What a sweep of four points in batches did, in order, and its outcomes.

    QuTiP solves them. ``errors`` holds those of its first calls, ``stopped`` the points whose own
    solve fails, and ``built`` those that cannot be built.
    """
    from entanglix.engines import QuTiPIntegrator
    from entanglix.protocols import _sweep_job
    from entanglix.protocols.sweep import Points

    (loaded, tasks), errors = four_points(root, rates), iter(errors)
    events = [] if events is None else events
    definition = loaded.definition.model_copy(update={"batch": batch})
    loaded, build = replace(loaded, definition=definition), Points.__getitem__

    def index_of(system):
        return round((system.bare_energies_ghz[0][1] - 0.2) / 0.05)

    class Engine(QuTiPIntegrator):
        def evolve_batch(self, members):
            events.append(("together", *(index_of(system) for system, _ in members)))
            if error := next(errors, None):
                raise error
            return [
                RuntimeError("injected")
                if index_of(system) in stopped
                else self.evolve(system, item)
                for system, item in members
            ]

    def logged(points, index):
        events.append(("build", index))
        if index in built:
            raise ValueError("injected")
        return build(points, index)

    monkeypatch.setattr(_sweep_job, "create_engine", lambda definition: Engine())
    monkeypatch.setattr(_sweep_job, "check_frozen", lambda *args: None)
    monkeypatch.setattr(Points, "__getitem__", logged)
    outcomes = {index: error for index, _, _, error, _ in _sweep_job.computed(loaded, tasks)}
    records = [
        _load_record(root / f"run/artifacts/points/{index:06d}" / name)
        for index in range(4)
        for name in ["failure.toml" if outcomes[index] else "result.toml"]
    ]
    for index, record in enumerate(records):
        if not outcomes[index]:
            rate = rates[index] if rates else 0.1
            assert record["metrics"]["excited"] == pytest.approx(np.exp(-rate), abs=1e-9)
    return events, [record["batch"] for record in records], loaded


def test_batches_take_the_next_points_and_build_only_those(tmp_path, monkeypatch):
    from entanglix.corrector.sweeps import sweep_listing

    events, sizes, loaded = batched_points(tmp_path, monkeypatch, 3)
    assert events == [
        ("build", 0),
        ("build", 1),
        ("build", 2),
        ("together", 0, 1, 2),
        ("build", 3),
        ("together", 3),
    ]
    assert sizes == [3, 3, 3, 1]
    assert sweep_listing(loaded)["execution"]["batch"] == 3


def test_points_with_other_losses_run_apart(tmp_path, monkeypatch):
    events, sizes, _ = batched_points(tmp_path, monkeypatch, 4, rates=[0.1, 0.0, 0.2, 0.3])
    assert events[4:] == [("together", 0, 2, 3), ("together", 1)]
    assert sizes == [3, 1, 3, 3]


def test_a_failed_point_leaves_its_batch(tmp_path, monkeypatch):
    events, sizes, _ = batched_points(tmp_path, monkeypatch, 3, stopped=(1,))
    # Nothing is solved again, and later points run as usual.
    assert events[3:] == [("together", 0, 1, 2), ("build", 3), ("together", 3)]
    assert sizes == [3, 3, 3, 1]
    [failure] = tmp_path.rglob("failure.toml")
    assert failure.parent.name == "000001" and _load_record(failure)["error"] == "injected"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (MemoryError("injected"), "; a smaller batch may fit: out of memory: MemoryError: inj"),
        (
            RuntimeError("RESOURCE_EXHAUSTED: Out of memory: injected"),
            "; a smaller batch may fit: RESOURCE_EXHAUSTED: Out of memory: injected",
        ),
        (RuntimeError("injected"), ": injected"),
    ],
)
def test_a_batch_that_fails_as_a_whole_ends_the_sweep(tmp_path, monkeypatch, error, message):
    events = []
    with pytest.raises(RuntimeError, match=f"^a batch of 1 points failed{message}"):
        batched_points(tmp_path, monkeypatch, 1, errors=[None, error], events=events)
    # Points already solved are kept, and no other batch is tried.
    assert events == [("build", 0), ("together", 0), ("build", 1), ("together", 1)]
    assert [path.parent.name for path in tmp_path.rglob("points/*/result.toml")] == ["000000"]


@pytest.mark.parametrize(("most", "batch"), [(1, 1), (2, 2), (3, 2), (4, 4), (5000, 4)])
def test_an_automatic_batch_divides_the_points_evenly(tmp_path, monkeypatch, most, batch):
    from entanglix.corrector.sweeps import sweep_listing
    from entanglix.protocols import _sweep_job

    loaded, _ = four_points(tmp_path)
    engine = SimpleNamespace(batch_size=lambda system, request: most)
    monkeypatch.setattr(_sweep_job, "create_engine", lambda definition: engine)
    automatic = replace(loaded, definition=loaded.definition.model_copy(update={"batch": "auto"}))
    assert sweep_listing(automatic)["execution"]["batch"] == "auto"
    assert _sweep_job.choose_batch(automatic, None).batch == batch
    assert _sweep_job.choose_batch(loaded, None) is loaded


def test_a_point_that_cannot_be_built_leaves_its_batch(tmp_path, monkeypatch):
    events, sizes, _ = batched_points(tmp_path, monkeypatch, 4, built=(1,))
    assert events == [*(("build", index) for index in range(4)), ("together", 0, 2, 3)]
    assert sizes == [3, 1, 3, 3]
    [failure] = tmp_path.rglob("failure.toml")
    assert failure.parent.name == "000001" and _load_record(failure)["error"] == "injected"


@pytest.fixture
def launched_gpu(tmp_path, monkeypatch):
    """Lets a sweep for a GPU compile without one, with every package installed."""
    monkeypatch.setattr("entanglix.protocols.simulate.version", lambda package: "installed")
    monkeypatch.setattr(
        "entanglix.protocols.simulate.check_gpu_environment",
        lambda *args, **kwargs: {"gpu": {"driver": "0", "cuda": "0", "cuquantum": "0"}},
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-0")
    with (tmp_path / "gpu.lock").open("w") as lock:
        monkeypatch.setenv("ENTANGLIX_GPU_LOCK_FD", str(lock.fileno()))
        yield


def spectra_in_jax(path, root, monkeypatch, batch):
    """What a spectral sweep asks of JAX, and its points' records; SciPy solves them here.

    A point at 0.32 GHz does not converge.
    """
    from entanglix.models import eigensystem
    from entanglix.protocols import _sweep_job

    path.write_text(tomli_w.dumps(_load_record(path) | ({"batch": batch} if batch else {})))
    (root / "compiled").mkdir()
    gate = compile_sweep(path, root / "compiled", [], ROOT)
    loaded, calls = load_sweep(root / "compiled"), []
    assert gate["engine"] == loaded.base.definition.engine == "jax-filter"

    class Engine:
        def batch_size(self, system, levels, method):
            calls.append((levels, method))
            return 2

        def lowest_states(self, systems, levels, states, method):
            calls.append(len(systems))
            return [
                RuntimeError("injected")
                if system.bare_energies_ghz[0][1] == pytest.approx(0.32)
                else (*eigensystem(system, levels, states, "scipy-eigh")[:2], method)
                for system in systems
            ]

    monkeypatch.setattr(_sweep_job, "create_engine", lambda definition: Engine())
    monkeypatch.setattr(_sweep_job, "check_frozen", lambda *args: None)
    solver = choose_solver(loaded.system, loaded.base.definition.levels, gate["engine"])
    loaded = _sweep_job.choose_batch(loaded, solver)
    tasks = [(root / "run", "energies", solver, entry, {}) for entry in loaded.manifest["points"]]
    outcomes = {index: error for index, _, _, error, _ in _sweep_job.computed(loaded, tasks)}
    return calls, [
        _load_record(
            root / f"run/artifacts/points/{index:06d}" / f"{'failure' if error else 'result'}.toml"
        )
        for index, error in sorted(outcomes.items())
    ]


@pytest.mark.parametrize(
    ("batch", "calls", "sizes"),
    [
        (None, [1, 1, 1], [None] * 3),
        (2, [2, 1], [2, 2, 1]),
        ("auto", [(5, "jax-eigh"), 2, 1], [2, 2, 1]),
    ],
)
def test_a_spectrum_that_fails_leaves_the_other_points(
    tmp_path, monkeypatch, launched_gpu, batch, calls, sizes
):
    path = spectral_points(tmp_path, "cuda")
    found, records = spectra_in_jax(path, tmp_path, monkeypatch, batch)
    assert found == calls and [record.get("batch") for record in records] == sizes
    assert records[1]["error"] == "injected"
    for index, frequency in ((0, 0.3), (2, 0.35)):
        assert (records[index]["engine"], records[index]["method"]) == ("jax-filter", "jax-eigh")
        assert records[index]["metrics"] == {"chi": pytest.approx(0, abs=1e-12)}
        with np.load(tmp_path / f"run/artifacts/points/{index:06d}/output.npz") as arrays:
            expected = np.sort(np.add.outer(frequency * np.arange(12), 0.5 * np.arange(10)).ravel())
            np.testing.assert_allclose(arrays["energies_ghz"], expected[:5], rtol=0, atol=1e-10)


@pytest.mark.parametrize("batch", [2, "auto"])
def test_a_batch_does_not_solve_what_construction_did(tmp_path, monkeypatch, launched_gpu, batch):
    document = _load_record(ROOT / "examples/fluxonium/system.toml")
    document["parameters"] = {"phi": {"value": 0.25, "unit": "Phi0"}}
    document["model"]["external_fluxes"] = [{"branch": "inductor", "value": {"parameter": "phi"}}]
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    base = {"format_version": "0.2.0", "kind": "spectrum", "system": "system.toml", "levels": 3}
    base |= {"parameters": {"phi": 0.25}, "needs": {"device": "cuda"}}
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    axis = {"id": "phi", "target": "parameters.phi", "values": [0.1, 0.2]}
    grid = {"format_version": "0.2.0", "base": "simulate.toml", "axes": [axis]}
    (tmp_path / "sweep.toml").write_text(tomli_w.dumps(grid))
    calls, records = spectra_in_jax(tmp_path / "sweep.toml", tmp_path, monkeypatch, batch)
    assert calls == [] and [record.get("batch") for record in records] == [None, None]
    assert {record["method"] for record in records} == {"scqubits-circuit"}


def test_a_spectral_sweep_on_a_gpu_needs_jax(tmp_path, monkeypatch, launched_gpu):
    path = spectral_points(tmp_path, "cuda")
    base = path.with_name("simulate.toml")
    base.write_text(tomli_w.dumps(_load_record(base) | {"engine": "cudensitymat"}))
    for name in ("named", "rerun", "unknown", "missing"):
        (tmp_path / name).mkdir()
    with pytest.raises(EngineSelectionError, match="cudensitymat solves single spectra"):
        compile_sweep(path, tmp_path / "named", [], ROOT)
    base.write_text(tomli_w.dumps({k: v for k, v in _load_record(base).items() if k != "engine"}))
    # A rerun keeps its source run's engine, which no longer solves a sweep.
    (tmp_path / "source").mkdir()
    (tmp_path / "source/run.toml").write_text(tomli_w.dumps({"engine": "cudensitymat"}))
    with pytest.raises(EngineSelectionError, match="cudensitymat solves single spectra"):
        compile_sweep(path, tmp_path / "rerun", [], ROOT, replay_source=tmp_path / "source")
    (tmp_path / "source/run.toml").write_text(tomli_w.dumps({"engine": "other"}))
    with pytest.raises(ValueError, match="spectrum requires engine .* on device cuda, not other"):
        compile_sweep(path, tmp_path / "unknown", [], ROOT, replay_source=tmp_path / "source")
    base.write_text(tomli_w.dumps(_load_record(base) | {"engine": "jax-davidson"}))

    def installed(package):
        if package == "jax-cuda13-plugin":
            raise PackageNotFoundError(package)
        return "installed"

    monkeypatch.setattr("entanglix.protocols.simulate.version", installed)
    with pytest.raises(EngineSelectionError, match="needs JAX's CUDA plugin; install the diff"):
        compile_sweep(path, tmp_path / "missing", [], ROOT)


def test_batches_are_declared_for_a_gpu(tmp_path):
    path, grid = sweep_files(tmp_path, axes=1)
    spectral, other = sweep_files(tmp_path / "spectral", kind="spectrum", axes=1)
    for source, content, changes, message in (
        (path, grid, {"batch": 2}, "does not support batching on a CPU"),
        (path, grid, {"batch": 2, "workers": 2}, "workers applies to device cpu and batch to"),
        (path, grid, {"batch": 0}, "batch"),
        (path, grid, {"batch": True}, "batch"),
        (path, grid, {"batch": "auto"}, "does not support batching on a CPU"),
        (path, grid, {"batch": "most"}, "batch"),
        (spectral, other, {"batch": 2}, "a spectral sweep does not support batching"),
    ):
        source.write_text(tomli_w.dumps(content | changes))
        target = Path(tempfile.mkdtemp(dir=tmp_path))
        with pytest.raises(ValueError, match=message):
            compile_sweep(source, target, [], ROOT)


@pytest.mark.gpu
def test_gpu_batches_agree_with_separate_points(tmp_path, gpu_repository):
    """Five drives in batches, where the fourth reaches its step limit."""
    path, grid = sweep_files(tmp_path, axes=1, device="cuda")
    document = _load_record(tmp_path / "system.toml")
    document["drives"] = [{"id": "x", "factors": ["r.position"]}]
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    base = _load_record(tmp_path / "simulate.toml")
    base["engine"] = "dynamiqs"
    base["evolution"] |= {"drive_amplitudes_ghz": {"x": 0.0}, "max_steps": 2000}
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    grid["axes"][0].update(
        target="evolution.drive_amplitudes_ghz.x", values=[0.0, 2e-4, 4e-4, 1e4, 6e-4]
    )
    runs = []
    for batch, chosen in (({}, None), ({"batch": 2}, 2), ({"batch": "auto"}, 5)):
        path.write_text(tomli_w.dumps(grid | batch))
        launched = sweep(path, runs_root=tmp_path / "runs", repository=gpu_repository)
        runs.append(Path(launched["path"]))
        record = read_run(runs[-1])
        assert launched["status"] == "completed", record["log_tail"]
        assert [item["index"] for item in record["result"]["failed_points"]] == [3]
        assert record["result"].get("batch") == chosen
    points = "artifacts/points/{:06d}"
    for run, sizes in ((runs[1], [2, 2, 2, 2, 1]), (runs[2], [5] * 5)):
        for index in (0, 1, 2, 4):
            place = points.format(index) + "/output.npz"
            with np.load(runs[0] / place) as alone, np.load(run / place) as together:
                assert alone.files == together.files
                for name in alone.files:
                    np.testing.assert_allclose(together[name], alone[name], rtol=0, atol=1e-9)
            found = _load_record(run / points.format(index) / "result.toml")
            assert found["batch"] == sizes[index]
        failure = _load_record(run / points.format(3) / "failure.toml")
        assert failure["error"] == "the solve did not finish within max_steps = 2000"
        assert failure["batch"] == sizes[3]
    names = ("integrity", "segments", "diagnostics")
    assert all(
        item.get("outcome", "pass") == "pass"
        for item in check_report(runs[1], names, gpu_repository)
    )
    replay = rerun(runs[2], repository=gpu_repository)
    assert read_run(Path(replay["path"]))["result"]["batch"] == 5


def test_every_point_makes_and_checks_a_plugin_engine(tmp_path, monkeypatch):
    from entanglix.engines import QuTiPIntegrator, selection
    from entanglix.protocols import _sweep_job

    installed, used = {"record_sha256": "launched"}, []

    class Engine(QuTiPIntegrator):
        def evolve(self, system, request):
            used.append(self)
            if len(used) == 3:
                installed["record_sha256"] = "changed"
            return super().evolve(system, request)

    monkeypatch.setattr(selection, "load_engine", lambda name: (Engine(), dict(installed)))
    monkeypatch.setattr(_sweep_job, "check_frozen", lambda *args: None)
    monkeypatch.setenv("ENTANGLIX_RUN_DIR", str(tmp_path / "run"))
    loaded, tasks = four_points(tmp_path, engine="fixture")
    (tmp_path / "run").mkdir()
    publish_toml(tmp_path / "run/run.toml", {"launch": {"selection": dict(installed)}})
    with pytest.raises(selection.EngineSelectionError, match="changed after launch"):
        list(_sweep_job.computed(loaded, tasks))
    assert len(used) == len(set(map(id, used))) == 3


def test_a_sweep_fails_only_when_every_point_does(tmp_path, runner_repository):
    path, _ = failing_sweep(tmp_path, runner_repository, (0, 1, 2))
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    record = read_run(Path(launched["path"]))
    assert launched["status"] == record["status"] == "failed"
    assert launched["failed_count"] == record["failed_count"] == 3
    assert "every point failed; point 0: out of memory" in record["log_tail"]
    assert "result" not in record and record["sweep_progress"]["completed_count"] == 0


@pytest.mark.parametrize("workers", [None, 2])
def test_integrity_covers_updated_points(tmp_path, runner_repository, workers):
    """An off-diagonal observable compares the job's operators with separately built ones."""
    system = _load_record(ROOT / "examples/fluxonium/system.toml")
    system["parameters"] = {
        "phi": {"value": 0.25, "unit": "Phi0"},
        "EL": {"value": 0.4, "unit": "GHz"},
    }
    system["model"]["external_fluxes"] = [{"branch": "inductor", "value": {"parameter": "phi"}}]
    system["model"]["branches"][1]["inductive_energy"] = {"parameter": "EL"}
    (tmp_path / "system.toml").write_text(tomli_w.dumps(system))
    state = np.zeros(6, dtype=complex)
    state[0], state[1] = 1 / np.sqrt(2), 1j / np.sqrt(2)
    np.savez(tmp_path / "state.npz", psi=state)
    spec = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "parameters": {"phi": 0.25, "EL": 0.4},
        "evolution": {
            "initial_state": "psi",
            "array_file": "state.npz",
            "times_ns": {"start": 0, "stop": 1, "count": 3},
            "observables": {"charge": "charge", "phase": "phase"},
        },
    }
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(spec))
    grid = {
        "format_version": "0.2.0",
        "base": "simulate.toml",
        "axes": [
            {"id": "phi", "target": "parameters.phi", "values": [0.1, 0.4]},
            {"id": "EL", "target": "parameters.EL", "values": [0.3, 0.7]},
        ],
        **({"workers": workers} if workers else {}),
    }
    path = tmp_path / "sweep.toml"
    path.write_text(tomli_w.dumps(grid))
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    assert launched["failed_count"] == 0, read_run(run)["log_tail"]
    [integrity] = check_report(run, ("integrity",), runner_repository)
    assert integrity["outcome"] == "pass"
    assert integrity["coverage"]["checked_points"] == [0, 1, 2, 3]


def as_0_1_0(run):
    """Rewrite a completed sweep's frozen inputs and records as release 0.1.0 wrote them.

    Its verification runs are bound to the rewritten result, as they were to the original.
    """
    metric = {"excited_population": {"kind": "endpoint_real", "observable": "excited"}}
    for path in [*run.glob("spec/points/*/plan.toml"), run / "spec/plan.toml"]:
        if path.exists():
            document = _load_record(path)
            del document["quantities"]
            document.update(format_version=1, metrics=metric, segment_tolerances={})
            path.chmod(0o644)
            path.write_text(tomli_w.dumps(document))
    for path in run.glob("spec/**/system.toml"):
        path.chmod(0o644)
        path.write_text(tomli_w.dumps({**_load_record(path), "format_version": 1}))
    for name, changes in {
        "simulate.toml": {"metrics": metric, "segment_tolerances": {"excited": 0.01}},
        "sweep.toml": {
            "evidence_metric": "excited_population",
            "expectation": {
                "metric": "excited_population",
                "axis": "f0",
                "direction": "decreasing",
            },
        },
        "sweep-manifest.toml": {},
    }.items():
        document = _load_record(run / "spec" / name)
        for field in ("quantities", "store"):
            document.pop(field, None)
        (run / "spec" / name).chmod(0o644)
        (run / "spec" / name).write_text(
            tomli_w.dumps({**document, "format_version": 1, **changes})
        )
    manifest = _load_record(run / "run.toml")
    manifest["spec_sha256"] = {
        name: _digest((run / "spec" / name).read_bytes()) for name in manifest["spec_sha256"]
    }
    publish_toml(run / "run.toml", manifest, replace=True)
    for path in [*run.glob("artifacts/points/*/result.toml"), run / "result.toml"]:
        result = _load_record(path)
        for field in ("record_version", "archived_only", "unavailable", "store"):
            result.pop(field, None)
        for field in ("failed_points", "workers", "smallest_overlaps"):
            result.pop(field, None)
        result["metrics"] = {"excited_population": result["metrics"]["excited"]}
        if "summary" in result:
            result["summary"] = {"excited_population": result["summary"]["excited"]}
            for artifact in result["artifacts"].values():
                artifact["sha256"] = _digest((run / artifact["path"]).read_bytes())
        publish_toml(path, result, replace=True)
    binding = {
        "source_result_sha256": _digest((run / "result.toml").read_bytes()),
        "source_artifact_sha256": result["artifacts"]["output"]["sha256"],
    }
    for path in run.parent.glob("*/run.toml"):
        manifest = _load_record(path)
        if manifest["protocol"] == "verification":
            manifest["launch"].update(binding)
            publish_toml(path, manifest, replace=True)
            report = _load_record(path.with_name("result.toml"))
            publish_toml(path.with_name("result.toml"), {**report, **binding}, replace=True)


def test_a_run_of_an_earlier_release_stays_readable(tmp_path, runner_repository):
    from entanglix.catalog import register_result
    from entanglix.mcp_views import run_view
    from entanglix.runner import list_runs

    path, _ = sweep_files(tmp_path, axes=1)
    run = Path(sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)["path"])
    check_report(run, ("integrity",), runner_repository)
    before = read_run(run)
    values = before["result"]["metrics"]["excited"]
    as_0_1_0(run)
    record = read_run(run)
    assert record["status"] == "completed" and record["failed_count"] == 0
    assert record["result"]["metrics"] == {"excited_population": values}
    progress = record["sweep_progress"]["completed_points"]
    assert [item["metrics"]["excited_population"] for item in progress] == values
    # Its check history is kept; whatever parses its frozen inputs is refused.
    [verified] = record["verification"]
    assert verified["status"] == "completed" and verified["source_matches"]
    assert verified["checks"] == before["verification"][0]["checks"]
    assert [item["name"] for item in verified["checks"]] == ["integrity"]
    assert record["check_listing"]["checks"] == []
    assert "format_version" in record["check_listing"]["reason"]
    assert run_view(record)["result"]["metrics"] == {"excited_population": values}
    assert [item["status"] for item in list_runs(tmp_path / "runs")] == ["completed"] * 2
    with pytest.raises(ValueError, match="format_version"):
        check_run(run, ("integrity",), repository=runner_repository)
    with pytest.raises(ValueError, match="format_version"):
        rerun(run, repository=runner_repository)
    with pytest.raises(ValueError, match="format_version"):
        register_result(run, "device", claim="an earlier point", point=1)


@pytest.mark.parametrize(
    ("target", "value", "message"),
    [
        ("parameters.f0", -0.1, "positive finite"),
        ("evolution.carriers.drive.frequency_ghz", 0.0, "greater than 0"),
        ("evolution.frame.frequencies_ghz.r", -0.1, "greater than or equal to 0"),
    ],
)
def test_invalid_point_domains_reject_before_admission(tmp_path, target, value, message):
    path, grid = sweep_files(tmp_path, axes=1)
    document = _load_record(tmp_path / "system.toml")
    document["drives"] = [{"id": "drive", "factors": ["r.position"]}]
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    base = _load_record(tmp_path / "simulate.toml")
    base["evolution"].update(
        drive_amplitudes_ghz={"drive": 0.0},
        carriers={"drive": {"frequency_ghz": 0.2, "phase_rad": 0.0}},
        frame={"rwa": True, "frequencies_ghz": {"r": 0.2}},
    )
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    grid["axes"][0].update(target=target, values=[0.2, value])
    path.write_text(tomli_w.dumps(grid))
    target = tmp_path / "compiled"
    target.mkdir()
    with pytest.raises(ValueError, match=message):
        compile_sweep(path, target, [], ROOT)


@pytest.mark.parametrize("kind", ["lindblad", "spectrum"])
def test_workers_agree_with_one_process(tmp_path, runner_repository, kind):
    path, grid = sweep_files(tmp_path, kind=kind)
    runs = []
    for workers in (None, 2, 8):
        if workers is not None:
            grid["workers"] = workers
        path.write_text(tomli_w.dumps(grid))
        launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
        runs.append(Path(launched["path"]))
        assert launched["status"] == "completed", read_run(runs[-1])["log_tail"]
    one, two, eight = (read_run(run)["result"] for run in runs)
    assert "workers" not in _load_record(runs[0] / "spec/sweep.toml")
    assert one["workers"] == 1 and "threads_per_worker" not in one
    assert two["workers"] == 2 and two["threads_per_worker"] == 1
    # No more workers than points.
    assert eight["workers"] == 4
    for name, values in one["metrics"].items():
        np.testing.assert_allclose(two["metrics"][name], values, atol=1e-9)
        np.testing.assert_allclose(eight["metrics"][name], values, atol=1e-9)
    for index in range(4):
        with (
            np.load(runs[0] / f"artifacts/points/{index:06d}/output.npz") as first,
            np.load(runs[1] / f"artifacts/points/{index:06d}/output.npz") as second,
        ):
            assert first.files == second.files
            for name in first.files:
                np.testing.assert_allclose(second[name], first[name], atol=1e-9)
    assert [item["index"] for item in read_run(runs[1])["sweep_progress"]["completed_points"]] == [
        0,
        1,
        2,
        3,
    ]
    replay = rerun(runs[1], repository=runner_repository)
    assert read_run(Path(replay["path"]))["result"]["workers"] == 2


def test_workers_are_declared_and_previewed(tmp_path):
    path, grid = sweep_files(tmp_path, axes=1)
    grid["workers"] = 5
    path.write_text(tomli_w.dumps(grid))
    target = tmp_path / "compiled"
    target.mkdir()
    gate = compile_sweep(path, target, [], ROOT)
    assert gate["preview"]["execution"]["workers"] == 2
    for value in (0, -1, 1.5, True, "auto"):
        grid["workers"] = value
        path.write_text(tomli_w.dumps(grid))
        with pytest.raises(ValueError, match="workers"):
            compile_sweep(path, tmp_path / "refused", [], ROOT)


def test_cuda_points_run_one_at_a_time(tmp_path, monkeypatch):
    path, grid = sweep_files(tmp_path, axes=1)
    grid["workers"] = 2
    path.write_text(tomli_w.dumps(grid))
    target = tmp_path / "compiled"
    target.mkdir()
    monkeypatch.setattr(
        "entanglix.protocols.sweep.compile_base",
        lambda *args, **kwargs: ({"device": "cuda", "kind": "lindblad"}, None),
    )
    with pytest.raises(ValueError, match="CUDA points run one at a time"):
        compile_sweep(path, target, [], ROOT)


def test_a_point_failing_on_one_worker_leaves_the_others(tmp_path, runner_repository):
    path, _ = failing_sweep(tmp_path, runner_repository, (1,), workers=2)
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    record = read_run(Path(launched["path"]))
    assert launched["status"] == "completed" and launched["failed_count"] == 1
    assert [item["index"] for item in record["result"]["failed_points"]] == [1]
    assert record["sweep_progress"]["completed_count"] == 2
    assert "out of memory: MemoryError: injected" in record["log_tail"]


# Waits until point 0 is published, so the fault cannot win the race with it.
AFTER_FIRST = (
    'import time\n            while not (run / "artifacts/points/000000/result.toml").exists(): '
    "time.sleep(0.01)\n            "
)


@pytest.mark.parametrize("fault", ["killed worker", "killed job", "changed input"])
def test_a_lost_process_or_changed_input_fails_a_parallel_sweep(tmp_path, runner_repository, fault):
    path, _ = failing_sweep(
        tmp_path,
        runner_repository,
        (2,),
        workers=2,
        fault=AFTER_FIRST
        + {
            "killed worker": "os.kill(os.getpid(), 9)",
            # The worker outlives its parent unless it ends with it.
            "killed job": "os.kill(os.getppid(), 9); time.sleep(60)",
            "changed input": 'changed = run / "spec/points/000002/plan.toml"; '
            'changed.chmod(0o644); changed.write_bytes(b"#" + changed.read_bytes())',
        }[fault],
    )
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    record = read_run(run)
    assert launched["status"] == record["status"] == "failed"
    assert record["finished"]["usage"]["wall_seconds"] < 30
    assert 0 in [item["index"] for item in record["sweep_progress"]["completed_points"]]
    assert "result" not in record and launched["failed_count"] == 0
    with pytest.raises(ProcessLookupError):
        os.killpg(record["start"]["process_group"], 0)
    expected = {
        "killed worker": "a sweep worker ended unexpectedly; exhausted memory is a possible cause",
        "killed job": "SIGKILL",
        "changed input": "frozen input digest mismatch: points/000002/plan.toml",
    }[fault]
    assert expected in record["log_tail"]


def test_a_fatal_error_starts_no_queued_point(tmp_path, runner_repository):
    """Point 1 is running when point 0 ends the sweep, so it finishes; point 2 never starts."""
    path, _ = failing_sweep(
        tmp_path,
        runner_repository,
        (0, 1),
        workers=2,
        fault="import time\n            if index == 0:\n"
        '                while not (run / "artifacts/points/000001").exists(): time.sleep(0.01)\n'
        '                raise EngineSelectionError("engine installation changed")\n'
        "            time.sleep(1)",
    )
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    record = read_run(run)
    assert launched["status"] == "failed" and launched["failed_count"] == 0
    assert "engine installation changed" in record["log_tail"]
    assert [item["index"] for item in record["sweep_progress"]["completed_points"]] == [1]
    assert sorted(path.name for path in (run / "artifacts/points").iterdir()) == [
        "000000",
        "000001",
    ]


def test_cancelling_a_parallel_sweep_leaves_no_worker(tmp_path, runner_repository):
    from entanglix.runner import abort_run

    path, _ = failing_sweep(
        tmp_path,
        runner_repository,
        (1, 2),
        workers=2,
        fault=AFTER_FIRST + '(run / "artifacts/ready").touch(); time.sleep(60)',
    )
    runs = tmp_path / "runs"
    supervisor = subprocess.Popen(
        [sys.executable, "-m", "entanglix", "sweep", str(path), "--runs-root", str(runs)],
        env=os.environ | {"PYTHONPATH": str(runner_repository / "src")},
        cwd=runner_repository,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        run = wait_for(
            lambda: next((p.parent.parent for p in runs.glob("*/*/artifacts/ready")), None)
        )
        abort_run(run)
        supervisor.communicate(timeout=20)
        record = read_run(run)
        assert record["status"] == "aborted"
        assert record["sweep_progress"]["completed_count"] == 1
        with pytest.raises(ProcessLookupError):
            os.killpg(record["start"]["process_group"], 0)
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.communicate(timeout=10)


def test_a_group_of_a_circuit_in_a_composite_is_a_frame_target():
    frequencies = {"chip.theta1": 5.0, "q": 4.0}
    document = {"evolution": {"frame": {"frequencies_ghz": frequencies}}}
    set_target(document, "evolution.frame.frequencies_ghz.chip.theta1", 5.5)
    assert frequencies == {"chip.theta1": 5.5, "q": 4.0}
    with pytest.raises(ValueError, match="must name a declared scalar"):
        set_target(document, "evolution.frame.frequencies_ghz.chip.theta2", 5.5)


def test_a_sweep_uses_one_solver_for_every_point(tmp_path, runner_repository):
    """At half a flux quantum a symmetric SQUID has no Josephson energy, so its charge is stored
    sparse and the point alone would take the sparse solver."""

    def value(number, unit="GHz"):
        return {"value": number, "unit": unit}

    def junction(name, nodes, energy):
        energies = {"josephson_energy": value(energy), "charging_energy": value(20.0)}
        return {"id": name, "kind": "JJ", "nodes": nodes, **energies}

    def capacitor(name, nodes, energy):
        return {"id": name, "kind": "C", "nodes": nodes, "charging_energy": value(energy)}

    document = {
        "format_version": "0.2.0",
        "id": "squid",
        "units": {"energy": "GHz", "time": "ns"},
        "parameters": {"phi": value(0.3, "Phi0")},
        "model": {
            "kind": "circuit",
            "nodes": [0, 1, 2],
            "ground": 0,
            "transformation": [[1, 0], [0, 1]],
            "offset_charges": {"1": 0.1, "2": 0.2},
            "branches": [
                junction("a", [0, 1], 8.0),
                junction("b", [0, 1], 8.0),
                junction("c", [0, 2], 15.0),
                capacitor("s1", [0, 1], 0.3),
                capacitor("s2", [0, 2], 0.28),
                capacitor("s12", [1, 2], 6.0),
            ],
            "external_fluxes": [{"branch": "b", "value": {"parameter": "phi"}}],
        },
        "truncation": {
            "cutoffs": {"theta1": 20, "theta2": 20},
            "hierarchy": [[1], [2]],
            "hierarchy_levels": [32, 32],
        },
    }
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    alone = [
        choose_solver(load_system(tmp_path / "system.toml", parameters={"phi": phi}), 8)
        for phi in (0.3, 0.5)
    ]
    assert alone == ["scipy-eigh", "scipy-eigsh"]
    base = {"format_version": "0.2.0", "system": "system.toml", "kind": "spectrum", "levels": 8}
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps({**base, "parameters": {"phi": 0.3}}))
    axis = {"id": "phi", "target": "parameters.phi", "values": [0.3, 0.5]}
    grid = {"format_version": "0.2.0", "base": "simulate.toml", "axes": [axis], "workers": 2}
    (tmp_path / "sweep.toml").write_text(tomli_w.dumps(grid))
    job = sweep(tmp_path / "sweep.toml", runs_root=tmp_path / "runs", repository=runner_repository)
    assert job["exit_code"] == 0, read_run(Path(job["path"]))["log_tail"]
    points = sorted((Path(job["path"]) / "artifacts/points").glob("*/result.toml"))
    assert [_load_record(point)["method"] for point in points] == ["scipy-eigh"] * 2
