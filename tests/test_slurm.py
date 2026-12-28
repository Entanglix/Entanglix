"""Jobs handed to Slurm, with stand-in commands that run each job as a local process."""

import fcntl
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from test_calibrate import sweep_points, write_spec
from test_control import control_files as control_files
from test_control_investigations import plugin_repository as plugin_repository
from test_installation import fake_installation, plugin_project
from test_investigation_admission import study as study
from test_simulate import gpu_repository as gpu_repository
from test_simulate import protocol_files
from test_sweep import sweep_files

from entanglix import installation, launches, runner
from entanglix import slurm as slurm_jobs
from entanglix.cli import _print_installation_result
from entanglix.corrector.verification import check_run
from entanglix.investigations import read_investigation, stop_investigation
from entanglix.launches import launch_job
from entanglix.protocols.calibrate import calibrate
from entanglix.protocols.control import control
from entanglix.protocols.simulate import simulate
from entanglix.protocols.sweep import sweep
from entanglix.runner import (
    RunHandle,
    _load_record,
    _read_attempt,
    abort_run,
    list_runs,
    publish_toml,
    read_run,
    record_reconciliation,
    rerun,
    run_script,
)

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "examples/two-level/system.toml"
RESULT = """import os
from pathlib import Path
from entanglix.runner import publish_toml
run = Path(os.environ["ENTANGLIX_RUN_DIR"])
value = float((run / "spec/value.txt").read_text())
publish_toml(run / "result.toml", {"engine": "authored", "metrics": {"value": value}})
"""
LOOP = "import time\nfrom pathlib import Path\nPath('ready').touch()\ntime.sleep(60)\n"


def wait_for(predicate, seconds=30):
    expires = time.monotonic() + seconds
    while time.monotonic() < expires:
        if value := predicate():
            return value
        time.sleep(0.02)
    pytest.fail("the job did not reach the expected state")


class Slurm:
    """The stand-in's folder: what it was asked for, and how it should behave."""

    def __init__(self, folder, settings):
        self.folder, self.settings = folder, settings

    def behave(self, mode=""):
        (self.folder / "mode").write_text(mode)

    def jobs(self):
        return [json.loads(path.read_text()) for path in sorted(self.folder.glob("*.json"))]

    def calls(self, command):
        path = self.folder / "calls"
        return path.read_text().split().count(command) if path.exists() else 0

    def release(self):
        self.behave()
        subprocess.run([self.folder / "bin/release"], check=True)

    def signal(self, run, sig):
        """Signal everything of a run's job, as Slurm does on its node."""
        job = next(job for job in self.jobs() if job["name"] == f"entanglix-{run.name}")
        groups = [job["group"]]
        if (run / "runner/started.toml").exists():
            groups.append(_load_record(run / "runner/started.toml")["process_group"])
        for group in groups:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass

    def suspend(self, run):
        self.signal(run, signal.SIGSTOP)
        path = next(p for p in self.folder.glob("*.json") if run.name in p.read_text())
        path.write_text(json.dumps({**json.loads(path.read_text()), "state": "SUSPENDED"}))


@pytest.fixture
def slurm(tmp_path, monkeypatch):
    if sys.platform != "linux":
        pytest.skip("Slurm runs its jobs on Linux")
    folder = tmp_path / "slurm"
    commands = folder / "bin"
    commands.mkdir(parents=True)
    source = (Path(__file__).parent / "data/slurm_stand_in.py").read_text()
    for name in ("sbatch", "squeue", "scancel", "srun", "nvidia-smi", "release"):
        (commands / name).write_text(f"#!{sys.executable}\n{source}")
        (commands / name).chmod(0o755)
    settings = tmp_path / "config/entanglix/slurm.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text('cpu = ["--partition=short", "--time=60"]\n')
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
    monkeypatch.setenv("SLURM_STAND_IN", str(folder))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURMD_NODENAME", raising=False)
    monkeypatch.setattr(slurm_jobs, "_answer", (-math.inf, {}))
    flock = fcntl.flock

    def without_other_nodes(descriptor, operation):
        """Hide the locks of submitted jobs, which another node would hold."""
        try:
            flock(descriptor, operation)
        except BlockingIOError:
            if not Path(f"/proc/self/fd/{descriptor}/runner/slurm.toml").exists():
                raise

    monkeypatch.setattr(fcntl, "flock", without_other_nodes)
    stand_in = Slurm(folder, settings)
    yield stand_in
    for job in stand_in.jobs():
        if "group" in job:
            run = Path(job["output"]).parents[1]
            stand_in.signal(run, signal.SIGCONT)
            stand_in.signal(run, signal.SIGKILL)


@pytest.fixture
def script(tmp_path, runner_repository):
    """Launch an authored script without waiting, as a detached launch does."""
    value = tmp_path / "value.txt"
    value.write_text("1")

    def launch(source=RESULT, detached=True, **options):
        path = tmp_path / "job.py"
        path.write_text(source)
        arguments = {
            "system": SYSTEM,
            "script": path,
            "inputs": {"value.txt": value},
            "runs_root": tmp_path / "runs",
            "repository": runner_repository,
            **options,
        }
        result = launch_job("run_script", arguments) if detached else run_script(**arguments)
        return Path(result["path"]) if detached else result

    return launch


def finished(run):
    return wait_for(lambda: r if (r := _read_attempt(run))["status"] != "active" else None)


def submitted(run):
    """The admission of a detached launch comes just before its submission."""
    wait_for((run / "runner/slurm.toml").exists)
    return run


def unlocked(run):
    """Own a run on another node, which does not see this one's locks."""
    return RunHandle(run, os.open(run, os.O_RDONLY))


def only_run(root):
    return next((path.parent for path in root.glob("*/*/run.toml")), None)


@pytest.mark.parametrize("kind", ["script", "simulate", "sweep", "calibrate", "control", "check"])
def test_every_kind_of_job_gives_the_result_of_a_local_run(
    slurm, tmp_path, request, control_files, kind
):
    repository = request.getfixturevalue(
        "differentiable_repository" if kind == "control" else "runner_repository"
    )
    files = tmp_path / "files"
    if kind == "script":
        launch = request.getfixturevalue("script")
    elif kind in {"simulate", "check"}:
        path, _ = protocol_files(files)
    elif kind == "sweep":
        files.mkdir()
        path, _ = sweep_files(files)
    elif kind == "calibrate":
        files.mkdir()
        path = write_spec(files, [sweep_points(files, np.random.default_rng(20))])
    results = {}
    for place in ("slurm", "local"):
        root = tmp_path / place
        if place == "local":
            slurm.settings.unlink()
        if kind == "script":
            done = launch(detached=False, runs_root=root)
        elif kind == "control":
            done = control(control_files[0], runs_root=root, repository=repository)
        else:
            function = {"sweep": sweep, "calibrate": calibrate}.get(kind, simulate)
            done = function(path, runs_root=root, repository=repository)
            if kind == "check":
                done = check_run(Path(done["path"]), ("integrity",), repository=repository)
        record = read_run(Path(done["path"]))
        assert (done["status"], done["exit_code"]) == ("completed", 0), record["log_tail"]
        assert record["manifest"]["executor"] == place
        result = record["result"]
        results[place] = result.get("metrics"), result.get("solutions"), done.get("failed_count")
        if place == "slurm":
            job = slurm.jobs()[-1]
            assert record["slurm"] == {"job": job["number"]}
            assert job["name"] == f"entanglix-{record['manifest']['run_id']}"
            assert {"--partition=short", "--no-requeue"} < set(job["arguments"])
            # The job deletes this file just after it records its end.
            shared = Path(done["path"]) / "runner/subsystems.pickle"
            wait_for(lambda shared=shared: not shared.exists())
    assert results["slurm"] == results["local"]
    assert len(slurm.jobs()) == (2 if kind == "check" else 1)


def test_a_wrong_input_or_device_is_refused_before_submission(
    slurm, script, tmp_path, runner_repository
):
    path, spec = protocol_files(tmp_path / "files")
    path.write_text(tomli_w.dumps(spec | {"kind": "unknown"}))
    with pytest.raises(ValueError):
        simulate(path, runs_root=tmp_path / "runs", repository=runner_repository)
    slurm.settings.write_text('cuda = ["--gres=gpu:1"]\n')
    with pytest.raises(ValueError, match=r"slurm\.toml needs cpu = \[...\]"):
        script()
    assert slurm.jobs() == [] and only_run(tmp_path / "runs") is None


def test_a_queued_job_keeps_its_inputs_and_shows_its_state(slurm, script, tmp_path):
    slurm.behave("hold")
    run = submitted(script(timeout_seconds=90))
    (tmp_path / "value.txt").write_text("2")
    record = read_run(run)
    job = slurm.jobs()[0]
    assert record["status"] == "active" and "start" not in record
    assert record["slurm"] == {"job": job["number"], "state": "PENDING", "reason": "None"}
    assert list_runs(tmp_path / "runs")[0]["slurm"]["state"] == "PENDING"
    # The declared timeout replaces the settings' limit, with time to start.
    assert [a for a in job["arguments"] if a.startswith("--time=")] == ["--time=60", "--time=7"]
    slurm.release()
    record = finished(run)
    assert record["status"] == "completed" and record["result"]["metrics"]["value"] == 1
    assert record["finished"]["usage"]["wall_seconds"] > 0


def test_one_answer_serves_many_runs_but_never_hides_a_new_one(slurm, script, tmp_path):
    slurm.behave("hold")
    first = submitted(script())
    second = submitted(script())
    before = slurm.calls("squeue")
    assert {_read_attempt(run)["status"] for run in (first, second, first)} == {"active"}
    assert slurm.calls("squeue") == before + 1
    # The held answer does not contain this job; it is no evidence that the job is missing.
    third = submitted(script())
    assert _read_attempt(third)["status"] == "active"
    assert slurm.calls("squeue") == before + 2


@pytest.mark.parametrize("state", ["queued", "running", "suspended"])
def test_abort_ends_a_job_in_every_state_once(slurm, script, state):
    if state == "queued":
        slurm.behave("hold")
    run = submitted(script(LOOP))
    if state != "queued":
        wait_for((run / "artifacts/ready").exists)
    if state == "suspended":
        slurm.suspend(run)
        assert _read_attempt(run)["slurm"]["state"] == "SUSPENDED"
    assert abort_run(run)["abort_requested"]
    record = finished(run)
    assert (record["status"], record["finished"]["exit_code"]) == ("aborted", 130)
    assert (record["finished"]["usage"]["wall_seconds"] == 0) == (state == "queued")
    with pytest.raises(ValueError, match="only an active"):
        abort_run(run)


def test_a_job_that_starts_during_its_abort_is_recorded_once(slurm, script, monkeypatch):
    slurm.behave("hold")
    run = submitted(script(LOOP))
    ask = slurm_jobs._slurm

    def started_first(*command, **arguments):
        # The runner can see the request before Slurm is asked anything.
        assert (run / "runner/abort.toml").exists()
        if command[0] == "scancel" and slurm.jobs()[0]["state"] == "PENDING":
            slurm.release()
        return ask(*command, **arguments)

    monkeypatch.setattr(slurm_jobs, "_slurm", started_first)
    abort_run(run)
    record = finished(run)
    assert record["status"] == "aborted" and "start" in record
    assert "entanglix: abort; terminating" in record["log_tail"]


@pytest.mark.parametrize(("node", "quiet"), [("same", 0), ("same", 1), ("another", 1)])
def test_an_abort_during_the_submission_leaves_no_job(slurm, script, monkeypatch, node, quiet):
    slurm.behave("hold")
    ask = slurm_jobs._slurm
    asked = []

    def aborted_meanwhile(*command, **arguments):
        if command[0] == "sbatch":
            run = only_run(Path(slurm.folder).parent / "runs")
            if node == "another":  # The launch's lock is not visible there.
                monkeypatch.setattr(runner, "own", unlocked)
            aborting.submit(abort_run, run)
            # Slurm accepts the job after the abort's first question, or after it asks no more.
            wait_for(lambda: asked and time.monotonic() - asked[-1] >= quiet)
        answer = ask(*command, **arguments)
        asked.append(time.monotonic())
        return answer

    monkeypatch.setattr(slurm_jobs, "_slurm", aborted_meanwhile)
    # A detached launch does not wait for its job.
    launch = Path(slurm.folder).parent / "launch"
    launch.mkdir()
    monkeypatch.setattr(launches, "current_launch", ContextVar("launch", default=launch))
    with ThreadPoolExecutor() as aborting:
        run = Path(script(LOOP, detached=False)["path"])
    assert _read_attempt(run)["status"] == "aborted"
    assert [job["state"] for job in slurm.jobs()] == ["CANCELLED"]


def test_an_abort_leaves_a_run_that_was_reconciled_meanwhile(slurm, script, monkeypatch):
    slurm.behave("hold")
    run = submitted(script())
    ask = slurm_jobs._slurm

    def reconciled_meanwhile(*command, **arguments):
        answer = ask(*command, **arguments)
        if command[0] == "squeue" and slurm.jobs()[0]["state"] == "CANCELLED":
            monkeypatch.setattr(slurm_jobs, "_slurm", ask)
            record_reconciliation(run, last_observed_state="cancelled")
        return answer

    monkeypatch.setattr(slurm_jobs, "_slurm", reconciled_meanwhile)
    abort_run(run)
    assert (run / "runner/reconciled.toml").exists() and not (run / "FINISHED").exists()


def test_a_run_that_ends_during_its_reconciliation_is_not_reconciled(slurm, script, monkeypatch):
    slurm.behave("lose-unclear")
    run = Path(script(detached=False)["path"])
    ask = slurm_jobs._slurm

    def ended_meanwhile(*command, **arguments):
        runner.record_unstarted(unlocked(run), "ended on another node", status="aborted")
        slurm.behave()
        return ask(*command, **arguments)

    monkeypatch.setattr(slurm_jobs, "_slurm", ended_meanwhile)
    with pytest.raises(ValueError, match="finished attempt"):
        record_reconciliation(run, last_observed_state="unknown")
    assert not (run / "runner/reconciled.toml").exists()


@pytest.mark.parametrize("state", ["not accepted", "queued", "running", "finished"])
def test_an_interrupted_submission_is_aborted_wherever_its_job_is(
    slurm, script, monkeypatch, state
):
    slurm.behave("hold" if state == "queued" else "")
    ask = slurm_jobs._slurm

    def interrupted(*command, **arguments):
        if command[0] != "sbatch":
            return ask(*command, **arguments)
        if state != "not accepted":
            ask(*command, **arguments)
        if state == "finished":  # Another node does not see this launch's lock.
            run = only_run(Path(slurm.folder).parent / "runs")
            owner = unlocked(run)
            job = subprocess.Popen(["true"], start_new_session=True)
            job.wait()
            runner.record_start(owner, process_group=job.pid)
            usage = {"wall_seconds": 1, "gpu_seconds": 0}
            runner.record_finish(owner, status="completed", exit_code=0, **usage)
        raise KeyboardInterrupt

    monkeypatch.setattr(slurm_jobs, "_slurm", interrupted)
    result = script(LOOP, detached=False)
    if state == "finished":
        assert (result["status"], result["exit_code"]) == ("completed", 0)
        return
    assert (result["status"], result["exit_code"]) == ("aborted", 130)
    record = _read_attempt(Path(result["path"]))
    assert "abort_request" in record and ("start" in record) == (state == "running")
    assert (record["finished"]["usage"]["wall_seconds"] > 0) == (state == "running")
    wait_for(lambda: not slurm_jobs.jobs())


def test_a_lost_job_reads_as_interrupted_and_ends_a_waiting_command(slurm, script, tmp_path):
    (tmp_path / "job.py").write_text(LOOP)
    command = subprocess.Popen(
        [
            *("entanglix", "run-script", str(tmp_path / "job.py"), "--system", str(SYSTEM)),
            *("--runs-root", str(tmp_path / "runs")),
        ],
        env=os.environ | {"PYTHONPATH": str(tmp_path / "cpu-runner/checkout/src")},
        stdout=subprocess.PIPE,
        text=True,
    )
    run = wait_for(lambda: only_run(tmp_path / "runs"), 60)
    wait_for((run / "artifacts/ready").exists, 60)
    with pytest.raises(ValueError, match="still"):
        record_reconciliation(run, last_observed_state="too early")
    slurm.signal(run, signal.SIGKILL)
    output, _ = command.communicate(timeout=30)
    assert command.returncode == 64 and json.loads(output)["status"] == "interrupted"
    (run / "runner/subsystems.pickle").touch()
    record_reconciliation(run, last_observed_state="lost")
    assert not (run / "runner/subsystems.pickle").exists()
    record = read_run(run)
    assert record["status"] == "interrupted" and record["reconciliation"]["usage"]["uncertain"]


def test_a_time_limit_is_recorded_as_aborted_with_slurms_reason(slurm, script):
    run = submitted(script(LOOP))
    wait_for((run / "artifacts/ready").exists)
    with (run / "runner/slurm.log").open("a") as log:
        log.write("slurmstepd: error: *** JOB 1 CANCELLED DUE TO TIME LIMIT ***\n")
    os.killpg(slurm.jobs()[0]["group"], signal.SIGTERM)
    record = finished(run)
    assert record["status"] == "aborted" and "DUE TO TIME LIMIT" in record["log_tail"]


def test_a_refused_submission_is_a_failed_run_with_slurms_message(slurm, script):
    slurm.behave("refuse")
    result = script(detached=False)
    record = read_run(Path(result["path"]))
    assert (result["status"], result["exit_code"]) == ("failed", 64)
    assert "Invalid account specified" in record["log_tail"] and "slurm" not in record


@pytest.mark.parametrize("answer", ["unclear", "killed"])
def test_an_unclear_submission_is_found_by_name(slurm, script, answer):
    slurm.behave(f"accept-{answer}")
    run = submitted(script())
    assert _load_record(run / "runner/slurm.toml")["job"] == slurm.jobs()[0]["number"]
    slurm.release()
    assert finished(run)["status"] == "completed" and len(slurm.jobs()) == 1


@pytest.mark.parametrize("settled", ["reconciled", "aborted"])
def test_a_job_that_appears_after_its_run_was_settled_does_not_compute(slurm, script, settled):
    slurm.behave("lose-unclear")
    result = script(detached=False)
    run = Path(result["path"])
    assert (result["status"], result["exit_code"]) == ("unknown", 64)
    assert "may have accepted" in result["reason"] and _read_attempt(run)["status"] == "unknown"
    slurm.behave()
    if settled == "reconciled":
        record_reconciliation(run, last_observed_state="submission unclear")
    else:
        abort_run(run)
    status = {"reconciled": "interrupted"}.get(settled, settled)
    assert _read_attempt(run)["status"] == status
    late = subprocess.run(
        [sys.executable, "-m", "entanglix.slurm", str(run)],
        env=os.environ | {"SLURM_JOB_ID": "7"},
        capture_output=True,
        text=True,
    )
    assert late.returncode == 64 and "settled before its job started" in late.stderr
    assert _read_attempt(run)["status"] == status
    assert not (run / "runner/started.toml").exists() and slurm.jobs() == []


@pytest.mark.parametrize("after", [False, True])
def test_a_launch_lost_around_its_submission_is_not_repeated(slurm, script, monkeypatch, after):
    ask = slurm_jobs._slurm
    slurm.behave("hold")

    class Lost(BaseException):
        pass

    def lost(*command, **arguments):
        if command[0] == "sbatch":
            if after:
                ask(*command, **arguments)
            raise Lost
        return ask(*command, **arguments)

    monkeypatch.setattr(slurm_jobs, "_slurm", lost)
    with pytest.raises(Lost):
        script(detached=False)
    run = only_run(Path(slurm.folder).parent / "runs")
    assert not (run / "runner/slurm.toml").exists()
    assert _read_attempt(run)["status"] == ("active" if after else "unknown")
    if after:
        slurm.release()
        record = finished(run)
        # The compute node records the number that the launch could not.
        assert record["slurm"]["job"] == slurm.jobs()[0]["number"]
        assert record["status"] == "completed"
    assert len(slurm.jobs()) == int(after)


def test_no_answer_from_slurm_reads_as_unknown_until_the_end_is_recorded(slurm, script):
    run = submitted(script(LOOP))
    wait_for((run / "artifacts/ready").exists)
    slurm.behave("silent")
    record = _read_attempt(run)
    assert record["status"] == "unknown" and "Unable to contact" in record["slurm"]["error"]
    with pytest.raises(OSError, match="Unable to contact"):
        record_reconciliation(run, last_observed_state="unknown")
    # The runner sees the request on the shared storage.
    with pytest.raises(OSError, match="Unable to contact"):
        abort_run(run)
    wait_for((run / "FINISHED").exists)
    assert _read_attempt(run)["status"] == "aborted"


@pytest.mark.parametrize("ending", [signal.SIGINT, signal.SIGHUP])
def test_ctrl_c_aborts_a_queued_job_and_a_lost_connection_leaves_it(
    slurm, runner_repository, tmp_path, ending
):
    slurm.behave("hold")
    (tmp_path / "job.py").write_text(LOOP)
    command = subprocess.Popen(
        [
            *("entanglix", "run-script", str(tmp_path / "job.py"), "--system", str(SYSTEM)),
            *("--runs-root", str(tmp_path / "runs")),
        ],
        env=os.environ | {"PYTHONPATH": str(runner_repository / "src")},
        stdout=subprocess.PIPE,
        text=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),
    )
    run = wait_for(lambda: only_run(tmp_path / "runs"), 60)
    submitted(run)
    time.sleep(0.5)
    command.send_signal(ending)
    output, _ = command.communicate(timeout=30)
    if ending == signal.SIGINT:
        assert command.returncode == 130 and json.loads(output)["status"] == "aborted"
    else:
        assert command.returncode == -signal.SIGHUP
    assert _read_attempt(run)["status"] == ("aborted" if ending == signal.SIGINT else "active")


def test_a_job_uses_the_subsystems_that_its_launch_solved(slurm, tmp_path, runner_repository):
    worker = runner_repository / "src/entanglix/protocols/_plan_job.py"
    text = worker.read_text()
    assert "(handed_over() or SystemLoader())" in text
    worker.write_text(text.replace("(handed_over() or SystemLoader())", "handed_over()"))
    path, _ = protocol_files(tmp_path / "files")
    done = simulate(path, runs_root=tmp_path / "runs", repository=runner_repository)
    assert done["exit_code"] == 0, read_run(Path(done["path"]))["log_tail"]


def test_a_job_refuses_packages_changed_after_its_launch(slurm, script, runner_repository):
    slurm.behave("hold")
    run = submitted(script())
    packages = next((runner_repository / ".venv-runner/lib").glob("python*/site-packages"))
    added = packages / "added-1.0.dist-info"
    added.mkdir()
    (added / "METADATA").write_text("Metadata-Version: 2.1\nName: added\nVersion: 1.0\n")
    (added / "RECORD").write_text("")
    slurm.release()
    record = finished(run)
    shutil.rmtree(added)
    assert record["status"] == "failed" and "start" not in record
    assert "installed packages changed after the launch" in record["log_tail"]


def test_a_launch_inside_a_slurm_job_runs_there(slurm, script, monkeypatch):
    # The shell of an allocation has the job's number, but can be on the login node.
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    assert slurm_jobs.executor("cpu") == "slurm"
    monkeypatch.setenv("SLURMD_NODENAME", "node")
    result = script(detached=False)
    assert result["exit_code"] == 0 and slurm.jobs() == []
    manifest = _read_attempt(Path(result["path"]))["manifest"]
    assert manifest["executor"] == "local"
    # The first published record says where the run is.
    assert manifest["allocation"] == {"job": "1", "host": platform.node()}


@pytest.mark.parametrize("ending", ["abort", "loss"])
def test_a_run_of_an_allocation_is_not_judged_by_another_nodes_processes(
    slurm, tmp_path, runner_repository, monkeypatch, ending
):
    (tmp_path / "job.py").write_text(LOOP)
    allocation = slurm.folder / "1.json"
    allocation.write_text(json.dumps({"number": "1", "name": "session", "state": "RUNNING"}))
    command = subprocess.Popen(
        [
            *("entanglix", "run-script", str(tmp_path / "job.py"), "--system", str(SYSTEM)),
            *("--runs-root", str(tmp_path / "runs")),
        ],
        env=os.environ
        | {"PYTHONPATH": str(runner_repository / "src"), "SLURM_JOB_ID": "1"}
        | {"SLURMD_NODENAME": "node"},
        stdout=subprocess.DEVNULL,
    )
    run = wait_for(lambda: only_run(tmp_path / "runs"), 60)
    wait_for((run / "artifacts/ready").exists, 60)
    group = _load_record(run / "runner/started.toml")["process_group"]
    with monkeypatch.context() as login_node:
        login_node.setattr(os, "killpg", lambda *_: pytest.fail("signalled another node's group"))
        login_node.setattr(slurm_jobs, "REUSE_SECONDS", 0)
        # The shell that asked for the allocation has its number too.
        login_node.setenv("SLURM_JOB_ID", "1")
        login_node.setattr(platform, "node", lambda: "login")
        login_node.setattr(fcntl, "flock", lambda *_: None)
        assert _read_attempt(run)["status"] == "active"
        assert list_runs(tmp_path / "runs")[0]["slurm"]["state"] == "RUNNING"
        with pytest.raises(ValueError, match="Slurm still has"):
            record_reconciliation(run, last_observed_state="too early")
        if ending == "abort":
            abort_run(run)
            assert command.wait(timeout=30) == 130
            assert _read_attempt(run)["status"] == "aborted"
        else:
            command.kill()
            os.kill(group, signal.SIGKILL)
            command.wait()
            allocation.unlink()
            assert _read_attempt(run)["status"] == "interrupted"
            (run / "runner/started.toml").unlink()  # Lost before its job started.
            assert _read_attempt(run)["status"] == "interrupted"
            record_reconciliation(run, last_observed_state="lost")


def linked(study, repository):
    protocol, _, _, runs, path = study
    arguments = {
        "protocol": protocol,
        "runs_root": runs,
        "repository": repository,
        "investigation_id": path.name,
        "base": "seed",
    }
    return submitted(Path(launch_job("simulate", arguments)["path"]))


def test_stopping_an_investigation_ends_queued_and_running_jobs(
    slurm, study, runner_repository, monkeypatch
):
    worker = runner_repository / "src/entanglix/protocols/_plan_job.py"
    worker.write_text(
        f"{worker.read_text()}\n\ndef execute(path):\n    __import__('time').sleep(60)\n"
    )
    running = linked(study, runner_repository)
    wait_for((running / "runner/started.toml").exists)
    slurm.behave("hold")
    queued = linked(study, runner_repository)
    ask = slurm_jobs._slurm

    def after_the_requests(*command, **arguments):
        assert all((run / "runner/abort.toml").exists() for run in (running, queued))
        return ask(*command, **arguments)

    monkeypatch.setattr(slurm_jobs, "_slurm", after_the_requests)
    assert stop_investigation(study[4], "user_cancellation")["cancellation_errors"] == []
    assert {finished(run)["status"] for run in (running, queued)} == {"aborted"}
    assert read_investigation(study[4])["usage"]["committed_job_seconds"] == 0


def test_a_damaged_run_does_not_keep_an_investigation_from_stopping_the_others(
    slurm, study, runner_repository
):
    slurm.behave("hold")
    damaged, queued = (linked(study, runner_repository) for _ in range(2))
    (damaged / "runner").rename(damaged / "lost")
    failures = stop_investigation(study[4], "user_cancellation")["cancellation_errors"]
    assert [failure["run_id"] for failure in failures] == [damaged.name]
    assert finished(queued)["status"] == "aborted"


@pytest.mark.parametrize("reason", ["stop", "deadline"])
def test_a_queued_job_does_not_compute_after_a_stop_or_deadline(
    slurm, study, runner_repository, reason
):
    slurm.behave("hold")
    run = linked(study, runner_repository)
    if reason == "deadline":
        manifest = _load_record(run / "run.toml")
        manifest["investigation_limits"]["deadline"] = datetime.now(UTC) - timedelta(seconds=1)
        publish_toml(run / "run.toml", manifest, replace=True)
    else:
        slurm.behave("silent")
        failures = stop_investigation(study[4], "user_cancellation")["cancellation_errors"]
        assert [failure["run_id"] for failure in failures] == [run.name]
    slurm.release()
    record = finished(run)
    assert record["status"] == "aborted" and "start" not in record
    assert ("deadline has passed" if reason == "deadline" else "stop") in record["log_tail"]


@pytest.fixture
def gpu_control(slurm, control_files, plugin_repository, tmp_path, monkeypatch):
    """Launch a control job for a GPU from a login node without one."""
    protocol, definition = control_files
    definition.update(solver={"backend": "fixture"}, needs={"device": "cuda"})
    definition["pulse"]["T"] = 10.0
    protocol.write_text(tomli_w.dumps(definition))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def launch():
        return control(protocol, runs_root=tmp_path / "runs", repository=plugin_repository)

    with pytest.raises(ValueError, match=r"slurm\.toml needs cuda = \[...\]"):
        launch()
    assert slurm.jobs() == []
    with slurm.settings.open("a") as settings:
        settings.write('cuda = ["--gres=gpu:1"]\n')
    return launch


def test_a_gpu_job_records_its_nodes_gpu_and_a_replay_compares_it(
    slurm, gpu_control, plugin_repository
):
    done = gpu_control()
    record = read_run(Path(done["path"]))
    assert done["exit_code"] == 0, record["log_tail"]
    assert "--gres=gpu:1" in slurm.jobs()[0]["arguments"]
    assert record["manifest"]["environment"]["gpu"]["driver"] == "unobserved"
    assert record["gpu_check"]["device_uuid"] == "GPU-node"
    assert record["gpu_check"]["gpu"]["driver"] == "595.1"
    assert record["start"]["gpu_devices"] == ["GPU-node"]
    assert record["finished"]["usage"]["gpu_seconds"] > 0
    replays = []
    for driver in ("595.1", "600.2"):
        (slurm.folder / "driver").write_text(driver)
        replays.append(rerun(Path(done["path"]), repository=plugin_repository)["replay"])
    assert [replay["environment_matches"] for replay in replays] == [True, False]


@pytest.mark.parametrize("fault", ["no device", "failed check"])
def test_a_failed_gpu_check_ends_the_job_before_it_computes(slurm, gpu_control, fault):
    query = slurm.folder / "bin/nvidia-smi"
    if fault == "no device":
        query.write_text("#!/bin/sh\necho 'driver not loaded' >&2\nexit 9\n")
    else:
        query.write_text("#!/bin/sh\ncase $* in *driver*) exit 9;; esac\necho GPU-node\n")
    done = gpu_control()
    record = read_run(Path(done["path"]))
    assert (done["status"], done["exit_code"]) == ("failed", 64)
    expected = "GPU selection failed" if fault == "no device" else "GPU environment rejected"
    assert expected in record["log_tail"], record["log_tail"]
    assert "gpu_check" not in record
    assert not (Path(done["path"]) / "artifacts/plugin-started").exists()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """An installed version on a login node, whose job environment reports what `report` holds."""
    root = fake_installation(tmp_path / "data/0.1.0")
    python = root / ".venv-runner/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nif [ -f "$0.report" ]; then cat "$0.report" >&2; exit 1; fi\n')
    python.chmod(0o755)
    monkeypatch.setattr(installation, "_sync_runner", lambda *_: None)
    return root


@pytest.mark.parametrize("report", [None, "ValueError: GPU check failed: no library"])
def test_the_gpu_component_is_checked_in_a_slurm_job(slurm, installed, monkeypatch, capsys, report):
    with pytest.raises(ValueError, match="needs NVIDIA driver 580 or newer .none found"):
        installation.add_component("gpu", installed)
    slurm.settings.write_text('cuda = ["--gres=gpu:1", "--time=600"]\n')
    assert "components add gpu" in installation.status(installed)["can_add"]["gpu"]
    if report:
        (installed / ".venv-runner/bin/python.report").write_text(f"Traceback\n{report}\n")
    run = subprocess.run

    def while_checking(command, **options):
        if command[0] == "srun":
            # The component is recorded, and other launches go on, before the queue is over.
            assert installation.components(installed)["components"] == ["base", "gpu"]
            installation.environment_lease(installed).close()
        return run(command, **options)

    monkeypatch.setattr(subprocess, "run", while_checking)
    result = installation.add_component("gpu", installed)
    _print_installation_result("components", "add", result)
    assert f"on a compute node: {'failed' if report else 'passed'}." in capsys.readouterr().out
    [check] = result["gpu_check"]
    assert check == ({"status": "failed", "detail": report} if report else {"status": "passed"})
    [job] = slurm.jobs()
    assert job["name"] == "entanglix-gpu-check"
    assert job["arguments"][:3] == ["--gres=gpu:1", "--time=600", "--time=5"]


def test_the_installation_is_kept_while_slurm_has_a_job(
    slurm, installed, script, tmp_path, monkeypatch
):
    slurm.behave("hold")
    run = submitted(script())
    project = plugin_project(tmp_path / "plugin")
    changes = [
        lambda: installation.add_component("piccolo", installed),
        lambda: installation.add_plugin(project, installed),
        lambda: installation.remove_plugin("my-plugin", installed),
        lambda: installation.remove_version("0.1.0", installed),
    ]
    for change in changes:
        with pytest.raises(ValueError, match=r"Slurm still has 1 Entanglix job\(s\)"):
            change()
    # Without the settings, new jobs run here, but Slurm still has this one.
    settings = slurm.settings.read_text()
    slurm.settings.unlink()
    with pytest.raises(ValueError, match=r"Slurm still has 1 Entanglix job\(s\)"):
        changes[0]()
    # With them, a missing command is no evidence that there are no jobs.
    slurm.settings.write_text(settings)
    with monkeypatch.context() as bare, pytest.raises(FileNotFoundError, match="squeue"):
        bare.setenv("PATH", str(tmp_path))
        changes[0]()
    slurm.behave("silent")
    with pytest.raises(OSError, match="Unable to contact"):
        changes[0]()
    slurm.release()
    assert finished(run)["status"] == "completed"
    wait_for(lambda: not slurm_jobs.jobs())
    assert installation.remove_version("0.1.0", installed, tmp_path)["removed"] == "0.1.0"


@pytest.mark.gpu
def test_a_gpu_simulation_in_slurm_records_its_libraries(slurm, gpu_repository, tmp_path):
    (slurm.folder / "bin/nvidia-smi").unlink()
    slurm.settings.write_text('cuda = ["--gres=gpu:1"]\n')
    path, _ = protocol_files(tmp_path / "files", device="cuda")
    done = simulate(path, runs_root=tmp_path / "runs", repository=gpu_repository)
    record = read_run(Path(done["path"]))
    assert done["exit_code"] == 0, record["log_tail"]
    assert record["result"]["engine"] == "cudensitymat"
    assert "unobserved" not in record["gpu_check"]["gpu"].values()
    assert rerun(Path(done["path"]), repository=gpu_repository)["replay"]["environment_matches"]
