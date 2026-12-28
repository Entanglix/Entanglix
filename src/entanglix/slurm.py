"""Jobs in Slurm: the user's settings, submission, state, and the runner on the compute node."""

import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from entanglix import runner

# squeue lists suspended jobs only when asked.
STATES = "PENDING,CONFIGURING,RUNNING,SUSPENDED,STOPPED,COMPLETING"
# Slurm's messages for a request that it may still have carried out.
UNCLEAR = re.compile(r"timed out|(send|receive|shutdown) failure|Zero Bytes")
REUSE_SECONDS = 30
START_MARGIN_MINUTES = 5
_answer: tuple[float, dict[str, dict]] = (-math.inf, {})


class NoAnswer(OSError):
    """Slurm did not say whether it carried out a request."""


def _settings_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "entanglix/slurm.toml"


def settings() -> dict | None:
    """The user's sbatch options by device, or None where jobs run in this session."""
    path = _settings_path()
    # A launch made on a job's node runs in that job. An allocation's shell can be elsewhere.
    if "SLURMD_NODENAME" in os.environ or not path.exists():
        return None
    return runner._load_record(path)


def executor(device: str) -> str:
    """Where a new run's job goes; refused when Slurm has no options for its device."""
    found = settings()
    if found is None:
        return "local"
    options = found.get(device)
    if not isinstance(options, list) or any(not isinstance(option, str) for option in options):
        raise ValueError(f"{_settings_path()} needs {device} = [...] with this device's options")
    return "slurm"


def elsewhere(run: Path) -> bool:
    """Whether a run's job is another node's, so that this node's locks and processes say nothing."""
    manifest = runner._load_record(run / "run.toml")
    # A launch made inside a Slurm job recorded its node: one job can have several.
    host = manifest.get("allocation", {}).get("host", platform.node())
    return manifest.get("executor") == "slurm" or host != platform.node()


def _slurm(*command: str, **arguments) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60, **arguments)
    except subprocess.TimeoutExpired as exc:
        raise NoAnswer(f"{command[0]} did not answer within 60 seconds") from exc
    if done.returncode:
        message = f"{command[0]}: {done.stderr.strip()}"
        unclear = done.returncode < 0 or UNCLEAR.search(message)  # Killed, or without an answer.
        raise (NoAnswer if unclear else OSError)(message)
    return done.stdout.strip()


def jobs() -> dict[str, dict]:
    """Ask Slurm for the user's jobs, by name and by number."""
    global _answer
    listing = _slurm("squeue", "--me", "-h", f"--states={STATES}", "-o", "%A|%T|%r|%j")
    found = {}
    for line in listing.splitlines():
        number, state, reason, name = line.split("|", 3)
        found[name] = found[number] = {"job": number, "state": state, "reason": reason}
    _answer = time.monotonic(), found
    return found


def find(run: Path, found: dict[str, dict]) -> dict | None:
    """A run's job in Slurm's answer: its own, or the one it was launched in."""
    allocation = runner._load_record(run / "run.toml").get("allocation", {})
    return found.get(f"entanglix-{run.name}") or found.get(allocation.get("job"))


def refuse_queued_jobs() -> None:
    """Refuse a change of the installation while Slurm has jobs, whose locks are not visible here."""
    if not (_settings_path().exists() or shutil.which("squeue")):
        return
    if named := [name for name in jobs() if name.startswith("entanglix-")]:
        raise ValueError(
            f"Slurm still has {len(named)} Entanglix job(s), listed by `squeue --me`; "
            "change the installation after they end"
        )


def status(run: Path, records: dict) -> str:
    """The status of a submitted run without an end; adds Slurm's state to its records."""
    if "reconciliation" in records:
        return "interrupted"
    asked, found = _answer
    try:
        # Only an answer that shows the job is used again: a missing job may be a new one.
        if find(run, found) is None or time.monotonic() - asked > REUSE_SECONDS:
            found = jobs()
    except OSError as exc:
        records["slurm"] = {**records.get("slurm", {}), "error": str(exc)}
        return "unknown"
    if job := find(run, found):
        records["slurm"] = job
        return "active"
    # Without a recorded job number or start, the submission may still be under way.
    known = records.keys() & {"slurm", "start"} or "allocation" in records["manifest"]
    return "interrupted" if known else "unknown"


def _record_job(run: Path, number: str) -> None:
    try:
        runner.publish_toml(run / "runner/slurm.toml", {"job": number})
    except FileExistsError:
        pass  # The launch and the compute node both record it.


def _end_unstarted(owner, reason: str, status: str) -> dict:
    (owner.path / "runner/subsystems.pickle").unlink(missing_ok=True)
    return runner.record_unstarted(owner, f"entanglix: {reason}", status=status)


def submit(
    owner, job, *, timeout_seconds=None, job_input="script.py", gpu=None, validate_result=None
) -> dict:
    """Queue the computation of an admitted run, once; its compute node takes over the record."""
    run = owner.path
    submission = {
        "repository": str(job.repository),
        "module": job.module,
        "job_input": job_input,
        **({"timeout_seconds": timeout_seconds} if timeout_seconds is not None else {}),
    }
    if "ENTANGLIX_SUBSYSTEMS" in job.variables:
        # The launch's temporary folder is not visible on the compute node.
        digest, _, path = job.variables["ENTANGLIX_SUBSYSTEMS"].partition(":")
        shared = shutil.copyfile(path, run / "runner/subsystems.pickle")
        submission["subsystems"] = f"{digest}:{shared}"
    runner.publish_toml(run / "runner/submission.toml", submission)
    device = runner._load_record(run / "run.toml")["device"]
    command = shlex.join([sys.executable, "-m", "entanglix.slurm", str(run)])
    try:
        number = _slurm(
            "sbatch",
            "--parsable",
            *settings()[device],
            *(
                [f"--time={math.ceil(timeout_seconds / 60) + START_MARGIN_MINUTES}"]
                if timeout_seconds is not None
                else []
            ),
            f"--job-name=entanglix-{run.name}",
            f"--output={run}/runner/slurm.log",
            "--no-requeue",
            input=f"#!/bin/sh\nexec {command}\n",
        ).partition(";")[0]
    except NoAnswer as exc:
        try:
            number = (find(run, jobs()) or {}).get("job")
        except OSError:
            number = None
        if number is None and not (run / "runner/slurm.toml").exists():
            reason = f"Slurm may have accepted the job: {exc}"
            return {"path": str(run), "exit_code": 64, "status": "unknown", "reason": reason}
    except OSError as exc:
        return _end_unstarted(owner, f"not submitted: {exc}", "failed")
    if number is not None:
        _record_job(run, number)
    return {"path": str(run), "exit_code": 0, "status": "active"}


def wait(result: dict) -> dict:
    """Wait for a submitted run, unless its launch is detached; Ctrl-C aborts the run."""
    from entanglix.launches import current_launch

    run = Path(result["path"])
    if result["status"] not in {"active", "unknown"}:
        return result
    if (run / "runner/abort.toml").exists():
        cancel(run)  # Requested before the submission was over.
    elif result["status"] == "unknown" or current_launch.get() is not None:
        return result
    while True:
        try:
            record = runner._read_attempt(run)
            if record["status"] not in {"active", "unknown"}:
                code = record["finished"]["exit_code"] if "finished" in record else 64
                return {"path": str(run), "exit_code": code, "status": record["status"]}
            # A Slurm that does not answer is asked less often.
            time.sleep(0.25 if record["status"] == "active" else 5)
        except KeyboardInterrupt:
            if not (run / "FINISHED").exists():
                runner.abort_run(run)


def cancel(run: Path) -> None:
    """Take a run's job out of Slurm unless its runner can end it, and record a queued one's end."""
    for state in ("PENDING", "SUSPENDED"):
        # The controller applies the filter, so a job that starts meanwhile is left to its runner.
        _slurm("scancel", "--ctld", "--me", f"--state={state}", f"--name=entanglix-{run.name}")
    if find(run, jobs()):
        return
    with runner.own(run) as owner:
        if not ((run / "runner/started.toml").exists() or runner.settled(run)):
            _end_unstarted(owner, "aborted while queued", "aborted")


def check_gpu(python: Path, options: list[str], environment: dict[str, str]) -> dict:
    """Run the GPU check in a short job and wait for it."""
    check = subprocess.run(
        [
            *("srun", *options, "--time=5", "--job-name=entanglix-gpu-check"),
            *(str(python), "-c"),
            "from entanglix.runner import check_gpu_environment, select_gpu; "
            "check_gpu_environment(select_gpu(), engine='cudensitymat')",
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        return {"status": "passed"}
    lines = check.stderr.strip().splitlines() or [""]
    # srun reports the exit code after the check's own message.
    own = [line for line in lines if not line.startswith("srun:")]
    return {"status": "failed", "detail": (own or lines)[-1]}


def main() -> int:
    """Run a submitted job on its compute node, as its launch recorded it."""
    from entanglix.installation import hold_use_lock
    from entanglix.protocols.simulate import device_lease

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run = Path(sys.argv[1])
    _record_job(run, os.environ["SLURM_JOB_ID"])
    submission = runner._load_record(run / "runner/submission.toml")
    manifest = runner._load_record(run / "run.toml")
    validate_result = None
    if manifest["protocol"] == "verification":
        from entanglix.corrector.verification import verification_result as validate_result
    with runner.own(run) as owner:
        if runner.settled(run):
            print("entanglix: the run was settled before its job started", file=sys.stderr)
            return 64
        try:
            hold_use_lock()
            repository = Path(submission["repository"])
            with (
                runner.job_environment(repository, submission["module"]) as job,
                tempfile.TemporaryDirectory(prefix="entanglix-") as state,
            ):
                installed = runner.installed_distributions(runner.runner_packages(repository))
                if installed != manifest["environment"]["distributions"]:
                    raise ValueError("installed packages changed after the launch")
                job.variables.update(
                    ENTANGLIX_RUN_DIR=str(run), ENTANGLIX_SYSTEM_SPEC=str(run / "spec/system.toml")
                )
                if "subsystems" in submission:
                    job.variables["ENTANGLIX_SUBSYSTEMS"] = submission["subsystems"]
                # Slurm gives the GPU to this job alone; earlier jobs' records do not concern it.
                os.environ["XDG_STATE_HOME"] = state
                with device_lease(manifest["device"], job) as gpu:
                    if gpu is not None:
                        gpu.bind_run(owner)
                    result = job.execute(
                        owner,
                        timeout_seconds=submission.get("timeout_seconds"),
                        job_input=submission["job_input"],
                        gpu=gpu,
                        validate_result=validate_result,
                    )
        except (Exception, KeyboardInterrupt) as exc:
            status = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
            result = _end_unstarted(owner, runner.failure_message(exc), status)
        finally:
            (run / "runner/subsystems.pickle").unlink(missing_ok=True)
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
