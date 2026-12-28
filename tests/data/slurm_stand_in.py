"""Stand-ins for Slurm's commands: a job is a record in a folder and a local process.

Installed under each command's name. The file `mode` in the folder chooses how Slurm behaves:
`hold` queues jobs until `release`, `refuse` rejects them, `accept-unclear` and `lose-unclear`
time out with and without having accepted the job, `accept-killed` dies after accepting it, and
`silent` answers nothing.

`nvidia-smi` finds a GPU only inside a job, with the driver version of the file `driver`.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["SLURM_STAND_IN"])


def mode():
    path = ROOT / "mode"
    return path.read_text() if path.exists() else ""


def fail(message):
    print(message, file=sys.stderr)
    raise SystemExit(1)


def records():
    return [(path, json.loads(path.read_text())) for path in sorted(ROOT.glob("*.json"))]


def save(path, record):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


def options(arguments):
    return dict(item[2:].partition("=")[::2] for item in arguments if item.startswith("--"))


def node(record):
    job = {"SLURM_JOB_ID": record["number"], "SLURMD_NODENAME": "node"}
    return {**os.environ, **job, "CUDA_VISIBLE_DEVICES": "0"}


def start(path, record):
    with open(record["output"], "ab") as log:
        process = subprocess.Popen(
            ["/bin/sh", str(path.with_suffix(".sh"))],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=node(record),
            start_new_session=True,
        )
    save(path, {**record, "state": "RUNNING", "group": process.pid})


def sbatch(arguments):
    if mode() == "refuse":
        fail("sbatch: error: Batch job submission failed: Invalid account specified")
    given = options(arguments)
    if mode() != "lose-unclear":
        number = str(time.time_ns())
        path = ROOT / f"{number}.json"
        path.with_suffix(".sh").write_text(sys.stdin.read())
        record = {
            "number": number,
            "name": given["job-name"],
            "state": "PENDING",
            "output": given["output"],
            "arguments": arguments,
        }
        save(path, record)
        if not mode():
            start(path, record)
        if mode() == "accept-killed":
            os.kill(os.getpid(), signal.SIGKILL)
        if mode() != "accept-unclear":
            print(number)
            return
    fail("sbatch: error: Batch job submission failed: Socket timed out on send/recv operation")


def srun(arguments):
    count = next(i for i, item in enumerate(arguments) if not item.startswith("--"))
    number = str(time.time_ns())
    path = ROOT / f"{number}.json"
    name = options(arguments)["job-name"]
    record = {"number": number, "name": name, "state": "RUNNING", "arguments": arguments[:count]}
    save(path, record)
    code = subprocess.run(arguments[count:], env=node(record)).returncode
    save(path, {**record, "state": "COMPLETED"})
    if code:
        fail(f"srun: error: node: task 0: Exited with exit code {code}")


def nvidia_smi(arguments):
    if "SLURM_JOB_ID" not in os.environ:
        fail("No devices were found")
    driver = ROOT / "driver"
    version = driver.read_text() if driver.exists() else "595.1"
    print("GPU-node" + (f", {version}" if "driver_version" in str(arguments) else ""))


def alive(group):
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def squeue(arguments):
    states = options(arguments).get("states", "PENDING,RUNNING,COMPLETING").split(",")
    for _, record in records():
        if record["state"] in states and ("group" not in record or alive(record["group"])):
            print(f"{record['number']}|{record['state']}|None|{record['name']}")


def scancel(arguments):
    given = options(arguments)
    if "ctld" not in given:
        fail("scancel: error: the state filter needs --ctld")
    for path, record in records():
        if (record["name"], record["state"]) != (given["name"], given["state"]):
            continue
        save(path, {**record, "state": "CANCELLED"})
        if "group" in record:
            save(path, {**record, "state": "COMPLETING"})
            os.killpg(record["group"], signal.SIGCONT)
            os.killpg(record["group"], signal.SIGTERM)


def release(_):
    for path, record in records():
        if record["state"] == "PENDING":
            start(path, record)


if __name__ == "__main__":
    command = Path(sys.argv[0]).name
    with (ROOT / "calls").open("a") as calls:
        calls.write(f"{command}\n")
    if mode() == "silent" and command not in {"release", "nvidia-smi"}:
        fail(f"{command}: error: Unable to contact slurm controller (connect failure)")
    globals()[command.replace("-", "_")](sys.argv[1:])
