"""Stand-ins for sbatch, squeue and scancel: a job is a record in a folder and a local process.

Installed under each command's name. The file `mode` in the folder chooses how Slurm behaves:
`hold` queues jobs until `release`, `refuse` rejects them, `accept-unclear` and `lose-unclear`
time out with and without having accepted the job, and `silent` answers nothing.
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


def start(path, record):
    environment = {**os.environ, "SLURM_JOB_ID": record["number"]}
    with open(record["output"], "ab") as log:
        process = subprocess.Popen(
            ["/bin/sh", str(path.with_suffix(".sh"))],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            env=environment,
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
        if mode() != "accept-unclear":
            print(number)
            return
    fail("sbatch: error: Batch job submission failed: Socket timed out on send/recv operation")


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
    if mode() == "silent" and command != "release":
        fail(f"{command}: error: Unable to contact slurm controller (connect failure)")
    globals()[command](sys.argv[1:])
