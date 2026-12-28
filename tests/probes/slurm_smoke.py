"""Smoke run of an installation on a real Slurm cluster, from a login node.

It needs the `cpu` and `cuda` lines of slurm.toml and, for a complete run, an installation
without the GPU component. The steps run side by side, because each waits in the queue.
Results name no site, account, node or path.
Run: python tests/probes/slurm_smoke.py --work NEW_DIR --output FILE.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIMULATION = """format_version = "0.2.0"
system = "system.toml"
kind = "lindblad"
{engine}parameters = {{ EJ = 15.0 }}
needs = {{ device = "{device}" }}

[evolution]
initial_state = [1, 0]
times_ns = {{ start = 0.0, stop = 200.0, count = 201 }}
rtol = 1e-8
atol = 1e-10
max_steps = 100000

[evolution.observables]
photons = "r.number"
excited = {{ kind = "population", subsystem = "q", level = 1 }}

[evolution.frame]
rwa = true
frequencies_ghz = {{ q = 7.002760675881172, r = 7.002760675881172 }}
"""
SWEEP = """format_version = "0.2.0"
base = "{base}"
{batch}
[[axes]]
id = "EJ"
target = "parameters.EJ"
values = [14.80, 14.82, 14.84, 14.86, 14.88, 14.90, 14.92, 14.94, 14.96, 14.98, 15.00, 15.02]
"""
SLEEP = "import time\nprint('started', flush=True)\ntime.sleep(600)\n"
COMPARE = """import json, sys
import numpy as np
first, second = (np.load(path) for path in sys.argv[1:])
assert first.files == second.files
print(json.dumps(max(float(np.abs(first[n] - second[n]).max()) for n in first.files)))
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    work = options.work.resolve()
    work.mkdir()
    settings = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    lines = tomllib.loads((settings / "entanglix/slurm.toml").read_text())
    # Without settings a job runs here; held jobs wait an hour, so they can be aborted in the queue.
    (work / "local").mkdir()
    (work / "held/entanglix").mkdir(parents=True)
    held = json.dumps([*lines["cpu"], "--begin=now+3600"])
    (work / "held/entanglix/slurm.toml").write_text(f"cpu = {held}\n")
    steps = {}

    def entanglix(*arguments, configuration=settings):
        done = subprocess.run(
            ["entanglix", *map(str, arguments)],
            cwd=work,
            env=os.environ | {"XDG_CONFIG_HOME": str(configuration)},
            capture_output=True,
            text=True,
        )
        return done.returncode, json.loads(done.stdout) if done.stdout else done.stderr

    def launch(name, *arguments, configuration=settings):
        begun = time.monotonic()
        # A check belongs to its source's runs root.
        root = [] if arguments[0] == "check" else ["--runs-root", work / "runs" / name]
        code, result = entanglix(*arguments, *root, configuration=configuration)
        run = Path(result["path"])
        _, record = entanglix("read-run", run)
        steps[name] = {
            "passed": code == 0,
            "status": result["status"],
            "executor": record["manifest"]["executor"],
            "engine": record["manifest"]["engine"],
            "seconds_with_queue": round(time.monotonic() - begun),
            **{key: result[key] for key in ("failed_count", "replay") if key in result},
            **({"gpu": record["gpu_check"]["gpu"]} if "gpu_check" in record else {}),
        }
        return run

    def abort(name, state, configuration):
        _, launched = entanglix(
            *("run-script", "sleep.py", "--system", "system.toml", "--detach"),
            *("--runs-root", work / "runs" / name),
            configuration=configuration,
        )
        run = Path(launched["path"])
        # A detached launch returns before its job is submitted.
        while (record := entanglix("read-run", run)[1]).get("slurm", {}).get("state") != state or (
            state == "RUNNING" and "started" not in record["log_tail"]
        ):
            time.sleep(2)
        entanglix("abort-run", run)
        _, record = entanglix("read-run", run, "--wait", 60)
        steps[name] = {
            "passed": record["status"] == "aborted",
            "status": record["status"],
            "computed": "start" in record,
        }

    code, component = entanglix("components", "add", "gpu")
    steps["GPU component"] = {"passed": code == 0, **component}
    root = Path(entanglix("components")[1]["path"])
    shutil.copy(root / "examples/readout/system.toml", work)
    for name, text in {
        "cpu.toml": SIMULATION.format(engine="", device="cpu"),
        "cpu-sweep.toml": SWEEP.format(base="cpu.toml", batch=""),
        "gpu.toml": SIMULATION.format(engine="", device="cuda"),
        "jax.toml": SIMULATION.format(engine='engine = "dynamiqs"\n', device="cuda"),
        "gpu-sweep.toml": SWEEP.format(base="jax.toml", batch='batch = "auto"\n'),
        "sleep.py": SLEEP,
    }.items():
        (work / name).write_text(text)

    def gpu_steps():
        run = launch("GPU simulation", "simulate", "gpu.toml")
        launch("check", "check", run, "integrity", "segments")
        launch("GPU replay", "rerun", run)

    with ThreadPoolExecutor() as pool:
        sweeps = [
            pool.submit(launch, "CPU sweep", "sweep", "cpu-sweep.toml"),
            pool.submit(launch, "GPU sweep in batches", "sweep", "gpu-sweep.toml"),
            pool.submit(
                *(launch, "local CPU sweep", "sweep", "cpu-sweep.toml"),
                configuration=work / "local",
            ),
        ]
        others = [
            pool.submit(gpu_steps),
            pool.submit(abort, "abort a queued job", "PENDING", work / "held"),
            pool.submit(abort, "abort a running job", "RUNNING", settings),
        ]
        cpu, gpu, local = (sweep.result() / "artifacts/output.npz" for sweep in sweeps)
        for other in others:
            other.result()
    for name, archive, bound in (("CPU", cpu, 1e-10), ("GPU", gpu, 1e-6)):
        python = root / ".venv/bin/python"
        difference = float(subprocess.check_output([python, "-c", COMPARE, archive, local]))
        steps[f"{name} sweep against the local one"] = {
            "passed": difference < bound,
            "largest_difference": difference,
        }
    for name, step in steps.items():
        print("passed" if step["passed"] else "FAILED", name)
    options.output.write_text(json.dumps(steps, indent=2) + "\n")
    return 0 if all(step["passed"] for step in steps.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
