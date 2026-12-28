"""Simulation gate and plan worker using the runner's inherited start barrier."""

import json
import os
import sys
from importlib import import_module
from pathlib import Path

CHECKS = {
    "simulate": "simulate.compile_simulation",
    "sweep": "sweep.compile_sweep",
    "control": "control.compile_control",
    "calibrate": "calibrate.compile_calibration",
}
JOBS = {
    "simulate": "_plan_job.execute",
    "sweep": "_sweep_job.execute",
    "control": "_control_job.execute",
    "calibrate": "_calibrate_job.execute",
}


def _function(name):
    module, function = name.split(".")
    return getattr(import_module(f"entanglix.protocols.{module}"), function)


def main(operation="simulate"):
    try:
        if sys.argv[1] == "check":
            compile_protocol = _function(CHECKS[operation])
            request = json.load(sys.stdin)
            for name in ("protocol", "directory", "repository", "runs_root", "replay_source"):
                if request.get(name) is not None:
                    request[name] = Path(request[name])
            print(json.dumps(compile_protocol(**request)))
        else:
            execute = _function(JOBS[operation])
            os.fstat(int(sys.argv[3]))
            if sys.stdin.buffer.read(1) != b"1":
                return 64
            from entanglix.runner import (
                _load_record,
                check_frozen,
                check_gpu_environment,
                publish_toml,
            )

            run = Path(os.environ["ENTANGLIX_RUN_DIR"])
            record = _load_record(run / "run.toml")
            check_frozen(run, record["spec_sha256"])
            if "ENTANGLIX_GPU_LOCK_FD" in os.environ:
                os.fstat(int(os.environ["ENTANGLIX_GPU_LOCK_FD"]))
                observed = check_gpu_environment(
                    os.environ["CUDA_VISIBLE_DEVICES"],
                    engine=record["engine"] if operation in {"simulate", "sweep"} else None,
                )
                if record["executor"] == "slurm":
                    publish_toml(run / "runner/gpu.toml", observed)
                elif observed["gpu"] != record["environment"]["gpu"]:
                    raise ValueError("GPU runtime changed after launch validation")
            execute(Path(sys.argv[2]))
    except Exception as exc:
        from entanglix.runner import failure_message

        print(f"{operation} rejected: {failure_message(exc)}", file=sys.stderr)
        return 64
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
