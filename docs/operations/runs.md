# Runs

Every simulation, sweep, control solve, calibration, check and authored script is a job with a folder of its own. The folder keeps the exact inputs, the results and how the job ended. None of these is rewritten later.

## From a request to a result

```text
write the input files
        ↓
validate_system
        ↓
simulate · sweep · control · calibrate        returns a path as soon as the job is admitted
        ↓
read_run with that path                       repeat until the job has ended
        ↓
read the results and the list of checks
        ↓
check, if the user asks for it                a job of its own, with its own path
        ↓
read_run with the check's path
```

The tools have the same names as the terminal commands, with underscores: `read_run` is `entanglix read-run`. In a terminal, run the commands from the project folder. They wait for the job unless you add `--detach`.

**Three names to keep apart:**

| Name | Example | Use |
|---|---|---|
| Run path | `transmon/r20260930T153012123456Z-1a2b3c4d` | What tools return and `read_run` takes. In a terminal, add the runs folder: `research_runs/transmon/r2026…` |
| Run ID | `r20260930T153012123456Z-1a2b3c4d` | The last part of the path. Names a run in findings and as a parent |
| Launch path | `_launches/l20260930T153010…` | A request that may not have become a run yet |

## States

| `read_run` shows | Meaning | What to do |
|---|---|---|
| `active` | Running, or waiting in Slurm's queue | Wait, or end your turn with the path. `abort_run` stops it |
| `completed` | The job finished. Its results are not yet checked | Read the results. For a sweep, read `failed_count` too |
| `failed` | The job ended with an error | Read the end of the log, which `read_run` shows. Correct the cause before launching again |
| `aborted` | Stopped by a request, a time limit or a deadline | Read the reason in the log |
| `interrupted` | The job is gone without a recorded end | [Recover it](#recover-an-interrupted-run), unless it has a `reconciliation` record already |
| `unknown` | It cannot be told whether the job still exists | Read it again later. Do not launch it again. If it stays `unknown` although Slurm answers, [recover it](#recover-an-interrupted-run) |

A launch path shows `pending`, `admitted` with the run's path, or `refused` with the reason. A refused launch leaves no run and uses no allowance.

## Waiting and lost replies

`read_run` can wait for a job to end, up to the limit in the tool's description. In a terminal, `entanglix read-run PATH --wait 60` waits for up to 60 seconds. Ending the wait does not stop the job.

What happens to the job when its terminal or session closes depends on how it was launched:

| Launched | When the terminal or session closes |
|---|---|
| In a terminal, on this computer | The job stops, as with Ctrl-C |
| In a terminal with `--detach` | The job continues |
| By an agent's tools | The job continues |
| To Slurm, in any way | The job continues |

Use `--detach` for a long computation in a terminal.

If a launch gave no reply, **do not launch again**. Look in `list_runs`: it shows admitted runs and launches that are still open. Read an open launch by its path. It becomes a run, or it is refused.

## Stop a run

`abort_run` asks the job to stop. The job gets two seconds to end by itself. Read the run again to confirm that it has ended.

`timeout_seconds` in an input file limits the running time, not the preparation before it. Without one there is no limit. In a terminal, Ctrl-C stops the job too, unless it was launched with `--detach`.

An agent runtime may run commands in a sandbox that cannot stop jobs. If `abort-run` is not permitted to stop the job, run it outside the sandbox.

## Recover an interrupted run

1. Read the run. The log shows how far it came.
2. If the state is `active` again, a part of the job is still running. Wait, or stop it with `abort_run`.
3. If it is `interrupted`, call `reconcile_run` and say what you saw last. This records that the usage is uncertain. It is refused while any part of the job may be alive. In a terminal: `entanglix reconcile-run PATH --state "what you saw last"`.
4. Compute it again. For a simulation, sweep, control solve, calibration or script, call `rerun`: it takes the same inputs, as a new run linked to this one. A check cannot be rerun. Request it again with `check` on the original run.

**After step 3 the run still reads `interrupted`.** Its `reconciliation` record shows that it is settled. Do not reconcile it again.

**An unclear Slurm submission.** If the reply to a submission was lost, the run can stay `unknown`, also when Slurm answers again. If Slurm then has no such job, `reconcile_run` accepts it, and refuses otherwise. If the job appears later after all, it does not compute.

Unfinished results are kept for reading, but a rerun starts from the beginning. A GPU whose run was interrupted stays reserved until step 3.

## Your own script

A Python script can run as a job, on CPU:

```sh
entanglix run-script fit.py --system transmon.toml --input data=measured.csv --timeout 600
```

It needs a system file, which is validated and kept with the run. Files given with `--input` are kept under `spec/`, by the names you choose. The script file is kept alone: it can import installed packages, but no files beside it.

```python
# fit.py
import os
from pathlib import Path

from entanglix.models import load_system
from entanglix.runner import publish_toml

run = Path(os.environ["ENTANGLIX_RUN_DIR"])
system = load_system(os.environ["ENTANGLIX_SYSTEM_SPEC"])
energies = system.hamiltonian_ghz.eigenenergies()
result = {"engine": "qutip", "metrics": {"f01_ghz": float(energies[1] - energies[0])}}
publish_toml(run / "result.toml", result, replace=True)
```

- The script starts in the run's `artifacts/` folder, so files it writes with a plain name are kept.
- `result.toml` must name the `engine` and have a `metrics` table. Without it, the run fails.
- To protect a file against later changes, list it as `[artifacts.<name>]` with its `path` and `sha256`.
- No built-in check applies to a script. Whatever it calls a check in its result is data.

## Jobs on a Slurm cluster

Work in a session on a login node. One file sends your jobs to Slurm, `~/.config/entanglix/slurm.toml`, with your `sbatch` options for each device:

```toml
cpu = ["--account=ACCOUNT", "--partition=PARTITION", "--time=04:00:00", "--cpus-per-task=8", "--mem=16G"]
cuda = ["--account=ACCOUNT", "--partition=PARTITION", "--time=04:00:00", "--gres=gpu:1", "--mem=32G"]
```

Launches and checks then use Slurm, with the same tools and files. Without this file, and inside a Slurm job, jobs run where you launch them.

**What you need**
- The installation, the project and your settings are on storage that all nodes share, and the login and compute nodes have the same type of processor.
- The options only choose resources, with one GPU. Options that change how `sbatch` submits, such as `--array` or `--wait`, are not supported.

**Launching.** Inputs are checked on the login node, so a mistake is refused at once. If a model is too large for that, launch from inside a Slurm job; after `salloc`, start the launch with `srun`.

**Waiting.** `read_run` shows the job number, state and reason under `slurm`. A declared timeout also sets Slurm's time limit.

**Ending.** `abort_run` also ends a queued job. If Slurm's own time limit ends it, the run is `aborted`. A queued job that you cancel with `scancel` becomes `interrupted`; reconcile it as above.

**GPU.** The login node needs none. With a `cuda` line in the file, `entanglix components add gpu` tests the GPU packages in a short job, which can wait in the queue.

**Changing the installation.** Components, plugins and versions cannot change while Slurm has one of your Entanglix jobs. Jobs launched inside another Slurm job are not noticed, so make sure that none is running.

**Several login nodes.** Launch, reconcile and change the installation from one node at a time, because a lock may not be visible on another. You can read and abort from any node, but never abort and reconcile the same run at once.

## Local GPU ownership

One job uses a GPU at a time. While a run holds it, another CUDA launch is refused before a run exists. There is no queue: wait for the run, or stop it. A dry run needs the GPU too, for as long as it takes.

A run keeps its GPU until its last process has ended. After an interruption, reconcile the run to free the GPU. Do not delete the lock files under `~/.local/state/entanglix/gpu/`: they are how Entanglix knows that the GPU is in use. Programs outside Entanglix do not follow this rule.

## What a run folder holds

```text
research_runs/<system_id>/<run_id>/
  run.toml          what was asked: protocol, engine, device, parents, digests, code, environment
  spec/             the frozen inputs
  result.toml       the results and where the arrays are
  artifacts/        arrays, plots and other files
  run.log           output and errors
  FINISHED          how the job ended, with its times
  runner/           start, stop and reconciliation records, and Slurm's
  proposals/        device updates proposed from a calibration
```

A sweep has one folder for each point under `artifacts/points/`, readable while it runs.

Records are written once and completely, and inputs are read-only. If a frozen input changes, the job refuses to compute. `result.toml` and `artifacts/` belong to the job. Without `FINISHED`, do not use the results as a finished computation.

**Usage** is in `FINISHED`: `wall_seconds` for the running time, and `gpu_seconds` for the time that a GPU was reserved.

**Exit codes**

| Code | Meaning |
|---|---|
| `0` | Completed. For a check run, also when a check did not pass |
| `64` | Invalid input or a refused launch. No run exists, unless the message names one |
| `130` | Stopped |
| `137` and other codes above 128 | Ended by a signal. `137` can mean that memory ran out |
| Others | The script's own code |

## Versions and compatibility

- **Input files** carry `format_version = "0.2.0"`, and only this format is accepted. There is no converter: you or your agent can change an older file with the [table below](#converting-files-from-010).
- **Earlier runs** stay readable, and their pulses can start a new solve. Checking or repeating one, or promoting its device, needs its inputs in the current format. To confirm an earlier study, run it again and compare.
- **An active investigation** continues with converted files after you approve a revision, because their digests are new.

### Converting files from 0.1.0

| In 0.1.0 | In 0.2.0 |
|---|---|
| `format_version = 1` | `format_version = "0.2.0"` in every input file |
| `retained_levels` in a circuit with several coordinates | `hierarchy` and `hierarchy_levels`: groups of coordinates that are solved first, with the levels kept in each. A file without them is refused with a proposal |
| `retained_levels_step` for such a circuit | `hierarchy_levels_steps`, with one step for each group |
| `[metrics.<name>]` with `kind = "dispersive_shift"` | `[quantities.<name>]` |
| `[metrics.<name>]` with `kind = "endpoint_real"` | Leave it out. The final value of every observable is reported |
| `[metrics.<name>]` with `kind = "endpoint_coherence"` | A quantity in Python that computes 2\|ρ₀₁\|, as in the readout example's [quantities.py](../../examples/readout/quantities.py) |
| `engine = "qutip-cpu"` for a spectrum | Leave it out, or use `"scipy"` |
| `segment_tolerances`, and `segment_tolerance` in a metric | One `segment_tolerance` for the simulation. It limits the distance between states, so the old values do not carry over |
| `evidence_metric` and `[expectation]` in a sweep | Removed |
| The check `declared_expectation`, also in an investigation's terms | Removed |
| A sweep keeps every state | It keeps the final state or the energies. `store = "all"` keeps every state, which the `segments` check needs |

Some results and interfaces changed too:

- **Dispersive shifts** need care when you compare old and new results. The check `spectral_refinement` now compares only the excitation energies. In 0.1.0 it also compared the shift, so a pass no longer says that the shift has converged. And 0.1.0 refused a shift if a state's squared overlap was below 0.9. Now, by default, any above 0.5 is accepted, and the smallest is stored beside the value.
- **Operators** changed at rounding level, so a new check of an old pulse can report that its problem differs. Check it with 0.1.0.
- **Python:** `load_system` gives QuTiP operators instead of NumPy arrays. Call `.full()` for an array.
- **Engine plugins** get operators and observables as [sums of tensor terms](python.md). `select_engine` no longer takes the evolution request.

## Environment and code

Each run records what computed it: the installed packages with their versions and digests, Python, the operating system, and for CUDA the driver and library versions. `env_hash` identifies all of it. A Slurm job sees its GPU only when it starts, so the versions there are under `[gpu]` in `runner/gpu.toml` instead: two such runs used the same environment if `env_hash` and that table agree.

It also records the code: the Git revision, and any changes that were not committed, as a patch and copies of new files. `rerun` reports whether code and environment still match. To rebuild an earlier state, check out the revision elsewhere, apply `spec/code/changes.patch` with `git apply`, and copy the new files back.

**Job environment.** Jobs run in an environment of their own, `.venv-runner`, with the pinned packages of the installed components. In a source checkout, `ENTANGLIX_RUNNER_EXTRAS` or `[tool.entanglix.runner]` in `pyproject.toml` chooses its extras, for example `cuquantum,differentiable-cuda`. The first launch fixes the choice. To change it, stop all jobs and delete `.venv-runner` and `.venv-runner-extras.toml`.

**Compiled code.** JAX keeps compiled code in `~/.cache/entanglix/jax`, or the folder named in `JAX_COMPILATION_CACHE_DIR`, so that a similar job starts faster. You can delete it at any time.

**In a source checkout,** start each command with `uv run --locked --exact`.
