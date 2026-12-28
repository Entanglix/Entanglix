# S1 Guide — Cluster Execution

**Status:** Completed implementation guide. The decisions are recorded in [ADR-0003 §2.7](adr/0003-runs-verification-and-dispatch.md#27-jobs-in-slurm); completion and acceptance evidence belong to the checklist.
**Scope:** S1, Block 9 (cluster executor), as part of 0.2.0.
**Authority:** [roadmap](roadmap.md#block-9--cluster-executor), [ADR-0003](adr/0003-runs-verification-and-dispatch.md), and [harness contract](../HARNESS_CONTRACT.md#7-execution-environments-and-trust-boundaries). [The checklist](checklist.md#s1--cluster-execution-block-9) owns completion status and acceptance evidence.
**Audience:** the owner and implementation agents. This is a planning document; operational docs and production agents must work without it.

## 1. Outcome and boundary

S1 runs Entanglix jobs through Slurm. The agent, the project and the installation are on the cluster. The agent works on a login node, and every job runs on a compute node. At completion, a user can:

1. Send simulations, sweeps, control solves, calibrations, scripts and checks to Slurm, with the same commands, MCP tools and input files as on a workstation.
2. Learn about a wrong input before the job waits in the queue.
3. Edit the input files while a job is queued, without changing that job.
4. Read, wait for and abort a queued or running job from any login node.
5. Add the GPU component from a login node that has no GPU, and see the GPU check's result.

Without Slurm settings, nothing changes.

**Clusters covered.** The design uses Slurm's own commands and names no site. It assumes that:
- login and compute nodes share the folders of the project, the installation and the user's settings;
- login and compute nodes have the same processor type, because they share one job environment;
- a job can run without a container;
- one coordinating agent launches the jobs, as the contract already states. Launches, investigation decisions and installation changes come from one login node at a time (§2.3).

**Not included:** other schedulers, containers, jobs on several GPUs or nodes, copying results between machines, and choosing a sweep's `workers` automatically.

## 2. Design

### 2.1 What runs where

| Step | Where | What happens |
|---|---|---|
| Check, freeze, admit | Login node | The launch check, the frozen inputs, the investigation's admission and `run.toml`, as today. `executor` is `"slurm"` |
| Submit | Login node | `sbatch` queues one job for the run and returns. Slurm's job number is recorded at once |
| Compute | Compute node | The existing runner takes over the run, starts the job, watches it and records its end |

Only the computation moves, so a queued job depends neither on the authored files nor on the agent's session. The subsystems that the launch check solved go to the job through the run directory, and are deleted when the job ends, so nothing is solved twice.

Commands keep their behavior. An ordinary command waits for the job and returns its exit code. It lets go of the run once the submission is settled, so its own lock cannot make a lost job look active. Ctrl-C aborts the run, also while it is queued. `--detach` and MCP launches return at admission, and their supervisor ends after the submission. Losing the connection does not end a job.

A launch made inside a Slurm job runs in that job, as it does today.

`JobEnvironment.run` is the one place that either starts a job or submits it. Scripts, protocols and checks already share it.

### 2.2 Settings

One user file, `~/.config/entanglix/slurm.toml`, holds the options that `sbatch` receives. Its presence turns Slurm on.

```toml
cpu = ["--account=ACCOUNT", "--partition=PARTITION", "--time=04:00:00", "--cpus-per-task=8", "--mem=16G"]
cuda = ["--account=ACCOUNT", "--partition=PARTITION", "--time=04:00:00", "--gres=gpu:1", "--mem=32G"]
```

- Every launch goes to Slurm, however short. One rule keeps heavy work off the login node.
- A job uses the line of its declared device. Requested checks run on CPU, also for a GPU run, so they use the `cpu` line. A device without a line is refused at launch, and the message names the file.
- The options choose resources. Entanglix does not interpret them, and Slurm reports a wrong one in its own words. Options that change how `sbatch` submits, such as `--array`, `--test-only` and `--wait`, are not supported.
- A run that declares `timeout_seconds` also gets a Slurm time limit from it, with a margin for the start. Slurm can then refuse a limit that the partition does not allow, and may start a short job sooner. The runner's timer still ends the run. Without a declared timeout, the settings' limit applies, and the runner enforces an investigation's remaining `job_seconds` as today.
- Entanglix adds the job's name, its log file and `--no-requeue`. A requeued job would start a second time for the same run.

### 2.3 State of a run

The Slurm job is named after the run, `entanglix-<run ID>`, and its number is recorded right after the submission, and again by the compute node when the launch could not. The name finds the job when the launch was lost before it could record the number.

| What is found | Status |
|---|---|
| `FINISHED` exists | Its recorded status, without asking Slurm |
| This node's launch is still submitting the run | `active` |
| The job is queued, running or suspended | `active`, with Slurm's state beside it |
| A job number is recorded, and Slurm has no such job | `interrupted`, after `FINISHED` is looked for once more |
| No job number is recorded, and Slurm has no such job | `unknown`, until `reconcile-run` settles it |
| Slurm does not answer | `unknown` |

- No new status is added, so everything that handles `active` handles a queued run.
- **A submission that fails:** a clear refusal by Slurm is recorded as failed, with Slurm's message. After a timeout or a lost contact, Slurm may still have accepted the job, so the launch looks for it by name. A job that is found counts as submitted. Otherwise nothing is recorded, and the run reads as unknown until `reconcile-run` settles it. A run is never submitted twice. A finished or reconciled run cannot start, so a job that appears late ends without computing.
- **Asking Slurm:** one query covers all runs of the user. For showing a run's state, an answer that contains its job is used for up to 30 seconds, also by MCP waits. Slurm is asked again before a job counts as missing, and before a run is reconciled or aborted or the installation changes. `FINISHED` is looked for as often as today.
- **Locks:** some shared file systems do not show file locks between nodes. The status of a submitted run therefore relies on neither locks nor process groups. Launches, investigation decisions and installation changes still use locks, so they come from one login node at a time. Entanglix does not enforce this. Reading and aborting work from any node. Two nodes that launch at the same moment could exceed an investigation's limit.

### 2.4 Ending a run

- **Abort:** the abort request is written first. If the job has started, its runner sees the request, ends the job and records the run as aborted, as today. `scancel --ctld` with a state filter then removes the job only if it is queued or suspended, because a suspended runner cannot see the request. Slurm applies the filter itself, one state per call. The login node records the end only when Slurm no longer has the job and no start was recorded.
- **Slurm's time limit, or a running job cancelled outside Entanglix:** Slurm signals the runner, which records the run as aborted. Slurm writes its reason to the job's own log file, so reading the run shows that line too.
- **A queued job cancelled outside Entanglix:** no runner existed, so the run reads as interrupted. `reconcile-run` settles it with uncertain usage, as for any lost run.
- **Lost node or killed runner:** the run reads as interrupted, and `reconcile-run` settles it after Slurm confirms that the job is gone. It is never completed.
- **Stopped investigation:** queued and running jobs are aborted. A job that starts during the stop still ends, because it finds the stop at its start or the abort request afterwards.
- **Deadline:** the runner ends a running job at the deadline. A queued job stays in the queue, and is refused when it starts, so nothing computes after the deadline. Until then it can be aborted, and it keeps the installation from changing (§2.6). Slurm's `--deadline` is not used, because it refuses every job whose time limit reaches past the deadline, even one that would finish in time.

### 2.5 GPU

| When | What is checked |
|---|---|
| Launch, on the login node | The engine, its installed packages, and a `cuda` line in the settings |
| Start of the job, on the compute node | The existing GPU check: driver, visible device, and cuDensityMat when it is the engine. A failure ends the run before it computes |
| `components add gpu`, on a login node | The same check, as a short GPU job whose result the command waits for |

- `run.toml` is written before any GPU is seen, and the start record before the GPU check. The job therefore records the GPU and its driver and library versions in a file of their own, `runner/gpu.toml`. A replay compares this file as well as `env_hash`, so a different driver is reported as a different environment.
- Slurm assigns the GPU. The job still takes Entanglix's GPU lock, which its process requires, but keeps it in a temporary folder. An earlier job's unfinished record therefore cannot block it.
- `components add gpu` is refused on a machine without a GPU, unless the settings have a `cuda` line.
- The check can wait in the GPU queue for many minutes. The component is recorded as added before that, so interrupting the wait loses only the check. The command also releases the installation before it waits, so other launches are not refused meanwhile. The check counts as an Entanglix job in Slurm, which keeps the installation unchanged until it ends (§2.6).

### 2.6 Changing the installation

Adding a component or plugin, or removing a version, is refused while the user has an Entanglix job in Slurm. The environment lock cannot show this, because it is not visible between nodes. As a second guard, a job compares the installed packages with those recorded at its launch when it starts, and does not compute if they differ. This covers a submission whose outcome was unclear, and a change made from another login node.

## 3. Build by step

```text
Trial on a cluster (§4, done)
    |
9-1 submission, state and ending
    |
9-2 GPU jobs and the GPU component
    |
9-3 references, conduct and S1 evidence
```

| Step | Work | Evidence before advancing |
|---|---|---|
| 9-1 — Submission, state and ending (§2.1–§2.4) | The settings; submission in `JobEnvironment.run`; the entry on the compute node; status, wait, abort and reconciliation through Slurm; stopping an investigation | With stand-in Slurm commands: every kind of job completes with the same results as a local run. A wrong input is refused without a submission. An input edited while the job is queued does not change the run. A queued job and a running job are aborted. A job that starts during its abort is recorded once. A lost job reads as interrupted, never as completed. A run submitted just after Slurm was asked does not read as interrupted. A submission that times out after Slurm accepted it is found by name. One that is not found reads as unknown, and its job does not compute if it appears after `reconcile-run`. A launch lost before or after the submission is never submitted again. A waiting command ends when its job is lost. Slurm not answering reads as unknown. A refused submission is a failed run with Slurm's message. An ordinary command returns the job's exit code. The job solves no subsystem again. Without settings, the existing tests pass unchanged |
| 9-2 — GPU (§2.5, §2.6) | CUDA launches without a local GPU; the check and its record at the start of the job; the GPU component on a login node; the refusal of environment changes during jobs | With stand-ins: a failed GPU check ends the run before it computes, and the observed versions are recorded. A replay on another driver does not report a matching environment. The component is refused without a `cuda` line. An environment change is refused while a job is queued |
| 9-3 — References, conduct and S1 evidence | A cluster section in the run reference; the environment, MCP and investigation references; the conduct and skills where they describe launches; the documents of §5; the smoke run | The documented setup works from a clean installation on a real cluster. The smoke run of §6 passes |

Each step is one commit on a local branch, and the block is reviewed as a whole.

## 4. Settled on a cluster

A prototype in a separate copy ran on a Slurm cluster whose login nodes allow 6 GB of memory per user. It confirmed the approach of §2. It did not yet cover failed submissions, commands that wait for their job, the subsystems passed to the job, or the comparison of GPU records in a replay. Their evidence comes with 9-1 and 9-2.

| Question | Answer |
|---|---|
| How large a model can the launch check build on a login node? | A readout model with 5,000 states took 0.6 GB, and one with 20,000 states 3.4 GB and about a minute. Circuits stayed below 2 GB. Much larger models may not fit, and are then launched from inside a Slurm job |
| Does the runner record the end when Slurm's time limit expires? | Yes, as aborted, with the log kept. The cluster ended the job some minutes after the limit, by its own setting |
| What is left after the runner is killed outright? | The run reads as interrupted, and `reconcile-run` settles it |
| How soon does a login node see `FINISHED`? | Within about 0.1 s. No finished run read as interrupted |
| Can several jobs start together? | Ten jobs submitted at once all completed |
| Does a job need the internet? | No. A run completed with its proxy settings pointing nowhere |
| Do control and dynamiqs launch checks work without a GPU? | Yes. Both were launched from a login node and completed on a GPU, as did cuDensityMat |
| Is the GPU identified correctly when Slurm renumbers it? | Yes. The job got the node's second GPU, which it saw as device 0, and recorded that GPU's own identifier |
| Are file locks visible between nodes? | Not the kind Entanglix uses. Another kind was, but using it would change the locks on workstations too |
| Can Slurm's `--deadline` cancel queued jobs in time? | It refused a job with a 10-minute limit and a deadline 5 minutes away. Two jobs that were held back were still listed a minute after their deadline |
| Does an empty `CUDA_VISIBLE_DEVICES`, as the MCP server sets it on a login node, reach the job? | No. Slurm's own value replaces it |

## 5. Documents that change

Block 9 was written before a target was known. The checklist's S1 section already follows this guide. These statements change with 9-3:

| Document | Now | Becomes |
|---|---|---|
| Contract §7, usage | Scheduler accounting | Measured by the runner on the compute node; the run records Slurm's job number |
| Contract §7 and §2, outputs | Small artifacts mirrored back | The run directory is on storage that login and compute nodes share |
| Contract §4, `timeout_seconds` | The scheduler time limit on a cluster | The runner's timer, with a matching scheduler limit |
| Contract §4, `deadline` | Queued jobs are cancelled at expiry | On Slurm, a queued job is refused when it starts after the deadline |
| Contract §2, `env_hash` | Covers the driver and CUDA versions | For a job in Slurm, `runner/gpu.toml` holds them |
| Contract §7, coordination | One coordinating agent | On a cluster, its launches, investigation decisions and installation changes come from one login node at a time |
| Roadmap, Block 9 | Slurm or Kubernetes, an `Executor` interface, mirroring, warming and lost-contact timeouts | The scope of this guide |
| ADR-0001 | The scheduler is deferred | Slurm |
| ADR-0003 | Local execution only | The decisions of §2, with their reasons |

## 6. Layout and validation

```text
src/entanglix/slurm.py            # settings, submit, state, cancel, and the entry on the compute node
src/entanglix/runner.py           # submission, status, abort, reconciliation
src/entanglix/protocols/          # launches without a local GPU, and the job's GPU record
src/entanglix/investigations.py   # stopping queued jobs
src/entanglix/installation.py     # GPU component on a login node, refusal during jobs
tests/test_slurm.py               # with the stand-in Slurm commands of tests/data/slurm_stand_in.py
```

All Slurm calls stay in `slurm.py`, so another scheduler could replace them. No interface is built for that now.

- **Tests:** the stand-ins are short scripts on `PATH` that start, list and cancel processes. The tests need no cluster and run with the CPU suite.
- **Smoke run on a real cluster:** from a clean installation, add the GPU component on the login node. Run a CPU sweep, a GPU simulation with cuDensityMat, a GPU sweep in batches, and a check. Abort one queued and one running job. Compare the sweep's results with a local run of the same files.
- **Live agent session:** only on the owner's word, after its cost is estimated.

[Checklist S1](checklist.md#s1--cluster-execution-block-9) is the sole acceptance list; this guide adds no completion gates. Before retiring this guide, keep its lasting decisions in ADR-0003 and its instructions in the operational docs.
