---
name: gpu-budget
description: Assess measured Entanglix job costs, optional investigation limits, and GPU ownership before continuing or stopping research.
version: 0.2.0
---

# Resources and GPU use

| Before you | Read |
|---|---|
| Propose a limit, or explain one | "Usage and optional limits" in `reference/operations/investigations.md` |
| Deal with a busy GPU | "Local GPU ownership" in `reference/operations/runs.md` |
| Work on a cluster | "Jobs on a Slurm cluster" in `reference/operations/runs.md` |

## Cost

If the cost of a computation is unknown, propose a small pilot run and say what it would
measure. Launch it only when the user agrees, or when the plan or the terms already cover it.
Estimate from finished runs of the same kind, and state how the size differs. Small systems can
be faster on CPU.

## Limits

There are none unless the user sets them. `read_investigation` shows usage, open commitments
and what remains.

- `job_count` counts every admitted job, including checks, failed jobs and reruns.
- `job_seconds` counts running time, the same for CPU and GPU. GPU time is recorded, but cannot
  be limited.
- Under a `job_seconds` limit, an admitted job reserves its timeout, or everything that remains
  if it has none. Propose a timeout, so that other jobs can still start. When the job ends, its
  actual time replaces the reservation. An interrupted job keeps its reservation.
- A deadline stops running jobs. A job that waits in a Slurm queue can stay there past the
  deadline. It ends as `aborted` when it starts, without computing.

## GPU

- One job uses a local GPU at a time. While it is busy, a launch is refused before a run
  exists and uses no allowance. Look at the running job, then wait or hand off. Do not launch
  repeatedly.
- On a cluster, GPU jobs wait in Slurm's queue, and a queued job already counts as admitted.
- If it is unclear who holds the GPU, never remove locks. Read the lost run and reconcile it.

`abort_run` stops one job. `stop_investigation` also cancels jobs that have not started, and
resuming does not bring them back.

## When to stop and ask

- The next job may not fit in what remains: say so, and propose a smaller job or complete
  revised terms.
- The next result could not change the answer, or the precision is no longer meaningful:
  recommend a stop. Free resources are no reason to continue.
- The scope or the evidence cannot settle the question: record a review handoff.
