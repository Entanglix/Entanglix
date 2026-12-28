# Investigations

An investigation is a research question with terms that you approve: what may be computed, which evidence is needed, when to pause, and optional limits. Launches outside the terms are refused.

You do not need one for single jobs. It helps when an agent works through many runs, or over several sessions, because the terms, results and conclusions stay together.

## How it works

| Step | Who | Command |
|---|---|---|
| Write the terms | Agent or you | `create-investigation` |
| Start them | You | `investigation-decision … start` |
| Launch jobs within them | Agent | `simulate`, `sweep`, `control`, `calibrate`, `check`, with the investigation and a base |
| Record what was learned | Agent | `record-finding` |
| Change the terms | Agent proposes, you approve | `revise-investigation`, then `investigation-decision … approve-revision` |
| Release a review | You | `investigation-decision … release-review` |
| Stop | Either | `stop-investigation` |
| Resume | You | `investigation-decision … resume` |

`investigation-decision` is one of [your three commands](mcp.md#your-three-commands). In the examples below, `$INV` is the investigation's folder, `research_runs/_investigations/<investigation_id>`.

## Declare the terms

These terms let an agent vary the drive in the [readout example](../../examples/readout/README.md). Its `readout.toml` asks for a GPU: without one, set `device = "cpu"` there first.

```toml
# investigation.toml
format_version = "0.2.0"
question = "Which amplitudes bracket an additional coherence loss of 0.01?"
assumptions = ["Coherence decreases with amplitude at the sampled points."]
review_criteria = ["A wider amplitude range needs user review."]
stop_criteria = ["Stop when the permitted method cannot establish the claim."]

[scope]
operations = ["simulate", "sweep", "check"]

[[scope.bases]]
name = "rwa"

[scope.bases.inputs]
"system.toml" = "<sha256>"
"simulate.toml" = "<sha256>"  # of readout.toml
"readout-state.npz" = "<sha256>"
"quantities.py" = "<sha256>"

[[scope.bases.variations]]
target = "evolution.drive_amplitudes_ghz.readout"
range = [0.0, 0.002]

[evidence_requirements]
requirements = ["Report the bracket, convergence evidence, and limitations."]

[evidence_requirements.checks]
rwa = ["integrity", "segments", "diagnostics"]

[checkpoint]
finished_attempts = 10

[limits]
```

| Field | Meaning |
|---|---|
| `scope.operations` | The kinds of job that are allowed: `simulate`, `sweep`, `control`, `calibrate`, `run_script`, `check` |
| `scope.bases` | The exact input files a job may use. `inputs` gives the SHA-256 digest of every one, also of arrays and scripts that the input names, from `sha256sum FILE` |
| `variations` | What a job may change in a base. Nothing else may differ |
| `evidence_requirements` | What a conclusion needs. `checks` is a standing request for each base: the agent issues these checks after each run |
| `checkpoint` | When to pause for an assessment: after `finished_attempts` jobs, or `elapsed_seconds`. Required |
| `review_points` | Optional names with a number of finished jobs, such as `strategy = 20`. Work then waits for your release |
| `limits` | Optional: `job_count`, `job_seconds`, and `deadline` with a UTC offset, such as `2026-10-05T18:00:00Z`. Leave the table empty for none |

Assumptions, criteria and requirements are text for you and the agent. Entanglix keeps them, but cannot judge them.

**File names in a base** are fixed: `system.toml`, `simulate.toml`, `control.toml`, `starting-pulse.npz`, `calibrate.toml` and `script.py`, whatever your files are called. All other files keep their names, except those of a script: they have the name given with `--input`, such as `data` for `--input data=measured.csv`. For a promoted device, add `system_entry` ([Reusing a device](catalog.md#reusing-a-device)).

**Variations** have a `range` with both ends allowed, or a list of `values`. The targets are:

- `parameters.<name>`;
- `evolution.drive_amplitudes_ghz.<drive>`, `evolution.carriers.<drive>.frequency_ghz` and `evolution.frame.frequencies_ghz.<subsystem>`;
- `pulse.seed` for control, as a list.

If two targets must change together, such as a carrier and its frame, pair them with `linked_values = { "<other target>" = [...] }`, one for each entry of `values`.

## Draft, start and revise

```sh
entanglix create-investigation investigation.toml
entanglix read-investigation $INV
entanglix investigation-decision $INV start --revision 1
```

A draft allows nothing until you start it. To change any term, supply the complete new terms. The old ones stay in force until you approve:

```sh
entanglix revise-investigation $INV revised.toml
entanglix investigation-decision $INV approve-revision --revision 2 --note "Accept the revised evidence plan."
```

## Launch work within the terms

Give the unchanged base file, the investigation, the base's name and the values to change. A sweep has a file of its own:

```toml
# amplitudes.toml
format_version = "0.2.0"
base = "readout.toml"
store = "all"  # the segments check needs every state

[[axes]]
id = "amplitude"
target = "evolution.drive_amplitudes_ghz.readout"
values = [0.0, 0.001, 0.002]
```

```sh
entanglix simulate readout.toml --investigation <investigation_id> --base rwa --vary evolution.drive_amplitudes_ghz.readout=0.001
entanglix sweep amplitudes.toml --investigation <investigation_id> --base rwa
```

The tools take the same as `investigation_id`, `base` and `values`.

- **Sweeps:** `base` in the sweep file names the permitted simulation file. The axes supply the values, and every point is checked against the terms.
- **Control:** only `parameters.<name>` and `pulse.seed` can vary. Another solver or other options need another base.
- **Calibrations and scripts:** nothing can vary. All files must match the base.
- **Checks and reruns** belong to the investigation of their run without being told. Each is a job of its own.

A refusal names the term, limit, checkpoint or review that blocks the launch. It creates no run and uses no allowance.

## Usage and optional limits

- **`job_count`** counts every admitted job, including checks, reruns and jobs that failed.
- **`job_seconds`** limits the running time of all jobs together, on CPU and GPU alike. GPU time is recorded, but cannot be limited.
- **`deadline`** refuses launches after it, and stops running jobs. A job in a Slurm queue can stay there past the deadline. It ends as `aborted` when it starts, without computing.

Under `job_seconds`, a job reserves its timeout when it is admitted, or everything that remains if it has none. When it ends, its actual time replaces the reservation. An interrupted job keeps its reservation, also after it is reconciled, because its real use is unknown. For example, with `job_seconds = 600` and a job with a timeout of 100 seconds running, 500 seconds remain for others. If that job ends after 40 seconds, 560 remain.

A job is stopped when its reservation is used up. Stopping takes up to a few seconds, so the usage can end slightly above a limit; the record shows by how much.

Usage continues across sessions and revisions.

## Findings

```toml
# finding.toml
kind = "assessment"
runs = []
learned = "The model and evidence plan have been agreed."
unresolved = ["The seed grid has not run yet."]
decision = "continue"
rationale = "The first experiment fits the agreed scope."
next_experiment = "Run the seed grid."
```

```sh
entanglix record-finding $INV finding.toml
```

| Field | Values |
|---|---|
| `kind` | `assessment` at a checkpoint, `interpretation` in between, `report` at the end |
| `runs` | The IDs of the runs it rests on. They must belong to the investigation. A report lists every one, also failed and interrupted ones |
| `learned` | What the results mean. The measurements stay in the runs |
| `decision` | `continue`, `refine`, `stop`, or `review` together with a `review_name` |

Entanglix adds the usage and, for each run, the checks that ran and did not run. A decision is a recommendation: `stop` stops nothing, but `review` opens a review. Findings cannot be changed later.

**A report for you,** with the question, the latest finding, every run and the full history:

```sh
entanglix report-investigation $INV --output report.md
```

## Checkpoints and reviews

**Checkpoint.** When it is due, launches are refused until the agent records a finding of kind `assessment`. Every finished job counts, including checks and failures. An interrupted job counts once it is reconciled. Elapsed time runs from the start or the last assessment, also while the investigation is stopped.

**Review.** It opens when a finding asks for it, or when a review point is reached. All launches then wait for you:

```sh
entanglix investigation-decision $INV release-review --review strategy --note "Proceed with the current method."
```

An assessment or a new revision does not release a review. Jobs that already run may finish.

## Stop and resume

```sh
entanglix stop-investigation $INV user_cancellation --note "Pause this work."
entanglix investigation-decision $INV resume
```

Stopping refuses new launches and cancels all jobs, including queued ones. The reason is one of `evidence_completion`, `insufficient_progress`, `model_or_strategy_limitations`, `user_cancellation`, `configured_limits`, `interruption` and `review_handoff`.

Resuming needs all reviews released. It allows new launches, but does not bring cancelled jobs back or reset any usage. A new session reads the same records and continues from there. Repeat an interrupted job with [`rerun`](runs.md#recover-an-interrupted-run).
