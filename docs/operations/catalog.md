# Results catalog

The catalog keeps designs taken from completed runs: a device, a pulse, or both. Stage a design with `register-result`, inspect its source evidence, and promote it through the operator command `promote`. Staged candidates and promoted entries retain their lineage and evidence digests.

## Candidates

A candidate is one of three designs:
- **Device:** a system file and every file it references, namely subsystem sources and array files.
- **Pulse:** a pulse in the neutral form, with the name of each channel.
- **Device and pulse:** both, from a control run, whose pulse was solved for its device.

One completed run supplies the design:

| Source run | Device | Pulse |
|---|---|---|
| `simulate` | The frozen `system.toml`, which holds the spec's parameter overrides | None |
| `sweep` | `--point N`: the point's frozen system, which holds the point's values | None |
| `control` | The frozen system, which holds the spec's `[parameters]` values | `artifacts/pulse.npz`, with channel names from the frozen control spec, in order |
| `calibrate` | The frozen system with every fitted parameter of the solution written; `--solution N` names it among several | None |
| `script` | The frozen system, or `--artifact NAME`: a system file the script published | `--artifact NAME`: a neutral pulse the script published |

Any other completed run supplies its frozen system as a device. A verification run holds no design. Each selector belongs to one protocol, and a selector given for another is refused.

**Sweep points.** A device is the point's frozen system. A sweep axis on an evolution setting, such as a drive amplitude, carrier or frame frequency, is a protocol setting and not part of the device. The point's index, coordinate and every varied value are recorded as context.

**Calibration solutions.** Every fitted parameter's value from the solution is written into its `value` in the system file's parameter table, determined or not, so the device is the one the solution's checks evaluate. Each written parameter's `source` reads `calibration run <system_id>/<run_id>, solution <N>, result sha256 <digest>`. Units, priors and every other field are unchanged, and the file is rewritten as canonical TOML. The record lists the parameters the solution does not determine and names the run's `result.toml`, which holds the solution's uncertainty report. The axis map's flux parameter is not written; its name and the fitted offset and period are recorded as context. A device-update proposal carries only determined parameters; see the [calibration reference](calibration.md#device-update-proposals).

**Script files.** A published system file must validate, and the files it references must lie beside it in `artifacts/`. A published pulse holds exactly the arrays below.

**Neutral pulse.** A staged `pulse.npz` holds:
- `kind = "zero_order"`;
- `times_ns`: N ≥ 2 knots, starting at zero and strictly increasing;
- `amplitudes_ghz`: finite, one row of N values per channel;
- `channels`: one distinct, nonempty name per row.

These are the arrays of the [control pulse](control.md#neutral-pulse-and-candidate-record), with the channel names added. A pulse that does not meet them is refused. A pulse without `kind`, as the earliest control runs wrote it, is read as `zero_order`, and the staged copy holds `kind`; any other `kind` is refused. The same reading applies when such a run's pulse is a starting pulse.

## Staging

```sh
entanglix register-result RUN --design device --point 1 --claim "f0 = 0.3 point of the spectrum sweep"
entanglix register-result RUN --design device_and_pulse --claim "X gate at 60 fF"
entanglix register-result RUN --design device --solution 0 --claim "Fit to cooldown 3"
```

`--design` is `device`, `pulse` or `device_and_pulse`. `--claim` states what the candidate is offered as, and is required. The output is the published record as JSON, with the folder's path relative to the runs root.

Staging refuses:
- a run that is not completed;
- a run outside `<runs_root>/<system_id>/<run_id>`, or one whose frozen inputs no longer match their recorded digests;
- a run that holds no design of the requested kind, such as a pulse from a simulation;
- a sweep without `--point`, a point outside the grid, a failed point, and a calibration with several solutions without `--solution`, or with no solution;
- a pulse not in the neutral form, or a published system file that does not validate;
- an empty claim.

A refused request writes nothing, and staging never changes the source run.

```text
<runs_root>/_catalog/staging/<staged_id>/
  record.toml
  device/system.toml
  device/<each referenced file>
  pulse.npz
```

Staged IDs have the form `s20261025T153012123456Z-<8 hexadecimal digits>`: a UTC timestamp with microseconds and a random suffix. Each folder is written under a temporary name inside `_catalog/` and renamed into place, so a reader sees a complete folder or none; concurrent requests publish separate folders. The files are read-only, and no command changes or removes a staged folder.

## The staged record

Every path in `record.toml` is relative to the runs root.

| Field | Meaning |
|---|---|
| `record_version`, `kind` | `1` and `staged_candidate` |
| `staged_id`, `created_at`, `design`, `claim` | The candidate's ID, UTC creation time, design and claim note |
| `[source]` | `run` as `<system_id>/<run_id>`, `protocol`, `investigation_id` when the run belongs to one, and `point`, `solution` or `artifact` when one was selected |
| `parent_entry_ids` | The catalog entries the source run's manifest names; empty when it names none |
| `[evidence]` | `result_sha256`, the digest of the source `result.toml`; `artifact_sha256`, the digest of the primary artifact that built-in checks bind (`output`, `pulse` or `assignment`), absent for a script; `source_files`, the digest of every source file the design was copied from |
| `[device]` | `path` of the staged device folder, `files` with each file's digest by name, and for a calibration solution `written` values and the `undetermined` parameters |
| `[pulse]` | `path`, `sha256`, `channels`, `knots` and `duration_ns` |
| `[context]` | `sweep`: `point`, `coordinate` and `values`; `calibration`: `solution`, `outcome`, `fit_report` and, with an axis map, `axis_map` |

Check outcomes are not copied. They stay in the source run's verification history, which `read-run` lists.

## Promotion

The user promotes a staged candidate, or approves the agent's run of the exact command in the runtime's prompt ([human decisions](mcp.md#human-decisions-and-continuation)):

```sh
entanglix promote s20261025T153012123456Z-1a2b3c4d --runs-root research_runs
```

There is no research-tool operation for promotion. The command creates one immutable entry under `_catalog/entries/` with its own copies of the design files. It keeps the staged record unchanged. The entry ID replaces the staged ID's `s` prefix with `e`, so concurrent promotions of the same candidate address one destination; exactly one succeeds. Its timestamp identifies the original candidate, and `promoted_at` records the promotion time. A second promotion is refused. Rejected promotions publish no entry.

Promotion checks that the source still exists and is completed, and that its result, artifacts and the source files named in the staging record match their digests. Missing or changed evidence is refused. It reads existing verification attempts and runs no check itself. No check is required for promotion.

A check counts only when it completed, still matches the source result and artifact, and covers the selected candidate. For a sweep point, the point's own outcome is used, even when the aggregate outcome differs because another point failed. For calibration, only checks on the selected solution count. Checks at other points or on other solutions confer no evidence on the candidate.

- A counted failure of `integrity`, `segments`, `spectral_refinement`, `replay` or `constraints` refuses promotion and names the check and attempt. A later pass does not remove an earlier counted failure.
- A missed holdout coverage expectation, a failed `target`, or a failed `declared_expectation` of an earlier sweep is recorded and permits promotion. Descriptive checks never block.
- A run recorded in an earlier format lists no relevant checks; its entry gives the reason in `checks_unlisted`, and the checks already recorded on it count as usual.
- Invalid, unfinished and mismatched verification attempts are listed under `unusable_evidence`, with their status, policy version and requested names when readable. They supply no usable outcome, and are distinguished from checks never run.

The entry contains the staging record, with its design paths pointing to its own folder, and adds:

| Field | Meaning |
|---|---|
| `kind`, `entry_id` | `catalog_entry` and the promoted entry ID; `staged_id` retains the source candidate |
| `promoted_at`, `[promoter]` | Promotion time and `kind = "operator-cli"` with the OS user name, or the numeric UID when no name is available |
| `checks` | Each counted check's name, outcome, runs-root-relative verification run and policy version. Descriptive outcomes are labelled `descriptive`; the report and its scope stay in the verification run |
| `checks_not_run` | Relevant checks with no covering outcome or identified unusable attempt; an unusable attempt is shown separately rather than described as a check never requested |
| `unusable_evidence` | Verification attempts that cannot supply evidence for this promotion |

The check references record the evidence available at promotion. Later checks remain in the run history and do not change the entry.

## Reusing a device

A simulation, control or calibration spec may name a promoted device through `system_entry` instead of `system`. Declare exactly one. A sweep uses the entry named in its base simulation spec. A staged candidate or a pulse-only entry is refused as a system source.

```toml
format_version = 1
system_entry = "e20261025T153012123456Z-1a2b3c4d"
kind = "spectrum"
levels = 3
```

The entry is resolved in the command's `--runs-root`, or the MCP server's configured root. The Python protocol compilers accept `runs_root` for the same purpose. Other protocol inputs, such as initial-state arrays and calibration measurements, remain beside the protocol file. Optional parameter overrides and declared sweep axes apply to the copied device as usual.

The run freezes the complete device under `spec/`, with `system = "system.toml"` in its compiled protocol. Its manifest records `source_entry_ids`, and the entry's source run joins `parent_run_ids`. Registering a candidate from this run records those entries as its `parent_entry_ids`. Reusing a device does not run checks or apply the source entry's outcomes to the new computation.

An investigation base may also declare `system_entry`. At drafting or revision, its `inputs` must contain matching digests for the entry's `system.toml` and every referenced file; protocol and data digests are additional inputs. Every launch under that base records the entry, including a protocol that names an exact local copy of the device. Admission still checks the complete approved bundle and permitted varied values.

Linked reruns use the device files frozen in the prior attempt and preserve its entry IDs. They need no catalog, and investigation reruns still use the current approved terms.

## Starting from a pulse

A control spec may start its solve from a promoted entry's pulse:

```toml
[starting_pulse]
entry = "e20261025T153012123456Z-1a2b3c4d"
```

The pulse is matched to the problem's channels, knot count, time-step bracket and bounds, and refused rather than changed when it does not fit. Only a solver that declares starting-pulse support accepts it. The run freezes the pulse beside its ProblemSpec, and its manifest records the entry in `source_entry_ids`. The [control reference](control.md#starting-pulse) describes matching, solver support, the other sources and the records.

## Reading the catalog

```sh
entanglix list-catalog --runs-root research_runs
entanglix read-entry s20261025T153012123456Z-1a2b3c4d --runs-root research_runs
entanglix read-entry e20261025T153012123456Z-1a2b3c4d --runs-root research_runs
```

`list-catalog` lists staged records and promoted entries in candidate creation order, with ID, status (`staged` or `promoted`), path, design, source run, claim and creation time. Both records remain listed after promotion; the entry's `staged_id` links them. A record that cannot be read is listed as `invalid` with a diagnostic.

`read-entry` returns the record with a `lineage` table:
- `source_run`: the run's path, ID, protocol, status and `parent_run_ids`;
- `ancestors`: each run reached through `parent_run_ids`, in the same form.

A promoted entry also has `reuses`: `runs` lists each manifest that records its ID, with the relative run path, protocol and investigation ID when present; `investigation_bases` lists the investigation ID, revision and base name of every base naming it, including proposed revisions. These are references from retained records, without loading the scientific outputs.

A run whose directory no longer exists is reported as `unavailable`; the staged design stays readable. Failed and unstaged runs remain readable through `list-runs` and `read-run` without the catalog.

## Research tools

The [stdio MCP server](mcp.md#tool-surface) exposes the same backing operations:

- `register_result(run, design, claim, point=None, solution=None, artifact=None)` stages a candidate; `run` must resolve directly to `<runs_root>/<system_id>/<run_id>` using the server's configured runs root. Runs under nested roots are refused.
- `list_catalog()` lists staged candidates and promoted entries, wrapped under `result`.
- `read_entry(identifier)` reads either a staged candidate ID or a promoted entry ID, including its check scope and lineage.

The server supplies the runs root; it is not a tool argument. Paths in replies are relative to that root, as in the CLI output. A refused request publishes no candidate. There is no promotion tool; promotion remains the operator command above. The existing job tools need no new arguments: their specs name a device through `system_entry` or a starting pulse through `starting_pulse`.
