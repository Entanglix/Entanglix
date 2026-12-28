# Results catalog

The catalog keeps designs worth using again: a device, a pulse, or both. A promoted entry names the run it came from and the checks that run had.

| Step | Who | Command |
|---|---|---|
| 1. Stage a design from a completed run | You, or your agent when you ask for it | `register-result` |
| 2. Read it, and the checks of its run | Either | `read-entry`, `read-run` |
| 3. Promote it | You | `promote` |
| 4. Use it in new work | Either | `system_entry` or `starting_pulse` in an input file |

```sh
entanglix register-result research_runs/transmon/<run_id> --design device --point 1 --claim "Largest shift of the EJ sweep"
entanglix read-entry <staged_id>
entanglix promote <staged_id>
entanglix list-catalog
```

An agent stages with the `register_result` tool, whose arguments have the same names. Staging and promoting never change the run.

A staged entry names its run, but does not list the checks: promotion adds them. Look at them with `read-run` before you decide.

## What a run can supply

| Run | Device | Pulse |
|---|---|---|
| `simulate` | Its system file, with the values of `[parameters]` | None |
| `sweep` | The system file of one point: `--point N` | None |
| `control` | Its system file, with the values of `[parameters]` | The solved pulse |
| `calibrate` | Its system file, with the fitted values. If there are several solutions: `--solution N` | None |
| Script | Its system file, or one that the script published: `--artifact NAME` | A pulse that the script published: `--artifact NAME` |

`--design` is `device`, `pulse` or `device_and_pulse`. The last is for control runs, whose pulse was solved for that device.

- **Sweeps:** the device holds only device parameters. A varied drive amplitude or frequency belongs to the simulation and is kept as a note.
- **Calibrations:** every fitted value is written, also one that the data did not determine. The entry lists those. A [device update](calibration.md#device-update-proposals) for your own system file carries only the determined ones.
- **Scripts:** a published system file must be valid, with its files beside it in `artifacts/`. A published pulse is an NPZ file with the arrays `kind` (`"zero_order"`), `times_ns` (starting at zero), `amplitudes_ghz` (one row per channel) and `channels` (one name per row).

Staging is refused, with the reason, if the run did not complete, if its inputs were changed or have an [earlier format](runs.md#versions-and-compatibility), or if it has no such design. A control run's pulse can be staged also from an earlier format.

## Promotion

`promote` is your decision. You run it, or you approve the agent's run of that exact command ([your three commands](mcp.md#your-three-commands)). It makes a permanent copy, with an ID that starts with `e` instead of `s`.

Promotion runs no check and requires none. It looks at the checks that exist for this design:

| Existing check | Effect |
|---|---|
| `integrity`, `segments`, `spectral_refinement`, `replay` or `constraints` failed | Promotion is refused, also if a later run of the check passed |
| `target` failed, or the withheld data of a calibration agreed less than expected | Recorded, does not block |
| `diagnostics` and others without pass or fail | Recorded, does not block |
| Unfinished, or for other data than the design's | Listed as unusable |
| Never run | Listed as not run |

For a sweep, only checks of the chosen point count, and for a calibration, only those of the chosen solution. Promotion is also refused if the run's results have changed or are missing.

## Reusing a device

Name the entry in place of a system file:

```toml
format_version = "0.2.0"
system_entry = "e20261025T153012123456Z-1a2b3c4d"
kind = "spectrum"
levels = 3
```

This works in simulations, control problems and calibrations. A sweep uses the entry of its base simulation. `[parameters]` and sweep axes apply as usual. Other files, such as an initial state, stay beside your input file.

The new run keeps its own copy of the device and names the entry and the run it came from. **The checks of the entry do not cover the new run.**

In an investigation, a base can name the entry too. Its `inputs` then list the digests of the entry's `system.toml` and its other files.

## Starting from a pulse

```toml
[starting_pulse]
entry = "e20261025T153012123456Z-1a2b3c4d"
```

This starts a control solve from the entry's pulse. A pulse that does not fit the problem is refused, not changed. See [Starting pulse](control.md#starting-pulse).

## Reading the catalog

`list-catalog` shows staged and promoted designs with their claim and source. `read-entry` takes either ID and shows the whole record:

- `source_run` and `ancestors`: the run it came from, and the runs before that;
- `checks`, `checks_not_run` and `unusable_evidence`: the state at promotion. Later checks stay with the run;
- `reuses`: the runs and investigations that used the entry.

A source run that was deleted is shown as `unavailable`. The design stays readable.

The files are in `research_runs/_catalog/`, under `staging/` and `entries/`. They are read-only, and no command removes them.
