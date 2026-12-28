---
name: calibrate
description: Fit Entanglix device parameters to spectroscopy, request calibration checks with withheld data, and stage a device-update proposal for the operator to apply.
version: 0.2.0
---

# Calibration from spectroscopy

| Before you | Read |
|---|---|
| Prepare data | "Measurement datasets" and "Holdout splits" in `reference/operations/calibration.md` |
| Write a calibration | "The calibrate protocol" in `reference/operations/calibration.md` |
| Explain a result | "Outcomes" and "Report" in `reference/operations/calibration.md` |
| Request a check | "Checks" in `reference/operations/calibration.md` |
| Propose a device update | "Device-update proposals" in `reference/operations/calibration.md` |

## Keep the holdout data out of the fit

Withheld data are split off with `split-dataset` or measured separately, before the fit. List
only training datasets in the specification: never a holdout part, the dataset it came from, or
one that overlaps it. If there are no withheld data, report that the fit was not tested on any.

## Launch and read

Call `calibrate`, then `read_run` with the returned path. In an investigation, name an approved
base. The specification, system and datasets must match it exactly.

When the run has ended, read its `outcome` before any value. No outcome is a pass or a fail.

| Outcome | What to report |
|---|---|
| `solution` | The fitted values with their uncertainties |
| `several distinct solutions` | How far apart they are. Name one by its index in `solution` for every check and proposal; never choose one silently |
| `insufficient evidence` | The combinations of parameters that the data do not determine. A parameter in one has no uncertainty |
| `anchor initialization failed under the declared search`, or `no fit` | That there is no solution, and why each start ended |

Give each parameter's uncertainty and its ratio to the prior width: a ratio near one means that
the data barely constrain it. Uncertainties are local and depend on which peak was assigned to
which transition. Also report bounds that were hit and starts that did not converge.

## Checks

Issue `check` only when the user asked, for this run or as a standing request.

| Check | What it does |
|---|---|
| `holdout` | Scores the withheld data at the fitted values, without fitting again. Pass the dataset's path in `holdout`. It passes or fails only against an `expect_coverage` that the user declares |
| `identifiability` | Computes again, with fixed tolerances, which parameters the data determine |
| `refinement` | Predicts the assigned peaks with a larger truncation |

Read the details with `read_run(detail=True)`. Coverage over all peaks counts unexplained,
unresolved and undetermined peaks against the fit.

## Propose a device update

Only when the user wants one, call `propose_device_update` with the run, and `solution` if there
are several. It writes a proposal beside the run and changes nothing else. Report what it
proposes, what it leaves out, and which checks the run had.

Applying it is a human action. Give the user the command with their own system file:

```sh
entanglix apply-device-update <run path>/proposals/<n>.toml <system file>
```

If it reports a changed model input, name the file, so that they can inspect it. Even an edited
comment counts as a change.

## Repeat

`rerun` fits the frozen inputs again. Its checks and proposals start from nothing.

## When to stop and ask

- The data do not determine a parameter that the user needs: say which measurement would.
- There are several solutions: show them, and ask which one to test.
- The holdout data disagree with the fit: report it before any proposal. Do not add them to the
  fit.
