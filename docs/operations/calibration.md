# Calibration

A `calibrate` job fits the parameters of a device model to measured spectroscopy. It reports the fitted values with their uncertainties, the peaks that it could not explain, and the parameters that the data do not determine. You can then test the fit on withheld data and write the values into your system file.

The steps:

1. Convert the measurement into a [dataset](#measurement-datasets), and check it with `entanglix validate-dataset`.
2. [Withhold](#holdout-splits) a part of the data.
3. Give the [parameters to fit](#parameters-and-bias) a range in the system file, and write the [calibration](#the-calibrate-protocol).
4. Launch it, and read the [outcome](#outcomes).
5. Request [checks](#checks), with the withheld data.
6. [Propose an update](#device-update-proposals) of the system file, and apply it yourself.

The `transmon-calibration` example goes through all steps for a flux-tunable transmon, with generated data.

## Measurement datasets

A dataset is a TOML file and an NPZ file with the numbers beside it:

```toml
# two-tone.toml
format_version = "0.2.0"
id = "two-tone-cooldown-3"
kind = "spectroscopy"
array_file = "two-tone.npz"

[conditions]
drive_power = { value = -30, unit = "dBm" }
readout_frequency = { value = 7.12, unit = "GHz" }
averages = 1000

[provenance]
device = "chip-A"
cooldown = "CD-3"
measured_at = 2026-10-01T12:00:00Z
converter = { name = "lab-to-entanglix", version = "0.2" }

[map]
signal = { key = "signal", unit = "V" }
frequency = { key = "frequency", unit = "GHz" }
bias = { key = "bias", unit = "mA" }
```

**`[map]`** is the measured signal: a real or complex array with shape (bias, frequency). `frequency` and `bias` are its axes, both increasing. For a measurement at one bias, leave `bias` out and give `signal` the shape (frequency,).

**`[points]`** holds peaks that you already found, beside the map or instead of it. All arrays have the same length:

```toml
[points]
centre = { key = "centre", unit = "GHz" }
centre_uncertainty = { key = "centre_sigma", unit = "GHz" }
bias = { key = "point_bias", unit = "mA" }          # and below: optional
linewidth = { key = "hwhm", unit = "GHz" }          # half width at half maximum
amplitude = { key = "amplitude", unit = "V" }
assignment = { key = "label" }                      # such as "0-1"; empty if unknown
```

**`[conditions]`** records what decides which lines appear, such as powers, averages and temperature. A decimal number needs a unit. **`[provenance]`** names the device, the time with its time zone, and the program that converted the data. Add `raw_file_sha256` to be able to check later which laboratory file it came from.

Your agent can write the conversion from your laboratory's format. It should only move numbers: axes, signal and units. Finding peaks belongs to the calibration, where its settings are recorded. Entanglix cannot tell whether a conversion was right.

```sh
entanglix validate-dataset two-tone.toml                      # shape, ranges and digest
entanglix validate-dataset two-tone.toml --raw-file raw.h5    # also compares the laboratory file
```

## Holdout splits

A fit is best tested on data that it never saw. Withhold them before any fit, either as a separate measurement or as a range of the bias:

```sh
entanglix split-dataset two-tone.toml --lower 0.2 --upper 0.5 --holdout holdout.toml --remainder training.toml
```

This writes two new datasets: the range from 0.2 to 0.5, with both ends, and the rest. Use only `training.toml` in the calibration. The parts record where they came from, so the holdout check refuses data that the fit already used. A part cannot be split again.

## The calibrate protocol

This is the input of the example:

```toml
# calibrate.toml
format_version = "0.2.0"
system = "system.toml"
datasets = ["training.toml"]
merge_tolerance = 1e-3

[parameters]                    # what to fit
EJ1 = { scale = 1.0 }
EJ2 = { scale = 1.0 }
Csh = { scale = 10.0 }

[axis_map]                      # coil current to flux
flux = "phi"
offset = { lower = -0.5, upper = 0.5, scale = 0.01 }
period = { lower = 0.5, upper = 2.0, scale = 0.01 }

[family]                        # which transitions may appear
initial = [0, 1]
max_level = 3
photons = [1, 2]

[matching]                      # how peaks are assigned to them
anchor = "0-1"
range_ghz = 0.3
cutoff = 5.0
resolution = 2.0
range_iterations = 20
cutoff_iterations = 20

[extraction]                    # how peaks are found in a map
background_window_ghz = 0.1
threshold = 6.0
min_separation_ghz = 0.01
fit_half_window_ghz = 0.02
linewidth_bounds_ghz = [2e-4, 0.02]
line_shape = "lorentzian"

[conventions]                   # which of several equivalent solutions to report
offset_window = -0.5
exchange = [["EJ1", "EJ2"]]

[refinement.squid_transmon]     # only for the refinement check
retained_levels_step = 2
cutoff_steps = { theta1 = 10 }

[[starts]]
EJ1 = 12.4
EJ2 = 7.7
Csh = 72.0
offset = 0.13
period = 1.03

[[starts]]
EJ1 = 11.6
EJ2 = 8.3
Csh = 68.0
offset = 0.07
period = 0.97
```

```sh
entanglix calibrate calibrate.toml --dry-run
entanglix calibrate calibrate.toml
```

The system and datasets are files beside this one. `system_entry` takes a device from the [catalog](catalog.md#reusing-a-device) instead. There are no default settings: these values suit the example, not every measurement. `timeout_seconds` is optional. The job runs on the CPU and builds the model again at each bias and step, so a fit can take minutes to hours.

### Parameters and bias

**`[parameters]`** names parameters of the system file. Each needs a range there, which bounds the fit:

```toml
EJ1 = { value = 12.4, unit = "GHz", prior = { kind = "uniform", lower = 2.0, upper = 25.0 } }
```

`scale` is the size of a typical change, in the parameter's unit. It sets the optimizer's steps and the unit in which solutions are compared. The parameter must be used in `[model]`, so a model of explicit matrices has nothing to fit.

**`[axis_map]`** converts the bias to flux: `flux = (bias − offset) / period`. `flux` names a system parameter in `Phi0`. The offset and period are fitted too and reported, but they are not device parameters. If no dataset has a bias axis, leave the table out: the system's own flux is used, and may be fitted.

**`[[starts]]`** gives a value for every fitted parameter, with the offset and period. Use several: the search finds only solutions that it can reach from them.

### Transitions

`initial` with `max_level`, or with a list `final`, generates all transitions from these levels to higher ones, for each number of `photons`. They are called `0-1`, or `0-2/2` for two photons, at the frequency (E₂ − E₀)/2. Levels are counted by energy at each bias.

A transition can also be named, for example between product states of a composite:

```toml
[family.lines.readout]
initial = [0, 0]
final = [0, 1]
```

List every transition that can appear. A missing one is reported as unexplained, or worse, is taken for another line nearby.

### Finding and assigning peaks

**With `[extraction]`,** peaks are found in each column of the map, and stored points are not used:

| Setting | Meaning |
|---|---|
| `background_window_ghz` | Width of the running median that is subtracted |
| `threshold` | Height that a peak needs, in units of the column's noise |
| `min_separation_ghz` | Peaks closer than this are reported as an overlap and left out |
| `fit_half_window_ghz` | Half width of the window for each line fit |
| `linewidth_bounds_ghz` | Limits on the half width at half maximum |
| `line_shape` | `"lorentzian"` or `"gaussian"` |

The map needs evenly spaced frequencies. Complex data are first projected on the direction in which the signal varies most. **Without `[extraction]`,** the stored points are used. To be assigned automatically, they need a linewidth, and an amplitude for the anchor.

**Assignment.** If every point has a label, the labels are used, and `[matching]` must be left out. If only some points have one, the calibration is refused. If none has, each column's peaks are matched to the transitions, and the fit and the matching repeat until nothing changes:

1. **Anchor**, optional: the strongest peak of each column is taken to be this line, and only it is fitted. This is an assumption about your measurement, and a fit that succeeds does not prove it.
2. **Range:** all transitions are matched. A peak may be up to `range_ghz` away from its line.
3. **Cutoff:** the same with a limit of `cutoff` uncertainties of the peak.

A peak within `resolution` linewidths of two lines is left out as unresolved. The two iteration settings limit the repeats.

The fit is a least-squares fit within the bounds, each peak weighted by the uncertainty of its centre.

### Equivalent solutions

Two different sets of values can predict the same lines. `exchange` orders a pair of equal junctions, so that the first is not the smaller. `offset_window = -0.5` moves the offset into the range from −0.5 to 0.5 periods. A convention is applied only if the model gives the same lines afterwards. Otherwise the result says that it was not.

Solutions from different starts count as one if they assign the peaks in the same way and differ by less than `merge_tolerance` scales.

## Outcomes

Read the outcome before any value. None is a pass or a fail.

| Outcome | Meaning |
|---|---|
| `solution` | One solution, and the data determine every parameter |
| `several distinct solutions` | More than one, best first. Name the one you mean in every later step |
| `insufficient evidence` | The data do not determine all parameters |
| `anchor initialization failed under the declared search` | No start could fit the anchor line |
| `no fit` | No start gave a solution. Each lists its reason |

## Report

`result.toml` lists for each solution:

- **`values`** and, under `determined`, each parameter's `uncertainty` and `uncertainty_over_prior_width`. A ratio near one means that the data say little more than the range you gave;
- **`undetermined_combinations`**: the directions in which the parameters can change without changing the lines. A parameter in one of them has no uncertainty;
- **`counts`** of assigned, unexplained and unresolved peaks and of missing lines, which were predicted inside the map but not seen. A line can be missing because it is weak;
- **`statistics`**, with `reduced_chi2`. A value far above one means that the model or the peaks' uncertainties are wrong;
- **`bounds_hit`**: parameters that ended at a limit of their range;
- the starts that reached it, and the correlations.

It also lists each start with its status. `artifacts/assignment.toml` holds every peak with its transition.

The uncertainties are local, from a linear approximation at the solution. They hold only if the assignment and the uncertainties of the peaks are right.

## Checks

```sh
entanglix check RUN holdout identifiability --holdout holdout.toml
entanglix check RUN holdout --holdout holdout.toml --expect-coverage 2 0.9
entanglix check RUN refinement --solution 1
```

`--solution` counts from 0 and is needed if there are several.

### Withheld data

`holdout` predicts the withheld peaks at the fitted values, without fitting again. The peaks are found and assigned with the run's own settings, or keep their labels.

The report gives `coverage_over_peaks`: the fraction of all peaks within one and two uncertainties of their prediction. The uncertainty combines the peak's and the fit's. Peaks that were not explained, not resolved or not determined count against it. For a good model and correct uncertainties, expect about 0.68 and 0.95. `coverage_over_scored` counts only the peaks with a prediction.

The check passes or fails only if you declare an expectation: `--expect-coverage 2 0.9` requires 90% of all peaks within two uncertainties.

It is `inapplicable` if the fit had nothing to compare the data with, for example a map after a fit to labelled points. Data that the fit used are refused.

### Identifiability and refinement

- `identifiability` computes the uncertainties and undetermined combinations again, with fixed tolerances, and compares them with the fit's report.
- `refinement` predicts the assigned peaks with more levels and higher cutoffs, and reports the largest change, in GHz and in uncertainties of the peak. It needs a `[refinement.<subsystem>]` table in the calibration, or in a file given with `--refinement`.

Both report values and never pass or fail.

## Device-update proposals

```sh
entanglix propose-device-update RUN --solution 0
entanglix apply-device-update RUN/proposals/1.toml system.toml
```

**A proposal** lists old and new values with their uncertainties, the parameters that it leaves out because the data do not determine them, and the checks that the run had. It changes nothing. The offset and period of the bias stay in the run's result.

**Applying it is [your decision](mcp.md#your-three-commands).** The command writes the new values into your system file and names the proposal as their `source`. Units and ranges stay as they are. The file is written anew, so comments and layout are lost.

It refuses if the system file, or a file it uses, has changed since the calibration, even in a comment. This protects your edits. Calibrate again with the changed file, or restore it. It never changes a run's own copy, and it applies each proposal once. Do not edit the file while the command runs.

A record of the application is written beside the proposal. If the command reports that this record failed, run it again with the same files.

## In an investigation

`entanglix calibrate calibrate.toml --investigation <investigation_id> --base <base_name>` launches within approved [terms](investigations.md). All inputs must equal the approved base: the calibration, the system with its files, and the training data. Nothing can be varied. The withheld data are given with the check and are not part of the base.
