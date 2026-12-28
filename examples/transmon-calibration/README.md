# Calibrating a flux-tunable transmon

**Question:** what are the junction energies and the shunt capacitance of a transmon, given its two-tone spectroscopy? The data are generated from known values, so the answer can be compared with the truth.

**Model:** [system.toml](system.toml) has two junctions in a loop with a shunt capacitor, six kept levels, and design values that are a few percent off. `EJ1`, `EJ2` and `Csh` are fitted, together with the offset and period that turn the coil current into flux. The junctions' charging energy is fixed.

**Data:** [generate.py](generate.py) computes the 0-1, 1-2 and two-photon 0-2 lines, and adds a sloped background and noise. [training.toml](training.toml) covers 21 coil currents from −0.25 to 0.38 mA. [holdout.toml](holdout.toml) is a separate measurement at 8 currents from 0.40 to 0.65 mA, where the lines bend most. The fit never reads it.

## Results

The outcome is `solution`: both starts of [calibrate.toml](calibrate.toml) reached it. All 63 peaks were assigned, with a reduced χ² of 1.30.

| Parameter | True | Fitted | Uncertainty | Error / uncertainty |
|---|---:|---:|---:|---:|
| `EJ1` | 12 GHz | 11.9980 GHz | 0.0014 GHz | −1.42 |
| `EJ2` | 8 GHz | 7.9997 GHz | 0.0012 GHz | −0.22 |
| `Csh` | 70 fF | 69.9904 fF | 0.0061 fF | −1.58 |
| offset | 0.1 mA | 0.0999973 mA | 1.3e-6 mA | −2.09 |
| period | 1.0 mA | 1.000022 mA | 3.6e-5 mA | 0.62 |

Twenty-three lines were predicted but not seen: two-photon transitions that the generator does not draw.

| Check | Result |
|---|---|
| `holdout` | All 24 withheld peaks were assigned: 17 within one uncertainty of their prediction, all within two |
| `identifiability` | Agrees with the fit's own report |
| `refinement` | More levels and charge states move no line by more than 2.1e-13 GHz |

The proposal then changes the three device parameters in a copy of the system file.

**What this does not show:**

- **Laboratory data.** The model that fits the data also made them, with a known line shape and even noise.
- **That the anchor is right.** The strongest line is 0-1 by construction. On a real device, check this yourself.
- **One noise sample** says nothing about how often the uncertainties hold.

## Run

The fit takes about 12 minutes on a CPU:

```sh
entanglix validate-dataset transmon-calibration/training.toml
entanglix calibrate transmon-calibration/calibrate.toml
entanglix check <run> holdout identifiability refinement --holdout transmon-calibration/holdout.toml
entanglix propose-device-update <run>
entanglix apply-device-update <run>/proposals/1.toml transmon-calibration/system.toml
```

The last command is [yours](../../docs/operations/mcp.md#your-three-commands), not the agent's.

**In a source checkout,** [calibration.py](calibration.py) does the steps before it in one go, through the commands or through the agent's tools:

```sh
uv run --locked --exact python examples/transmon-calibration/calibration.py run --via cli --runs-root research_runs/calibration-cli --output research_runs/calibration-cli.json
uv run --locked --exact --extra mcp python examples/transmon-calibration/calibration.py run --via mcp --runs-root research_runs/calibration-mcp --output research_runs/calibration-mcp.json
```

After you applied the proposal to a copy, `calibration.py applied --summary FILE --device COPY` adds it to the summary. `generate.py --output DIR` makes the data again.
