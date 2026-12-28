# Choosing a transmon by the gates it allows

**Question:** which shunt capacitance `Csh` between 10 and 90 fF gives the best 6 ns X gate, if the device also differs a little from its design?

**Model:** the [first gate's transmon](../transmon-control/README.md) with five kept levels. [control.toml](control.toml) sets the gate, with limits on the Rabi rate that are the same for every capacitance.

**What is compared:** the worst fidelity of a pulse over nine samples, namely offset charges 0, 0.25 and 0.5 with `EJ` 0.1% lower, equal and higher. The drive frequency is retuned for a changed `EJ`, but not for the offset charge. A candidate counts with its best pulse that passes `replay` and `constraints`.

**Search:** fixed before the start, as the terms of an [investigation](../../docs/operations/investigations.md). Solve 10, 30 and 60 fF, each with three seeds. Then go to the end of the range if the best candidate is the outermost, and otherwise halfway to its better neighbour. Stop when the two best differ by less than their spread between seeds, or after five candidates.

## Results

| `Csh` | f01 | Anharmonicity | Worst fidelity of the best pulse | Spread between seeds | Change with more levels |
|---|---|---|---|---|---|
| 10 fF | 9.76 GHz | −1.44 GHz | 0.92249 | 4.9e-3 | 1e-11 |
| 30 fF | 7.13 GHz | −0.59 GHz | 0.999927 | 6.5e-5 | 7e-10 |
| 60 fF | 5.48 GHz | −0.32 GHz | 0.99999985 | 2.9e-7 | 1.2e-8 |
| 90 fF | 4.63 GHz | −0.22 GHz | 0.99999989 | 2.2e-7 | 1.3e-7 |

**Answer:** 60 and 90 fF are clearly better than 10 and 30 fF, and their order is unresolved. They differ by 3e-8, less than the spread between seeds, and with more levels their order reverses. More seeds or another solver could decide, which the terms did not include.

The study used 25 jobs and about 32 seconds of computing.

**What this does not show:**

- **The best that a device can do.** Each value comes from the pulses that were found, and nothing between the four capacitances was solved.
- **A general rule.** In trials with 10 and 20 ns pulses, the order of the leading candidates was different.
- **Losses, noise in time, flux noise, crosstalk, fabrication spread** of the capacitance, and effects beyond the rotating-wave approximation are not in the model.
- **Equal voltage or power.** The limits are equal for the Rabi rate only.

Keeping enough levels matters here: the worst fidelity of pulses found with three levels changed by up to 0.074 when evaluated with five.

## Run

The single steps, also in an installation:

```sh
entanglix sweep transmon-codesign/screen.toml
entanglix control transmon-codesign/control.toml --parent-run <sweep run ID>
entanglix check <control run> replay constraints uncertainty uncertainty_refinement
```

For another capacitance or seed outside an investigation, change `Csh` and `seed` in `control.toml`.

**In a source checkout,** [codesign.py](codesign.py) writes the terms, waits for you to start the investigation, and follows the search above:

```sh
uv run --locked --exact python examples/transmon-codesign/codesign.py draft --via cli --runs-root research_runs/codesign-cli
uv run --locked --exact entanglix investigation-decision <investigation path> start --revision 1
uv run --locked --exact python examples/transmon-codesign/codesign.py run --via cli --runs-root research_runs/codesign-cli --investigation <investigation path> --output research_runs/codesign-cli.json
```

`--via mcp`, with `--extra mcp` for `uv run`, does the same through the agent's tools.
