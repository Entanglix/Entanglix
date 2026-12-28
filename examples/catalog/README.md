# Using a promoted device and pulse again

**Question:** does a device from the catalog give the same model and gate as the run it came from?

**Source:** the 60 fF candidate of the [co-design example](../transmon-codesign/README.md). It was staged, and the user promoted it. It was chosen to show reuse. The co-design study did not decide between 60 and 90 fF.

## Results

**A new sweep of the entry's device** changes `EJ` and keeps the promoted `Csh = 60 fF`. At the nominal `EJ`, it gives the 5.482 GHz of the original study:

| `EJ` | f01 |
|---|---|
| 14.5 GHz | 5.384683 GHz |
| 15.0 GHz | 5.482066 GHz |
| 15.5 GHz | 5.577826 GHz |

**A new solve of the same gate, starting from the entry's pulse,** ends after one iteration with the pulse unchanged. An independent replay gives a fidelity of 0.99999999. Over the nine declared samples, the lowest fidelity is 0.99999985, as in the source.

Both new runs name the entry and its source run.

**What this does not show.** The new runs have their own checks, and the checks of the source do not count for them. Promotion adds no check. All limits of the co-design model hold here too.

## Run

The single steps, for any completed control run:

```sh
entanglix register-result <control run> --design device_and_pulse --claim "Best 60 fF candidate"
entanglix read-entry <staged_id>
entanglix promote <staged_id>
```

The last command is [yours](../../docs/operations/mcp.md#your-three-commands). Then name the entry as [`system_entry`](../../docs/operations/catalog.md#reusing-a-device) in a sweep, and as the [starting pulse](../../docs/operations/control.md#starting-pulse) of a control file.

**In a source checkout,** [reuse.py](reuse.py) stages a run of the co-design script, and after your promotion does the sweep, the solve and its checks:

```sh
uv run --locked --exact python examples/catalog/reuse.py stage --via cli --source research_runs/codesign-cli/junction_with_shunt/<run_id>
uv run --locked --exact python examples/catalog/reuse.py reuse --via cli --entry <entry_id> --runs-root research_runs/codesign-cli --workspace research_runs/catalog-cli-inputs --output research_runs/catalog-cli.json
```

`--via mcp`, with `--extra mcp` for `uv run`, does the same through the agent's tools.
