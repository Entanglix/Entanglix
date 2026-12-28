# Entanglix

Entanglix is a research tool for superconducting quantum circuits that your own AI agent operates. You describe a device and ask a question. Your agent, such as Claude Code, Codex or Cursor, writes the model and the calculation. Entanglix runs them on a CPU or an NVIDIA GPU, and keeps every run with its inputs, code and program versions, so that you can inspect, check and repeat any result.

New here? The [introduction](docs/introduction.md) follows one study from question to answer, without commands.

## What you can do

- **Model** transmons, fluxoniums, resonators and coupled circuits, and sweep their spectra over flux or a design value.
- **Simulate** driven dynamics with losses, such as [dispersive readout](examples/readout/README.md).
- **Find a gate pulse,** and check it with an independent simulation ([first gate](examples/transmon-control/README.md)).
- **Calibrate** a device model against measured spectroscopy ([calibration](examples/transmon-calibration/README.md)).
- **Compare devices** by the gates they allow ([co-design](examples/transmon-codesign/README.md)), and use a chosen design again ([catalog](examples/catalog/README.md)).

## Install

You need Linux on x86_64 or aarch64 with git, curl, tar, sha256sum and flock, or macOS on Apple Silicon with git. You need no root access and no Python: the installer brings its own.

```sh
curl -fsSL https://raw.githubusercontent.com/Entanglix/Entanglix/v0.1.0/install.sh | bash
```

This installs into `~/.local/share/entanglix/0.1.0` and puts the `entanglix` command into `~/.local/bin`. If that folder is not on your `PATH`, the installer shows the line to add. The CPU engines and the GRAPE pulse solver are included. Two components are optional:

| Command | Adds | Size |
|---|---|---|
| `entanglix components add gpu` | GPU engines, and GRAPE on a GPU. Needs Linux, an NVIDIA GPU of the Turing generation or newer, and driver 580 or newer | About 6 GB |
| `entanglix components add piccolo` | The Piccolo pulse solver with its own Julia | About 3.5 GB |

A newer version installs beside the old one. `entanglix remove VERSION` deletes one that nothing uses.

## Start a project

```sh
entanglix setup-project ~/my-research --runtime claude
cd ~/my-research && claude
```

`--runtime` also takes `codex`, `cursor`, `other`, or a list such as `claude,codex`. Setup connects your agent to Entanglix and puts the reference pages and examples under `reference/`. When the agent asks, trust the project and accept the Entanglix server. [Agent sessions](docs/operations/mcp.md) describes the options and each runtime.

**A first question,** with an answer that you can check by hand:

> Model an ideal LC circuit with 80 fF and 12 nH. What is its transition frequency, and does it agree with 1/(2π√(LC))?

Both should give 5.137 GHz.

**A second one,** with everything stated that the agent would otherwise have to assume:

> Model a flux-tunable transmon: two junctions with EJ = 14 and 6 GHz in a loop, a total charging energy EC = 0.25 GHz, and no offset charge. Sweep the flux from 0 to 0.5 flux quanta in 21 steps, and tell me how far the 0-1 transition tunes.

It should fall from about 6.06 to 3.73 GHz.

**Or let your agent do the setup.** Paste this, then start a fresh session yourself:

> Install Entanglix with `curl -fsSL https://raw.githubusercontent.com/Entanglix/Entanglix/v0.1.0/install.sh | bash`, run `~/.local/bin/entanglix setup-project <project-dir> --runtime <runtime>`, then tell me the launch instruction it prints.

## What stays with you

Your agent runs what you asked for or agreed to. Three commands record decisions that are yours, and you run them yourself:

- `entanglix investigation-decision` starts a study whose terms you approve;
- `entanglix apply-device-update` writes a calibration into your device file;
- `entanglix promote` publishes a design for later use.

Setup tells the agent's runtime to refuse them. This is cooperation and not a security barrier: see [your three commands](docs/operations/mcp.md#your-three-commands).

## Documentation

The [documentation index](docs/README.md) lists the pages for each task, and the [examples](examples/README.md) contain complete studies. The [harness contract](HARNESS_CONTRACT.md) states what Entanglix guarantees. To work from a source checkout, see the [development guide](https://github.com/Entanglix/Entanglix/blob/development/docs/development.md) on the `development` branch.

## Release notes

Before 1.0, a minor version may change input formats and interfaces.

### 0.2.0 (not yet released)

**Upgrading a project.** Install the new version, then run `entanglix setup-project DIR --refresh` and start a fresh session. The refresh stops before any change if you edited a file that setup wrote. Skills, reference pages and examples are now links to the installation instead of copies. Projects that are not refreshed stay on 0.1.0.

**Breaking changes.** Input files from 0.1.0 are refused. Your agent can convert them:

| In 0.1.0 | In 0.2.0 |
|---|---|
| `format_version = 1` | `format_version = "0.2.0"` in every input file |
| `retained_levels` in a circuit with several coordinates | `hierarchy` and `hierarchy_levels`: groups of coordinates that are solved first, with the levels kept in each. A file without them is refused with a proposal |
| `retained_levels_step` for such a circuit | `hierarchy_levels_steps`, with one step for each group |
| `[metrics.<name>]` with `kind = "dispersive_shift"` | `[quantities.<name>]` |
| `[metrics.<name>]` with `kind = "endpoint_real"` | Leave it out. The final value of every observable is reported |
| `[metrics.<name>]` with `kind = "endpoint_coherence"` | A quantity in Python that computes 2\|ρ₀₁\|, as in the readout example's [quantities.py](examples/readout/quantities.py) |
| `engine = "qutip-cpu"` for a spectrum | Leave it out, or use `"scipy"` |
| `segment_tolerances`, and `segment_tolerance` in a metric | One `segment_tolerance` for the simulation. It limits the distance between states, so the old values do not carry over |
| `evidence_metric` and `[expectation]` in a sweep | Removed |
| The check `declared_expectation`, also in an investigation's terms | Removed |
| A sweep keeps every state | It keeps the final state or the energies. `store = "all"` keeps every state, which the `segments` check needs |

- **Dispersive shifts** need care when you compare old and new results. The check `spectral_refinement` now compares only the excitation energies. In 0.1.0 it also compared the shift, so a pass no longer says that the shift has converged. And 0.1.0 refused a shift if a state's squared overlap was below 0.9. Now, by default, any above 0.5 is accepted, and the smallest is stored beside the value.
- **Runs** from 0.1.0 stay readable, and their pulses can start a new solve. They cannot be checked or repeated, and their designs cannot be promoted. See [compatibility](docs/operations/runs.md#versions-and-compatibility).
- **Investigations** that are active continue after you approve a revision with converted inputs.
- **Operators** changed at rounding level, so a new check of an old pulse can report that its problem differs. Check it with 0.1.0.
- **Python:** `load_system` gives QuTiP operators instead of NumPy arrays. Call `.full()` for an array.
- **Engine plugins** get operators and observables as [sums of tensor terms](docs/operations/python.md). `select_engine` no longer takes the evolution request.

**New in research**

- Circuits with several coordinates, also extended ones as in a fluxonium, solved in groups.
- Evolution of pure states without losses, with `kind = "schrodinger"`.
- Quantities by name: dispersive shift, cross-Kerr, self-Kerr, Lamb shift, state labels, or your own function in Python.
- State labels by overlap, or by climbing each subsystem's ladder of levels.
- An offset charge can be a parameter, and `"q.EJ"` changes a parameter inside a subsystem's own file.
- A failed point no longer ends a sweep, and `store` chooses what each point keeps.
- [Your own control solver](docs/operations/control.md#your-own-solver) as a plugin, with an example.

**Performance and GPU**

- Spectra on a GPU, with several solvers to choose from.
- Pure states and gate pulses with GRAPE on a GPU.
- `batch` computes several points of a GPU sweep at once, and `workers` several CPU points.
- GPU simulations with losses prepare and run faster.
- A sweep builds its circuit once, and a launch solves its model once.
- Spectra solve only the levels you ask for, with a sparse solver for large models.
- A sweep that keeps only final states does not hold the others in memory, unless a quantity in Python needs them.

**Installation and running**

- macOS on Apple Silicon, for the CPU engines and both pulse solvers. The test suite runs on Linux; on macOS, installation and the example gates are checked by hand.
- [Jobs on a Slurm cluster](docs/operations/runs.md#jobs-on-a-slurm-cluster), from its login node.
- The GPU component uses CUDA 13, which needs the driver and GPU listed under [Install](#install). It brings all CUDA libraries that it needs.
- Setup for Cursor. In Claude Code, Entanglix's tools no longer ask before each call.
- The agent's own commands no longer see the GPU in Claude Code and Codex. Jobs still do.
- Shorter instructions for the agent: it launches only what you agreed to, and may explore a model in the session, marked as not recorded.
- Rewritten documentation.

### 0.1.0

The first public release: modeling, simulation, sweeps, control, calibration, the catalog and investigations, with one-command installation, project setup, plugins, and the MCP server with its conduct and skills.

## License

Copyright 2026 Lambert Lin. Entanglix is licensed under the [Apache License 2.0](LICENSE).
