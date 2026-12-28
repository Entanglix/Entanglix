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
curl -fsSL https://raw.githubusercontent.com/Entanglix/Entanglix/v0.2.0/install.sh | bash
```

This installs into `~/.local/share/entanglix/0.2.0` and puts the `entanglix` command into `~/.local/bin`. If that folder is not on your `PATH`, the installer shows the line to add. The CPU engines and the GRAPE pulse solver are included. Two components are optional:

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

> Install Entanglix with `curl -fsSL https://raw.githubusercontent.com/Entanglix/Entanglix/v0.2.0/install.sh | bash`, run `~/.local/bin/entanglix setup-project <project-dir> --runtime <runtime>`, then tell me the launch instruction it prints.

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

### 0.2.0: larger circuits, parallel sweeps and spectra on a GPU

#### Models and quantities

- **[Hierarchical circuit models](docs/operations/system-spec.md#circuits-with-several-nodes).** In a circuit with several nodes, you choose groups of coordinates that are solved first and then coupled. Each group is a subsystem, with its own drives, rotating frame and quantities. These circuits can now have extended coordinates, as in a fluxonium.
- **Operators as sums of tensor products.** A model keeps the small matrices of its subsystems, and forms a full matrix only when an engine needs it.
- **[Quantities](docs/operations/protocols.md#quantities) by name:** dispersive shift, self-Kerr, cross-Kerr, Lamb shift, or your own function in Python.
- **[State labels](docs/operations/protocols.md#labels)** by overlap, or by climbing each subsystem's ladder of levels.
- **More parameters to sweep:** offset charges, and values inside a subsystem's own file, such as `"q.EJ"`.

#### Engines and sweeps

| | CPU | NVIDIA GPU |
|---|---|---|
| [Spectra](docs/operations/protocols.md#spectrum-engines) | New: a sparse solver for large models | New: three solvers for different coupling strengths and model sizes |
| Closed-system dynamics | New | New |
| Open-system dynamics | As before | Rebuilt cuDensityMat engine, much faster |
| [Parameter sweeps](docs/operations/protocols.md#several-points-at-once) | New: parallelization with `workers` | New: batches of points with `batch`, for spectra and dynamics |
| Gate pulses with GRAPE | As before | New |

- **[You choose what a sweep stores](docs/operations/protocols.md#what-each-point-keeps)** with `store`: quantities, energies or eigenvectors of a spectrum, and the final state or every state of an evolution. Storing less saves disk space, and usually memory.
- **A sweep continues when a point fails,** and records the reason.
- **[Your own control solver](docs/operations/control.md#your-own-solver)** can now request a GPU. A new example, which runs on the CPU, shows how to attach a solver.

#### Where you can run

- **macOS on Apple Silicon,** for the CPU engines and both pulse solvers. The test suite runs on Linux; on macOS, installation and the example gates are checked by hand.
- **[Slurm clusters](docs/operations/runs.md#jobs-on-a-slurm-cluster),** with CPU and GPU jobs sent from the login node.
- **Cursor,** beside Claude Code and Codex.

#### Working with your agent

- The agent launches only what you agreed to. It can explore a model with you in the session first, marked as not recorded.
- Claude Code no longer asks before each call of an Entanglix tool.
- In Claude Code and Codex, the agent's own commands no longer see the GPU. Jobs still do.
- Every project has the reference pages and the examples at hand, as links to the installation.
- An [introduction](docs/introduction.md) follows one study from question to answer.

#### Upgrading from 0.1.0

1. Install 0.2.0. Add your components and plugins again, because each version has its own. The GPU component now needs a GPU of the Turing generation or newer, and driver 580 or newer.
2. Run `entanglix setup-project DIR --refresh` for each project, and start a fresh session. The refresh stops before any change if you edited a file that setup wrote. A project that is not refreshed stays on 0.1.0.
3. Let your agent convert your input files with [this table](docs/operations/runs.md#converting-files-from-010). Files from 0.1.0 are refused, but earlier runs stay readable.

### 0.1.0

The first public release: modeling, simulation, sweeps, control, calibration, the catalog and investigations, with one-command installation, project setup, plugins, and the MCP server with its conduct and skills.

## License

Copyright 2026 Lambert Lin. Entanglix is licensed under the [Apache License 2.0](LICENSE).
