# Documentation

New to Entanglix? The [introduction](introduction.md) follows one study from question to answer. The [README](../README.md) covers installation, a first project and the release notes. The [examples](../examples/README.md) are complete studies and models to start from.

## For users

| Page | What it covers |
|---|---|
| [System specification](operations/system-spec.md) | Describing a device: units, circuits, constructors, matrices, composites, operator names |
| [Simulations and sweeps](operations/protocols.md) | Spectra and dynamics, quantities, engines, sweeps, requested checks |
| [Control](operations/control.md) | Gate optimization, solvers, pulses, checks of a pulse, comparing devices |
| [Calibration](operations/calibration.md) | Fitting spectroscopy, holdout data, proposing a device update |
| [Runs](operations/runs.md) | Launching, waiting, stopping and recovering jobs, what a run records, Slurm clusters, converting files from 0.1.0 |
| [Investigations](operations/investigations.md) | Agreed terms, your decisions, limits, checkpoints, reviews, findings |
| [Catalog](operations/catalog.md) | Staging and promoting designs, and reusing them |
| [Agent sessions](operations/mcp.md) | Project setup, your three commands, runtimes, the research tools |
| [Python interface](operations/python.md) | Loading a model, evolving a state, derivatives, adding your own engine or solver |

## For agents

Project setup gives every project the conduct and links to the skills and reference pages.

- [Research-agent conduct](research-agent.md): how an agent plans, launches, reports and stops, and what it leaves to you.
- [Skills](../skills/): one procedure each for modeling, simulation, sweeps, control, calibration and resource use.

## Reference

- [Harness contract](../HARNESS_CONTRACT.md): the interfaces and guarantees behind the tools.
- Decision records explain why Entanglix works as it does. You do not need them to use it.

| Record | Decision |
|---|---|
| [0001](adr/0001-mandate.md) | Purpose and constraints |
| [0002](adr/0002-system-model-representation.md) | How systems are represented |
| [0003](adr/0003-runs-verification-and-dispatch.md) | Runs, checks on request, and the choice of engine |
| [0004](adr/0004-investigations-and-agent-sessions.md) | Investigations, user decisions and agent sessions |
| [0005](adr/0005-control-problems-and-solvers.md) | Control problems and solvers |
| [0006](adr/0006-device-control-co-design.md) | Designing a device and its control together |
| [0007](adr/0007-calibration-from-spectroscopy.md) | Calibration from spectroscopy |
| [0008](adr/0008-results-catalog.md) | The results catalog |
| [0009](adr/0009-published-formats.md) | Input formats and records |
