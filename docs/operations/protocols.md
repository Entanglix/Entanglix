# Simulations and sweeps

A simulation file asks for one computation on a [system](system-spec.md): a spectrum, or an evolution in time. A sweep repeats it over a grid. Both run as [jobs](runs.md) that keep their inputs and results.

## A spectrum

This computes the four lowest energies of the `transmon.toml` on the system page:

```toml
# spectrum.toml
format_version = "0.2.0"
system = "transmon.toml"
kind = "spectrum"
levels = 4
```

Launch it with the `simulate` tool, or in a terminal with `entanglix simulate spectrum.toml`. Add `--dry-run` to see the model's dimensions, the engine and the available checks without starting a job.

The energies are in the run's `artifacts/output.npz`, in GHz and in rising order. The 0–1 transition is a difference of two:

```python
import numpy as np

energies = np.load("research_runs/transmon/<run_id>/artifacts/output.npz")["energies_ghz"]
f01 = energies[1] - energies[0]
```

## An evolution

This drives the readout resonator of `readout.toml` for 100 ns, in a rotating frame:

```toml
# drive.toml
format_version = "0.2.0"
system = "readout.toml"
kind = "lindblad"

[parameters]
"q.EJ" = 14.5

[evolution]
initial_state = [0, 0]
times_ns = { start = 0.0, stop = 100.0, count = 101 }
drive_amplitudes_ghz = { readout = 0.002 }

[evolution.observables]
photons = "r.number"
excited = { kind = "population", subsystem = "q", level = 1 }

[evolution.carriers.readout]
frequency_ghz = 7.0

[evolution.frame]
frequencies_ghz = { q = 7.0, r = 7.0 }
rwa = true

[refinement.q]
retained_levels_step = 2
cutoff_steps = { theta1 = 4 }

[refinement.r]
retained_levels_step = 2
```

## Fields

| Field | Meaning |
|---|---|
| `system` or `system_entry` | The system file beside this one, or a [promoted device](catalog.md#reusing-a-device). Exactly one |
| `kind` | `"spectrum"`, `"lindblad"` for density matrices, or `"schrodinger"` for kets |
| `[parameters]` | New values for parameters the system declares, in their declared units; `"q.EJ"` for one in the file of `q` |
| `levels` | For a spectrum: how many of the lowest states to compute |
| `[evolution]` | For dynamics, [below](#dynamics) |
| `[quantities.<name>]`, `[labels]` | What to compute from the result, [below](#quantities) |
| `[needs]` | `device`, `"cpu"` by default or `"cuda"`, and `gradients`, `false` by default |
| `engine` | A specific [engine](#engines). Usually left out |
| `[refinement.<subsystem>]` | How a check enlarges the truncation, [below](#refinement) |
| `segment_tolerance` | The limit of the `segments` check |
| `timeout_seconds` | A limit on the job's running time |

Files that a simulation names must lie beside it.

## Dynamics

`"schrodinger"` needs a ket to start from and a model in which every loss rate is zero.

| Field of `[evolution]` | Meaning |
|---|---|
| `initial_state` | One level per subsystem, such as `[1, 0]`, in tensor order. Or the name of an array, [below](#an-initial-state-from-a-file) |
| `times_ns` | The output times: a list, or `start`, `stop` and `count` with both ends included. They must increase evenly |
| `observables` | Names of operators, or the two forms below. Their expectations are kept at every output time |
| `drive_amplitudes_ghz` | One number per drive, or one per output interval. Entry `i` acts from time `i` until time `i + 1` |
| `carriers`, `frame` | See below |
| `rtol`, `atol`, `max_steps` | Solver limits: `1e-10`, `1e-12` and `100000` by default |

`{ kind = "population", subsystem = "q", level = 1 }` is the population of a kept level. `{ kind = "coherence", subsystem = "q" }` is the complex expectation ρ₀₁ of the subsystem.

`max_steps` limits the solver, not the time a job takes. QuTiP and cuDensityMat apply it to each output interval. dynamiqs applies it to the whole evolution, or to each interval if a drive changes between intervals.

### An initial state from a file

```toml
[evolution]
initial_state = "psi"
array_file = "state.npz"
```

`psi` is an array in that NPZ file, in the kept basis with the subsystems in tensor order. A ket has the shape `(d,)` and norm 1, where `d` is the product of the dimensions. A density matrix has the shape `(d, d)` and trace 1. This prepares the qubit of `readout.toml` in an equal superposition, with an empty resonator:

```python
# state.py
import numpy as np

from entanglix.models import load_system

qubit_levels, resonator_levels = load_system("readout.toml").dimensions
qubit = np.zeros(qubit_levels)
qubit[:2] = 1 / np.sqrt(2)
resonator = np.zeros(resonator_levels)
resonator[0] = 1
np.savez("state.npz", psi=np.kron(qubit, resonator))
```

**The signs of the kept levels are arbitrary.** They can differ between machines, and between the points of a sweep. So the same array can mean |0⟩ − |1⟩ instead of |0⟩ + |1⟩, which is another state, and a drive can affect it differently. No check reports this. Before you compare such results, compare the sign of a matrix element between the two levels, such as ⟨0|`q.charge`|1⟩, from [`load_system`](python.md#load-a-model) with the same parameters.

### Carriers

A drive without a carrier is constant within each interval. With one, its coefficient is `A(t) cos(2π f t + φ)`, where `A` is the amplitude above, `f` is `frequency_ghz` and φ is `phase_rad`, zero by default. The phase runs with absolute time, across intervals too.

### Rotating frames

`[evolution.frame]` removes fast oscillations by a rotating-wave approximation, so that the solver can take longer steps. It is an approximation, and `rwa = true` states that you accept it; there is no exact rotating frame.

- `frequencies_ghz` gives each subsystem its frame frequency. Subsystems left out have zero. A model with one subsystem is named by its system ID, a circuit's groups by their names.
- Each kept level of a circuit or constructor counts as one excitation more than the one below. Explicit matrices need `excitation_numbers`, with one whole number per basis state. For `two-level.toml` that is `excitation_numbers = { two_level = [0, 1] }`, beside `frequencies_ghz = { two_level = 5.0 }`.
- Terms of the Hamiltonian and of each drive that do not rotate in the frame are kept, and all others are removed. The result records what was removed.
- Two frequencies count as equal within `1e-10 GHz`. That is a rounding limit, not a resonance width.
- Every loss operator must change the excitation by a single amount. Others are refused.

The initial state and all results are in the lab basis, whatever the frame.

**Convention.** With the frame `F = Σ f_s N_s`, from the frequencies `f_s` and excitation numbers `N_s`, the solver evolves `ρ_rot = exp(+i 2π F t) ρ_lab exp(−i 2π F t)`, and `F` is subtracted from the Hamiltonian. Half of a carrier is kept on each side: `A exp(−iφ) / 2` on the matrix elements that raise `F` by the carrier frequency, and `A exp(+iφ) / 2` on those that lower it.

No check measures the error of the approximation. To estimate it, run the same evolution without the frame and compare the quantities you report.

## Quantities

A job computes the quantities its file asks for, and no others. A spectrum has these built-in kinds, with all other subsystems in their ground states:

| `kind` | Fields | Value in GHz |
|---|---|---|
| `cross_kerr` | `subsystems = ["a", "b"]` | `E11 − E10 − E01 + E00` |
| `dispersive_shift` | `qubit`, `resonator` | Half of that: χ in χ a†a σz, so exciting the qubit moves the resonator by 2χ |
| `self_kerr` | `subsystem` | `E2 − 2 E1 + E0` |
| `lamb_shift` | `subsystem` | The dressed 0–1 transition minus the bare one |
| `dressed_labels` | | No energy: the label of each computed state, `-1` where it has none |

```toml
# shift.toml
format_version = "0.2.0"
system = "readout.toml"
kind = "spectrum"
levels = 6

[parameters]
"q.EJ" = 15.0

[quantities.chi]
kind = "dispersive_shift"
qubit = "q"
resonator = "r"

[quantities.element]
kind = "python"
file = "quantities.py"
function = "element"

[refinement.q]
retained_levels_step = 2
cutoff_steps = { theta1 = 4 }

[refinement.r]
retained_levels_step = 2
```

### Labels

These quantities need states that carry a product label, such as (1, 0). Only a model with several subsystems has them, and each labelled state must be among the `levels` lowest.

By default, a dressed state gets the label of the product state with which its squared overlap is above 0.5 (`DE`). The smallest overlap behind each value is stored beside it. The other method climbs each subsystem's ladder from the dressed ground state and labels every state, whatever its overlap:

```toml
[labels]
method = "LX"
order = ["q", "r"]
```

`order` lists every subsystem once; the last is climbed first. `LX` needs every state, so `levels` must equal the model's dimension.

### Your own quantity

A Python quantity is a function in a file beside the simulation. This one is a matrix element between dressed states:

```python
# quantities.py
import numpy as np


def element(point):
    ground, excited = point.dressed_index((0, 0)), point.dressed_index((1, 0))
    operator = point.operators["q.charge"]
    return np.vdot(point.vectors[:, excited], operator @ point.vectors[:, ground])
```

It returns a finite number, or an array of the `shape` that the quantity declares, such as `shape = [2, 2]`. The file is frozen alone, so import installed packages only. `point` is read-only and has:

- always `parameters`, `operators` by name, `dimensions` and `subsystem_ids`;
- for a spectrum `energies_ghz`, `vectors` in columns, `bare_energies_ghz`, `dressed_index(label)`, which raises if no state matches, and `bare_label(index)`, which is `None` for a state without a label;
- for dynamics `times_ns`, `states` at every output time, and `expectations`.

If a quantity cannot be computed, the run still completes. The result lists the quantity under `unavailable` with the reason.

## Results

- **`result.toml`** summarizes the observables and holds every real number under `metrics`: final expectations and scalar quantities.
- **`artifacts/output.npz`** holds the arrays: `energies_ghz` for a spectrum, `states` and `times_ns` for dynamics, and expectations and quantities as `observable.<name>` and `quantity.<name>`. `archived_only` lists the values that are only there.
- **`artifacts/observables.png`** plots the observables.

`read_run` shows the summary.

## Engines

### Dynamics engines

Leave `engine` out unless you need a specific one. The first of these that applies decides:

1. for a rerun, the engine of the first run;
2. `engine` in the simulation file;
3. your default for the device, from `ENTANGLIX_ENGINES`, such as `cpu=my-engine,cuda=cudensitymat`, in the environment of the terminal or the MCP server;
4. the built-in rule: QuTiP on CPU, cuDensityMat on CUDA, and dynamiqs for gradients.

If the chosen engine is not installed or cannot do what the file asks, the launch is refused. No other engine takes its place. The run records the engine, its version and who chose it.

### Spectrum engines

Spectra have engines of their own, and your defaults do not apply to them. On CPU there is one, `scipy`. On CUDA, `cudensitymat` is the default for a single spectrum and `jax-filter` for a sweep. The fastest one depends on the couplings, so name the one that fits:

1. For each coupling, take the size of its matrix element between the lowest levels, in GHz.
2. Divide it by the lower transition frequency of the two modes it joins.
3. Use the largest ratio in the model, and over the whole sweep.

| Largest ratio | Single spectrum | Sweep |
|---|---|---|
| Up to about a half | `jax-davidson` | `jax-davidson` |
| Above, up to about a million states | `jax-filter` | `jax-filter` |
| Above, larger models | `cudensitymat` | `jax-filter` |

The table is about speed, not about which results are correct.

| Engine | Good at | Limits |
|---|---|---|
| `jax-davidson` | Weak couplings: often 5 to 20 times faster than `jax-filter`. Needs the least memory | Slow, or no convergence, with strong couplings or levels within about 1 MHz of each other |
| `jax-filter` | Any coupling | Needs the most memory: about 23 million states on a GPU with 96 GB, where the others reach 50 million |
| `cudensitymat` | Single, very large models | Finds at most about a tenth of the states, so it cannot give `LX` labels |

- For up to 128 states, or if `levels` is at least 5% of them, the two JAX engines diagonalize the full matrix, which works up to about 11,580 states. The result's `method` is then `jax-eigh`.
- `scipy` uses a sparse solver for a sparse Hamiltonian with at least 1,000 states and `levels` below 5% of them, and full diagonalization otherwise.
- A circuit with one coordinate is solved when it is built, so its spectrum needs no engine.
- A run, or a point of a sweep, fails if its solver does not converge.

**Nearly equal energies.** The JAX solvers can mix two states, or return one in place of the other, if their energies are extremely close. This was seen up to about `1e-7 GHz` apart. Labels and quantities of those states are then wrong, although the run completes. `jax-filter` may also not converge if `levels` cuts through a large group of such states. `jax-eigh` has neither problem.

There is no limit on the size of a model and no estimate of its memory before a launch. A job that runs out of memory fails and says so.

## GPU setup

The CUDA engines come with the GPU component. It needs a Turing or newer GPU, NVIDIA driver 580 or newer, and about 6 GB of disk:

```sh
entanglix components add gpu
```

A project that existed before keeps computing on CPU. Move it to the GPU, then start a fresh session:

```sh
entanglix setup-project DIR --refresh --device auto
```

With several GPUs, use `--device UUID`. Entanglix checks the device before every CUDA launch. [One job uses a GPU at a time](runs.md#local-gpu-ownership), and requested checks run on CPU.

In a source checkout, `ENTANGLIX_RUNNER_EXTRAS` chooses the packages of the job environment, for example `cuquantum,differentiable-cuda`. Use the same list for every command. If you select a GPU with `CUDA_VISIBLE_DEVICES`, give its UUID: Entanglix reads numbers in the order of `nvidia-smi`, which can differ from CUDA's.

## Sweeps

A sweep names a simulation file as its `base` and varies one or more of its values:

```toml
# sweep.toml
format_version = "0.2.0"
base = "shift.toml"

[[axes]]
id = "EJ"
target = "parameters.q.EJ"
values = [13.0, 14.0, 15.0, 16.0]
```

Launch it with the `sweep` tool or `entanglix sweep sweep.toml`.

### Axes

| Target | Varies |
|---|---|
| `parameters.NAME`, `parameters.q.EJ` | A parameter the system declares. The base's `[parameters]` must set it |
| `evolution.drive_amplitudes_ghz.NAME` | A drive amplitude |
| `evolution.carriers.NAME.frequency_ghz` | A carrier frequency |
| `evolution.frame.frequencies_ghz.SUBSYSTEM` | A frame frequency |

Several axes form a grid, in which the last axis varies fastest. An axis's values must differ from each other. If other targets should move together with an axis, list their values under `[axes.linked_values]`, one for each value of the axis; for example, a carrier and a frame frequency for each `EJ`.

A wrong name, unit or value at any point refuses the whole sweep before it starts.

### What each point keeps

Every point keeps its quantities and expectations. `store` adds to them:

| Base | `store` | Also keeps |
|---|---|---|
| Spectrum | `"quantities"` | Nothing |
| | `"energies"`, the default | The `levels` lowest energies |
| | `"eigenvectors"` | Energies and states |
| Dynamics | `"final"`, the default | The final state |
| | `"all"` | The state at every output time |

Checks can only use what was stored: `segments` needs `"all"`, and `spectral_refinement` needs energies.

### Several points at once

By default, points run one at a time.

**On CPU, `workers = N`** starts N processes. Each holds its own model in memory, and too many can be slower than few, so begin with a small number.

**On CUDA, `batch = N`** solves N points in one call, and `batch = "auto"` chooses N to fill the GPU. Small models gain the most. Dynamics need `engine = "dynamiqs"` in the base for this. `"auto"` gives about:

| Points per batch | 30 states | 150 states | 1,000 states | 10,000 states |
|---|---|---|---|---|
| Density matrices | 1,100 | 44 | 1 | 1 |
| Kets and spectra | 33,000 | 6,700 | 1,000 | 100 |

- `"auto"` estimates from the base. Give a number if it chooses badly, and for a large ket model whose base has a coupling of zero: the other points then need more memory than the base shows.
- A batch ends with its slowest point. If some points may not finish, a lower `max_steps` shortens the wait, as long as the good points can finish within it.
- If a whole batch fails, as when memory runs out, the sweep ends as `failed`. Try a smaller N.

Results agree with one point at a time, within numerical precision.

### Reading a sweep

`result.toml` holds the grid of every real value with its extremes, and links plots. Complex and array values are only in the archive, listed under `archived_only`, with each labelled value's smallest overlap as `overlap.<name>`. While the sweep runs, `read_run` shows its finished points.

- **A failed point** does not stop the sweep. Its cell is empty, and `failed_points` gives its coordinate and error. The run still ends as `completed`, or as `failed` if every point failed, so always read `failed_count`.
- **An unavailable quantity** is not a failed point. Its cell is empty too, the point's other values stand, and `unavailable` gives the reason.

`timeout_seconds` in the sweep file covers all points together; the base's own limit does not apply.

## Checks

No check runs by itself. `read_run` lists the checks that are relevant for a run, and so does `entanglix check` without names in a terminal. `check` with names runs them, as a job of its own on CPU:

```sh
entanglix check research_runs/<system_id>/<run_id> integrity segments
```

Each reports pass, fail, or inapplicable with the reason. There is no verdict on the run as a whole.

| Check | Applies to | What it compares | Limit |
|---|---|---|---|
| `integrity` | Dynamics | Trace, Hermiticity and smallest eigenvalue of each stored density matrix, or the norm of each stored ket. The initial state with the declared one. Stored expectations and metrics with the stored states. In a sweep, each point with the grids | Fixed: `1e-8` for density matrices and the initial state, `1e-6` for the norm of a ket, expectations and metrics |
| `segments` | Dynamics | Short pieces of an evolution with a fresh, tighter solve in the same frame, with more levels and finer tolerances | Trace distance `1e-4`, or `segment_tolerance` |
| `spectral_refinement` | Spectra | The reported excitation energies with those at a larger truncation | `1e-5 GHz` |
| `diagnostics` | Dynamics | Nothing: it reports population in the highest levels, shifts of static energies with the cutoffs, and shifts due to the frame | None |

What they do not show:

- **`integrity`** covers only what was stored. If the run kept the final state, only that is checked. It cannot find an error that the declared and the stored state share.
- **`segments`** covers at most eight pieces of two output intervals each, chosen at the start, the middle, the end and where drives change. Small errors of many pieces can add up, so set a lower limit for a long evolution. It runs on the same CPU engine as the run, or on QuTiP for a GPU or plugin engine, so it does not validate an engine. Levels that swap order under refinement read as a large distance.
- **No check** measures the error over a whole evolution or of a rotating-wave approximation. For that, run a second simulation with the changed frame, levels or cutoffs, and compare the quantities you report.

### Refinement

`segments`, `spectral_refinement` and part of `diagnostics` need to know how to enlarge the model. Declare it for exactly the truncated subsystems, each under its name. A model with one subsystem uses its system ID. Give:

- `retained_levels_step`, at least 1;
- `cutoff_steps`, at least 2 for each cutoff: `{ theta1 = 4 }` for a circuit, `{ cutoff = 4 }` for a constructor, and nothing for an oscillator;
- for a circuit with a hierarchy, `hierarchy_levels_steps` with one step per group instead of `retained_levels_step`. In a composite, the table has the name of the subsystem, as for every other one, also if the circuit's file has another ID.

Explicit matrices cannot be refined. Without a complete declaration the job still runs, and the list of checks says what is missing. `--refinement FILE`, or `refinement` in the `check` tool, supplies or replaces the declaration later.

### Checks of a sweep

| Sweep of | Check | Points covered |
|---|---|---|
| Dynamics | `integrity`, `diagnostics` | Every computed point |
| Dynamics | `segments` | At most eight: the corners of the grid, then points with truncation warnings if `diagnostics` is in the same request |
| Spectra | `spectral_refinement` | The corners of the grid |

If a grid has more than eight corners, `segments` and `spectral_refinement` do not apply. The report lists the points covered and not covered. A passed check says nothing about the others.

## Repeat a run

`rerun` computes the frozen inputs again, as a new run linked to the first, with today's code and on the same engine. A sweep is computed in full; finished points are not reused. The new run needs its own checks.

In a terminal, `rerun` waits and reports whether code and environment match the first run's. The tools and `--detach` return before the job runs, so they do not report it. Compare `env_hash` in the two runs then, and with `detail=True` also `code` and, for GPU runs on a Slurm cluster, `gpu_check.gpu`.

To change something, copy the files, edit them, and launch with the earlier run as parent: `parent_run_ids` in the tools, `--parent-run ID` in a terminal.
