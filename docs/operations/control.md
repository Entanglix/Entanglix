# Control

A `control` job looks for a pulse that performs a gate. You declare the device, the gate, the pulse's length and its limits. A solver returns a pulse with the fidelity it reached, and requested checks test the pulse independently.

The problem is always closed and in a rotating frame: losses are removed, and the rotating-wave approximation is made. A good fidelity here says nothing yet about losses, counter-rotating terms or the real device.

## A first gate

The [transmon](system-spec.md) needs a drive. Add one at the end of `transmon.toml`:

```toml
[[drives]]
id = "charge_drive"
factors = ["charge"]
```

An X gate in 24 ns, with one resonant drive in two phases:

```toml
# x-gate.toml
format_version = "0.2.0"
system = "transmon.toml"

[frame]
transitions = { transmon = [0, 1] }    # rotate at the computed 0-1 frequency
rwa = true

[[channels]]
id = "x"
drive = "charge_drive"
follows = "transmon"                   # carrier at the frame's frequency

[[channels]]
id = "y"
drive = "charge_drive"
follows = "transmon"
phase_rad = 1.5707963267948966

[goal]
kind = "unitary"
gate = "X"
subspace = [[1, 2]]                    # the two lowest levels, counted from one

[pulse]
kind = "zero_order"
T = 24.0                               # ns
init = "random"
seed = 7

[problem]
template = "SmoothPulseProblem"
N = 25                                 # 24 steps of 1 ns
final_fidelity = 0.999

[rabi_bounds]                          # limits on the pulse
subsystem = "transmon"
amplitude_ghz = 0.06
du_ghz_per_ns = 0.1
ddu_ghz_per_ns2 = 0.1

[solver]
backend = "grape"
options = { max_iter = 200, tol = 1e-8 }
```

```sh
entanglix control x-gate.toml --dry-run
entanglix control x-gate.toml
entanglix check research_runs/transmon/<run_id> replay target constraints
```

The dry run shows the computed frequencies and limits before anything is solved. The transmon keeps eight levels, so the solver sees population that leaves the two lowest ones, and the fidelity counts it as an error.

A solver can stop in a poor local optimum and still report that it converged. If the target is missed, try a few seeds, a longer pulse or looser limits.

## Input

| Table | Content |
|---|---|
| `system` or `system_entry` | A system file beside this one, or a device from the [catalog](catalog.md#reusing-a-device) |
| `[parameters]` | Replaces values of the system's parameters for this run, such as `EJ = 14.0` |
| `[frame]` | The rotating frame, with `rwa = true` |
| `[[channels]]` | One entry for each controlled drive |
| `[goal]` | The gate and the levels it acts on |
| `[pulse]` | `kind = "zero_order"`, the length `T` in ns, and the start: `init` as `default`, `random` or `zeros`, with a `seed` |
| `[starting_pulse]` | Starts from [an earlier pulse](#starting-pulse) instead |
| `[problem]` | The number of knots `N`, limits, weights and the target fidelity |
| `[rabi_bounds]` | Limits stated as Rabi rates |
| `[solver]` | The [solver](#launch-and-solver-selection), an optional `fallback`, and its `options` |
| `[needs]` | `device = "cuda"` for a GPU. The default is `cpu` |
| `[evaluation]` | Conditions for the [uncertainty check](#uncertainty) |
| `timeout_seconds` | Optional limit on the run's time |

**Frame.** `transitions = { transmon = [0, 1] }` takes the frequency from the model, between two levels counted from zero. It follows the model when a parameter changes. It works for circuits and named subsystems. For explicit matrices, give `frequencies_ghz`, and `excitation_numbers` as in a [simulation](protocols.md#rotating-frames).

**Channels.** Each has its own `id`, a `drive` of the system, a phase in radians, and a carrier: `follows = "<subsystem>"`, or `frequency_ghz`. Two channels on one drive with phases 0 and π/2 give full control of the pulse's phase. An amplitude u, in GHz, means the term u(t) cos(2πft + φ) D in the Hamiltonian, so a transition with matrix element m = |⟨lower|D|upper⟩| is driven at Rabi rate u·m. If the rotating-wave approximation removes a channel's drive completely, the launch is refused.

**Goal.** `gate` is `I`, `X`, `Y`, `Z` or `H`. Any other gate is a unitary `matrix`, with a complex entry written as `[real, imaginary]`. `subspace` lists the basis states that the gate acts on, in the matrix's order, **counted from one**. In a composite, the last subsystem runs fastest: with two transmons of 4 levels each, the states 00, 01, 10 and 11 are `[[1, 2, 5, 6]]`. The gate is defined in the rotating frame, at the end of the pulse.

**Limits.** State them in one of two ways:

- `[rabi_bounds]`, for one transition of the frame: `amplitude_ghz`, `du_ghz_per_ns` and `ddu_ghz_per_ns2`. Entanglix divides them by the matrix element. Devices with different matrix elements then get the same limit on their Rabi rate. The channels must drive that subsystem alone.
- `amplitude_bound_ghz` for each channel, with `du_bound` and `ddu_bound` in `[problem]`, for the amplitudes themselves.

`du` and `ddu` are the first and second differences between knots, divided by the step and its square. They keep the pulse smooth. Every channel needs an amplitude limit. The other two are optional.

**Problem.** `template` is always `"SmoothPulseProblem"`. A pulse has `N` knots and `N - 1` equal steps, so the step is `T / (N - 1)`. The length is fixed. `final_fidelity` is the target that the `target` check uses. The weights `Q`, `R`, `R_u`, `R_du` and `R_ddu` are for solvers that use them: `piccolo` does, `grape` lists them as ignored.

### Starting pulse

To continue from an existing pulse, leave out `init` and `seed` and name one source:

```toml
[starting_pulse]
run = "transmon/<run_id>"       # a completed control run
# entry = "<entry_id>"          # or a catalog entry that holds a pulse
# file = "pulse.npz"            # or a file beside this one
```

The file holds `kind = "zero_order"`, `times_ns`, `amplitudes_ghz` with one row for each channel, and `channels` with their names in that order.

The pulse must fit the problem: the same channels, number of knots and step, and within the limits. Otherwise the launch is refused. A pulse is never cut or resampled. `grape` supports this and `piccolo` does not. `grape` also needs the first and last amplitudes to be zero.

## Launch and solver selection

| Solver | Method | Needs |
|---|---|---|
| `grape` | Exact propagation of each step, gradients from JAX, and SciPy's SLSQP optimizer. It maximizes the fidelity alone | Nothing more. On a GPU, the [GPU component](protocols.md#gpu-setup) |
| `piccolo` | [Piccolo](#piccolo), trajectory optimization in Julia, with weights for smoothness. CPU only | The `piccolo` component, about 3.5 GB |
| Your own | [A plugin](#your-own-solver) | The plugin |

`options` takes `max_iter` and `tol`. Without them, `grape` uses 100 iterations and `1e-6`, and `piccolo` 500 and `1e-8`. A `fallback` runs only if the named solver is not installed, and the result names the solver that ran. `list_capabilities` shows what is installed.

`grape` starts from random amplitudes within 10% of the limits. The seed is recorded, so a run can be repeated. It keeps the first and last amplitudes at zero.

A control job behaves like any other: see [Runs](runs.md) for waiting, stopping and recovery. Set the solver, its options and the device in the input file, not at launch.

### Piccolo

```sh
entanglix components add piccolo
```

This installs its own Julia, which does not touch yours. In a source checkout, install Julia 1.13 yourself and prepare the project once:

```sh
julia --startup-file=no --project=src/entanglix/solvers/julia -e 'using Pkg; Pkg.instantiate()'
```

Read its results with three things in mind:

- `converged = true` means only that it stopped before the iteration limit. It does not pass on why it stopped.
- Its objective includes the smoothness weights and is not an infidelity. Use the reported fidelity.
- It limits the second difference to 1 GHz/ns² if you give no limit. It starts from zero unless `init = "random"`, with seed 0 if you name none.

## The result

`result.toml` gives:

- `metrics.solver_reported_fidelity`, the solver's own claim;
- `objective`, what the solver minimized. For `grape` it is one minus the fidelity;
- `termination`, with `converged`, the solver's message and the iterations. A run that hit its iteration limit is `completed` with `converged = false`, and its pulse can still be good;
- the solver that ran, its version, and the inputs it ignored.

The fidelity is the average gate fidelity on the declared levels, with leakage counted as an error:

```text
F = (Tr(M†M) + |Tr(V†M)|²) / (d (d + 1))
```

Here V is the gate, M the evolution restricted to the d declared levels.

**The pulse** is `artifacts/pulse.npz`, with `times_ns` and `amplitudes_ghz` (channels × knots). Each amplitude holds from its knot to the next one. The last knot ends the pulse and drives nothing.

`artifacts/solver-trace.toml` holds the solver's progress, and `spec/control.toml` the numbers that were used, including the computed frequencies and limits.

## Requested checks

```sh
entanglix check RUN replay target constraints
```

Without names, `check RUN` lists the checks and starts nothing. Named checks run together as one CPU job. They use only the recorded inputs and the pulse, not the solver.

| Check | Question | Limit |
|---|---|---|
| `replay` | Does an independent evolution with QuTiP give the fidelity that the solver reported? Also shows the leakage | Agreement within `1e-7` |
| `target` | Does that independent fidelity reach `final_fidelity`? | The declared target |
| `constraints` | Does the pulse keep its amplitude, difference and time limits? | Slack of `1e-7` in each limit's unit |
| `uncertainty` | How good is the pulse if the device differs a little? | None, it reports values |
| `uncertainty_refinement` | Do those values change with more levels? | None, it reports values |

A pulse can pass `replay` and fail `target`: then the solver was honest and the pulse not good enough. `target` is `inapplicable` without a declared target, and `replay` without a fidelity from the solver.

`replay` solves the same model as the solver. It does not test the rotating-wave approximation or the levels you kept. For that, run a [simulation](protocols.md#an-evolution) in the lab frame, or repeat the solve with more levels.

### Uncertainty

Declare the deviations in the control file, before the solve:

```toml
[evaluation]
quantities = { "parameters.EJ" = "calibrated", "model.offset_charges.1" = "drifting" }
samples = [
    { "parameters.EJ" = 14.985 },
    { "parameters.EJ" = 15.015, "model.offset_charges.1" = 0.25 },
]

[evaluation.refinement.transmon]       # for uncertainty_refinement
retained_levels_step = 2
cutoff_steps = { theta1 = 10 }
```

- **`calibrated`** means that you would notice the change and retune: the drive frequency follows the changed transition.
- **`drifting`** means that you would not: the drive frequency stays.
- **Samples** give absolute values. What a sample leaves out keeps the run's value.

The same pulse is evaluated at each sample, without a new solve. The check reports the fidelity and leakage of each and the lowest fidelity among them. It describes only these samples, for constant deviations and not for noise in time. A sample whose states overlap the original ones by less than 0.7 is listed as ambiguous.

This check supports a single circuit with one periodic coordinate, such as a transmon. For other models it is `inapplicable`. With `calibrated` quantities, every channel must use `follows`.

## In an investigation

A control file can be an approved base. A launch may then vary `parameters.<name>` and `pulse.seed`, if the terms allow it and the file declares them:

```sh
entanglix control x-gate.toml --investigation <investigation_id> --base <base_name> --vary pulse.seed=2
```

Anything else, also another solver or other options, needs a base of its own. See [Investigations](investigations.md).

## Co-design comparison

To compare devices by the gates they allow:

1. Screen candidates with a [simulation or sweep](protocols.md).
2. Solve the chosen ones from one control file, varying `parameters.<name>`, with the same seeds for each. Link the screening runs with `parent_run_ids`.
3. Check every pulse, and evaluate it under the same declared conditions.
4. Record the comparison as a [finding](investigations.md#findings) that names its runs and checks.

State the number of seeds for each candidate in the investigation's evidence plan. Entanglix does not add seeds or solves by itself.

**What a comparison can say:**

- A checked pulse shows that its device reaches at least that fidelity, within the declared model. It never shows the best that a device can do, because a search is finite.
- So compare the best checked pulse known for each device, also from other solvers and seeds, if it keeps the same limits and conditions. Say how you chose it.
- The spread between seeds is evidence, not an error bar. A small spread can mean that every start found the same poor solution. Do not mix spreads of different solvers, which minimize different things.
- Say which runs hit their iteration limit.
- Equal limits on the Rabi rate do not mean equal voltage or power at the device.
- An order found for one pulse length, one set of limits and one truncation can change for another. Say what you did not test.
- If the evidence does not decide, report the comparison as unresolved.

## Your own solver

A solver that Entanglix does not ship, also a private one, is added as a [plugin](python.md#add-your-own-engine-or-solver). The plugin is a small Python package with an adapter: a class that reads the problem file, calls your solver and returns the pulse. The solver itself is a dependency of the adapter.

```toml
[project]
name = "my-solver"
version = "0.1.0"
dependencies = ["numpy", "scipy"]

[project.entry-points."entanglix.solvers"]
my-solver = "my_solver:Backend"

[build-system]
requires = ["uv_build>=0.12,<0.13"]
build-backend = "uv_build"
```

With its code in `src/my_solver/__init__.py`:

```python
import tomllib

from entanglix.solvers import Pulse, Solution


class Backend:
    def capabilities(self):
        return {
            "gradients": True,
            "constraints": ["amplitude", "du", "ddu"],
            "gpu": False,
            "problem_kinds": ["unitary"],
        }

    def solve(self, problem_spec, options):
        problem = tomllib.loads(problem_spec.read_text())
        ...  # build your solver's input from the problem, and solve
        return Solution(
            Pulse(times_ns, amplitudes_ghz),
            objective,
            {"converged": True},  # termination
            {},  # trace
            solver_reported_fidelity=fidelity,
        )
```

The [example-solver](../../examples/transmon-control/example-solver/src/example_solver/__init__.py) of the `transmon-control` example is a complete one to start from:

```sh
entanglix plugins add transmon-control/example-solver
entanglix control transmon-control/example-solver.toml
```

**The problem file** is `spec/problem.toml` of the run, in amicode's ProblemSpec format. Its matrices are in rad/ns and define

```text
i dU/dt = (H_drift + Σ_j u_j(t) H_drives[j]) U
```

with u in GHz and t in ns. The factor 2π, the carrier phases and the rotating-wave factor 1/2 are already in the matrices, so do not add them again. Complex entries are `[real, imaginary]`, rows first. A constant energy was subtracted from the drift, which changes only the global phase. The solver's options come separately, as `options`. `entanglix.protocols.control.Goal` turns the goal table into a matrix.

**What the adapter states and may add:**

- `capabilities()` lists the limits it keeps. A problem with `du_bound` is refused for a solver that does not list `du`.
- `"gpu": True` for GPU jobs. The job sets `CUDA_VISIBLE_DEVICES`.
- `"initial_pulse": True` for [starting pulses](#starting-pulse). `solve` and `validate` then get an `initial_pulse` keyword when one is declared. Start from exactly these amplitudes, or refuse them in `validate`.
- `validate(problem_spec, options)`, optional, gets the parsed problem. It can refuse a problem before a run exists, and can return versions to record. `entanglix.solvers.validate_problem` does the usual checks.

**Where the solver runs.** A Python library runs in the job itself, and must accept the package versions that Entanglix pins. Any other program, such as one in Julia, a licensed binary, or Python with other versions, runs as its own process that the adapter starts:

- Entanglix does not install it. Check in `validate` that it is there, and return its version.
- Do not start it in a new session, so that stopping the run also stops it.
- To keep its output files, name them in the trace under `native_artifacts`, with paths relative to the run's folder.

[`piccolo.py`](../../src/entanglix/solvers/piccolo.py) works this way.

**Dependencies that are not on PyPI** must be named by their location. A bare name would be looked up on PyPI, which discloses it and may install an unrelated package:

```toml
dependencies = [
    "my-library @ file:///home/me/my-library",
    "their-library @ file:///home/me/wheels/their_library-1.0-py3-none-any.whl",
]
```

After a change to the adapter or such a folder, run `plugins add` again.
