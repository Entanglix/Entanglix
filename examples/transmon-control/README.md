# X gate on a transmon

**Question:** which 20 ns pulse performs an X gate on this transmon, within given limits on its amplitude and smoothness?

**Model:** [system.toml](system.toml) is a junction (`EJ = 15 GHz`, `ECJ = 2 GHz`) with a 60 fF shunt, offset charge 0.23 and a charge drive. Three levels are kept, and the 0-1 transition lies at 5.482 GHz. [control.toml](control.toml) drives it at that frequency in two phases, with 20 steps of 1 ns and a target fidelity of 0.999. The model is closed and uses the rotating-wave approximation.

## Results

| Solver | Reported fidelity | Independent replay minus reported | Leakage | Ended |
|---|---:|---:|---:|---|
| `grape` | 0.999615 | 4e-13 | 3e-5 | Converged after 30 iterations, 1.2 s |
| `piccolo` | 0.99999999 | 2e-9 | 5e-9 | At its limit of 100 iterations, 19 s with Julia's start |

Both pulses pass the `replay`, `target` and `constraints` checks. Two lessons:

- `piccolo` reports `converged = false`, and its pulse is still good. The checks decide, not the flag.
- An earlier `grape` start with larger random amplitudes converged at a fidelity of only 0.975. Convergence does not mean that the target was reached.

**What this does not show.** The times do not compare the solvers. Nothing here tests losses, the lab frame or the real device. Three levels are few: in the [co-design example](../transmon-codesign/README.md), pulses found with three levels changed noticeably with five.

## Run

```sh
entanglix control transmon-control/control.toml
entanglix check research_runs/junction_with_shunt/<run_id> replay target constraints
```

[piccolo.toml](piccolo.toml) is the same problem for [Piccolo](../../docs/operations/control.md#piccolo), which needs its component.

## Your own solver

[example-solver](example-solver/) is a small plugin that solves this problem with SciPy. Use it as a template for [your own](../../docs/operations/control.md#your-own-solver):

```sh
entanglix plugins add transmon-control/example-solver
entanglix control transmon-control/example-solver.toml
```
