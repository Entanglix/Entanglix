---
name: control
description: Solve an Entanglix closed-system gate problem, reuse a device or starting pulse, inspect candidates, request checks, or re-solve frozen inputs.
version: 0.2.0
---

# Closed-system control

| Before you | Read |
|---|---|
| Write a control problem | "Input" in `reference/operations/control.md` |
| Choose a solver or the GPU | "Launch and solver selection" in `reference/operations/control.md` |
| Start from an earlier pulse | "Starting pulse" in `reference/operations/control.md` |
| Request a check | "Requested checks" in `reference/operations/control.md` |
| Compare devices | "Co-design comparison" in `reference/operations/control.md` |
| Start from a promoted device | "Reusing a device" in `reference/operations/catalog.md` |

## Write the problem

Ask the user for what the problem needs and they have not said: the gate, its duration, bounds
on the amplitude and its derivatives, the target fidelity and the control frame.

The model has no loss and uses a rotating-wave approximation. The launch lists the dissipators
it leaves out. A good gate in this model does not show that the gate works in the lab frame or
on the device.

- CPU is the default. A GPU solve needs `needs.device = "cuda"` and a solver that supports it.
- A `starting_pulse` replaces `pulse.init` and `pulse.seed`. `grape` accepts one; `piccolo` does
  not. A pulse whose channels, knots, times or bounds do not fit is refused.
- A fallback solver runs only if the named one is not installed.

## Launch and read

Call `control`, then `read_run` with the returned path. In an investigation, name an approved
base and send only the device parameters and seeds it permits in `values`. Another device,
solver or options table needs another approved base.

When the run has ended, read its state, the solver that ran, the fidelity that the solver
reports, and `converged`. A solve that reached its iteration limit can still leave a complete
pulse with `converged = false`.

## Checks

Issue `check` only when the user asked, for this run or as a standing request.

| Check | What it does |
|---|---|
| `replay` | Evolves the pulse independently and compares the fidelity with the solver's |
| `target` | Compares that independent fidelity with the declared target |
| `constraints` | Tests the pulse and its time grid against the bounds |
| `uncertainty`, `uncertainty_refinement` | Evaluate the pulse at the declared samples. They report numbers, not pass or fail |

Read the independent fidelity and the leakage with `read_run(detail=True)`. Leakage does not pass
or fail. Passed checks hold for the control model, not for its approximations.

## Compare devices

1. Screen device candidates with `simulate` or `sweep`.
2. Solve each chosen candidate from the same approved base, with its parameters and seed in
   `values` and the screening runs in `parent_run_ids`.
3. Launch only the seeds and attempts that the evidence requirements name.
4. Record a finding that weighs every checked pulse of each candidate: the spread between seeds,
   the change under refinement, how the solves ended, and how the pulse was chosen.

## Repeat

`rerun` solves the frozen inputs again, with the same starting pulse, and needs its own checks.

## When to stop and ask

- The solve missed its target or a bound: report by how much. Propose another duration, bound or
  seed, and let the user choose. Do not loosen the target.
- The evidence does not decide between devices: report that, and what would decide.
- The user wants to know whether the gate works on the device: say what the model leaves out, and
  propose a simulation with loss or in the lab frame.
