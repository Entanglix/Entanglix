---
name: design-sweep
description: Plan and execute Entanglix static or dynamic parameter sweeps, interpret sampled trends, and choose bounded follow-up experiments.
version: 0.2.0
---

# Sweep and search

| Before you | Read |
|---|---|
| Write a sweep | "Sweeps" and "Axes" in `reference/operations/protocols.md` |
| Compute several points at once | "Several points at once" in `reference/operations/protocols.md` |
| Request a check | "Checks of a sweep" in `reference/operations/protocols.md` |
| Start from a promoted device | "Reusing a device" in `reference/operations/catalog.md` |

## Plan the grid

1. Start from a simulation file that validates, and that requests only the quantities the
   question needs.
2. Give each axis distinct values of a parameter, a drive amplitude, or a carrier or frame
   frequency. If the agreed terms pair a carrier with a frame, keep the pair.
3. Choose a grid that resolves the effect. Tell the user the number of points and what each
   costs, if that is known.
4. Choose what each point keeps with `store`. Checks cover only that: `segments` needs
   `store = "all"`, so propose it when the user wants that check, and state its size.

A sweep runs one point at a time, unless you ask for more:

- **On CPU,** `workers = N` uses N processes. Each needs its own memory, so propose a modest
  number and let the user choose.
- **On CUDA,** `batch = "auto"` or `batch = N` solves many points in one call. This helps most
  for small models. Dynamics then need `engine = "dynamiqs"`, which the user must agree to.

## Launch and read

Call `sweep`, then `read_run` with the returned path. In an investigation, name an approved base
and never edit it to get past a refusal.

- A `completed` sweep can have failed points, whose grid entries are empty. Always report
  `failed_count` with the state.
- Report `unavailable` quantities with their reasons.
- Report the smallest overlap behind a labelled value. Near one half, the label is ambiguous.
- Complex and array values are in the archive, and `archived_only` names them.

## Checks

Issue `check` only when the user asked, for this run or as a standing request. `integrity` and
`diagnostics` cover every computed point of a sweep of dynamics. `segments` and
`spectral_refinement` cover at most eight: the corners first, then points with truncation
warnings if `diagnostics` is in the same request. Name the points that were covered. A sampled
check says nothing about the others.

## Choose the next step

Let the numbers locate the interesting points, and use your own reasoning for constraints,
uncertainty and meaning. Use `simulate` for one follow-up point.

A narrower bracket shows where the computed curve crosses a value. It does not show that the
model, frame or truncation is accurate enough there. Record brackets and differences with their
source runs.

`rerun` computes the whole grid again; it does not continue it.

## When to stop and ask

- The effect is smaller than the supported precision, or the crossing lies outside the agreed
  range: report that and propose a decision. Do not extend the range or weaken the evidence.
- Points failed: report how many and the first reason. Look into them when the user asks.
- A due checkpoint: judge first whether another sample can answer the question.
