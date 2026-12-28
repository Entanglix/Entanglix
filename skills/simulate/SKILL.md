---
name: simulate
description: Run and inspect one Entanglix spectrum or dynamics computation, request relevant checks, or replay frozen inputs.
version: 0.2.0
---

# One computation

| Before you | Read |
|---|---|
| Write a spectrum | "A spectrum" and "Fields" in `reference/operations/protocols.md` |
| Write an evolution | "An evolution", "Dynamics" and "Rotating frames" in `reference/operations/protocols.md` |
| Ask for a shift, a population or your own function | "Quantities" in `reference/operations/protocols.md` |
| Choose an engine for a spectrum on CUDA | "Spectrum engines" in `reference/operations/protocols.md` |
| Request a check | "Checks" in `reference/operations/protocols.md` |

## Write the file

1. Name the quantity the user wants, and choose the computation that gives it: a spectrum, or the evolution of a density matrix or a ket. A ket needs a model without loss.
2. For a spectrum, ask for the lowest `levels` that the quantity needs. High levels need larger truncations.
3. For an evolution, declare the initial state, output times, drives and frame: lab, or a rotating-wave approximation. Choose the approximation because it holds, not for speed.
4. Declare a refinement if the user may want a convergence check.
5. Set `needs.device = "cuda"` only when the user wants the GPU.

## Launch and read

Call `validate_system`, then `simulate`, then `read_run` with the returned path. In an investigation, name an approved base and send only the `values` its terms allow.

When the run has ended, read its state, engine, metrics, `unavailable` quantities and the list of available checks.

## Checks

Issue `check` only when the user asked, for this run or as a standing request. Tell the user what each one shows:

| Check | For | What it shows | What it does not show |
|---|---|---|---|
| `integrity` | Dynamics | Each stored state has the right trace or norm and no negative populations, the first is the declared initial state, and stored expectations and metrics match the states. If only the final state was stored, it covers only that | That the model or the solver is right |
| `segments` | Dynamics | Short pieces of the evolution agree with a solve that has more levels and tighter tolerances, in the same frame. Needs every state stored | Accuracy of the whole evolution, or of the rotating-wave approximation |
| `diagnostics` | Dynamics | Population in the highest levels, and shifts of energies, as numbers | Pass or fail |
| `spectral_refinement` | Spectra | The reported excitation energies stay within `1e-5 GHz` with a larger truncation | Convergence of states, couplings, shifts or other quantities |

To test a frame, a truncation or a derived quantity, propose a second simulation with that change and compare the values.

## Repeat

`rerun` computes the frozen inputs again, with today's code and environment. To see whether they match the first run's, compare `env_hash` in the two runs, and with `detail=True` also `code` and, for GPU runs on a Slurm cluster, `gpu_check.gpu`. The new run needs its own checks. A check run cannot be rerun: request the check again on the original run.

## When to stop and ask

- The launch is refused: report the reason and correct the file. Do not switch the engine, device or model to get past it.
- The run failed: report the end of its log and the likely cause before trying again.
- A check fails: report the difference and its limit. Propose a larger truncation, a shorter interval or another frame, and let the user choose.
