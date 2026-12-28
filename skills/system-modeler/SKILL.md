---
name: system-modeler
description: Formulate and validate Entanglix quantum system models from circuit components, constructors, or explicit operators.
version: 0.2.0
---

# System modeling

| Before you | Read |
|---|---|
| Write a system file | "A complete file" and "Fields every file has" in `reference/operations/system-spec.md`, and the section of the kind you chose |
| Derive parameters, explore or check a number in the session | `modeling.md` beside this skill |
| Correct a refused file | "Common mistakes" in `reference/operations/system-spec.md` |

## Choose the kind

A system file has one of three kinds:

- **`circuit`:** branches and nodes. Use it for a single transmon or fluxonium, and whenever
  component values or topology matter.
- **`operators`:** matrices of a finite model derived elsewhere.
- **`composite`:** two or more subsystems and their couplings. Each subsystem is a circuit file,
  an `operators` file, or a constructor: `oscillator`, `transmon` or `fluxonium`. A constructor
  exists only inside a composite.

Include spectator modes that matter to the question.

## Write and validate

1. Write energies and frequencies in GHz and times in ns. Entanglix applies the 2π. A rate γ
   in 1/ns enters as √γ A, without 2π.
2. Call `validate_system` before any job. Read the operator names, the dimensions and the
   converted values, and compare them with what the user described.
3. Correct what a diagnostic reports. Do not invent an operator or silently replace the model.
4. Keep the system file, the files it names and its assumptions together in the project.

A circuit with several nodes needs a transformation, a hierarchy and its group levels.
Validation offers a default that you can adopt. Each group becomes a subsystem, named after its
coordinates: `theta1`, or `theta2_theta3`.

**Easy to miss:**

- Offset charge belongs to physical nodes, and every circuit declares it. Offsets of extended
  coordinates are dropped, and validation says so.
- Flux belongs to a closure branch with a direction, so its sign can differ from a
  constructor's.
- An oscillator's `position` is a + a†.

## Truncation

Choose cutoffs and kept levels for the quantity to be reported. A model that validates is not
yet a converged model: say what convergence evidence there is and what is missing. Loss in a
mode shows only if that mode is populated.

## Labels of dressed states

Label states only when the user asks, or a requested quantity needs it. Labels exist for a
composite and for a circuit with a hierarchy.

- `DE`, the default, names a state only if its overlap with a product state is above one half.
  Report the others as unassigned.
- `LX` names every state by climbing the ladder of each subsystem. Use it only if each
  subsystem's order is its excitation ladder, and report the overlaps with the labels.

## When to stop and ask

- A value, a coupling or the topology is missing: ask. Do not fill it in from a typical device.
- The file belongs to an investigation or a promoted device: leave it unchanged. Send permitted
  variations as `values` or `[parameters]`, and propose a revision for anything else.
- The reported quantity still changes with the truncation: say so before any larger job.
