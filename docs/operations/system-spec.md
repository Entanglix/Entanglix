# System files

A system file describes a device in TOML: its circuit or matrices, how many levels to keep, its drives and its losses. Simulations, sweeps, control and calibration all start from one.

Each kind of model below has a complete file to copy. More are in the examples folder, `reference/examples/` in a project.

## Choose the kind of model

| `kind` | Use it for |
|---|---|
| `"circuit"` | A device given by its capacitors, inductors and junctions. A single transmon or fluxonium is a circuit too |
| `"composite"` | Two or more subsystems and their couplings |
| `"operators"` | A model with finitely many levels whose matrices you already have |

These are the only kinds. The constructors `transmon`, `fluxonium` and `oscillator` are shorthand for a subsystem inside a composite, not models of their own.

## A complete file

A fixed-frequency transmon, with its Josephson energy as a parameter:

```toml
# transmon.toml
format_version = "0.2.0"
id = "transmon"

[units]
energy = "GHz"
time = "ns"

[parameters.EJ]
value = 15.0
unit = "GHz"

[model]
kind = "circuit"
nodes = [0, 1]
ground = 0
offset_charges = { "1" = 0.0 }

[[model.branches]]
id = "junction"
kind = "JJ"
nodes = [0, 1]
josephson_energy = { parameter = "EJ" }
charging_energy = { value = 0.25, unit = "GHz" }

[truncation]
cutoffs = { theta1 = 30 }
retained_levels = 8
```

Its operators are `charge`, `cos_phase` and `sin_phase`, and jobs see its 8 lowest eigenstates.

## Fields every file has

`format_version`, `id`, `[units]` with exactly these two entries, and `[model]`. The `id` names the folder of the runs: use letters, digits, `.`, `_` and `-`, starting with a letter or digit. Validation accepts other names, but no job starts with them. The `id` of a subsystem cannot contain a dot. A file in an earlier format is refused.

**Values.** A physical value is `{ value = 15.0, unit = "GHz" }`, or `{ parameter = "EJ" }`, which names an entry of `[parameters]`. Each field accepts one unit:

| Quantity | Unit |
|---|---|
| Energies, frequencies, couplings | `GHz` |
| Capacitance | `fF` |
| Inductance | `nH` |
| Flux | `Phi0` |
| Loss rates | `1/ns` |
| Offset charges, and matrices of operators | `dimensionless` |

Write energies and frequencies without 2π. Entanglix applies it once, when a model evolves.

**Parameters.** A parameter has `value` and `unit`. Simulations and sweeps can change a declared parameter without editing the file, so declare every value you may want to vary. Optional `source` says where the value came from. Optional `prior = { kind = "uniform", lower = 14.0, upper = 16.0 }` gives a calibration its range, in the parameter's unit; it does not change the model.

## Circuits

### Branches

Node `0` is the ground. Every branch has its own `id`, a `kind` and two `nodes`:

| `kind` | Energy fields |
|---|---|
| `"JJ"` | `josephson_energy`, and `charging_energy` or `capacitance` |
| `"C"` | `charging_energy` or `capacitance` |
| `"L"` | `inductive_energy` or `inductance` |

Give exactly one field of each pair. Capacitance and inductance convert as `E_C/h = e²/(2hC)` and `E_L/h = (Φ0/2π)²/(hL)`, and validation shows the result.

### Coordinates and offset charge

A circuit is solved in the coordinates `theta1`, `theta2` and so on. A coordinate is *periodic* if no inductor confines it, as in a transmon, and *extended* if one does, as in a fluxonium or an LC circuit.

`offset_charges` is required in every circuit. It gives `ng` in `n − ng` for each node that reaches a periodic coordinate, zero included, as a number or a `dimensionless` parameter. A circuit without periodic coordinates has `offset_charges = {}`. An offset has no effect on an extended coordinate: it is dropped, and validation says so.

### Flux

Every independent loop needs one entry, also at zero flux. This fluxonium has one:

```toml
# fluxonium.toml
format_version = "0.2.0"
id = "fluxonium"

[units]
energy = "GHz"
time = "ns"

[parameters.flux]
value = 0.5
unit = "Phi0"

[model]
kind = "circuit"
nodes = [0, 1]
ground = 0
offset_charges = {}

[[model.branches]]
id = "junction"
kind = "JJ"
nodes = [0, 1]
josephson_energy = { value = 4.0, unit = "GHz" }
charging_energy = { value = 1.0, unit = "GHz" }

[[model.branches]]
id = "inductor"
kind = "L"
nodes = [0, 1]
inductive_energy = { value = 1.0, unit = "GHz" }

[[model.external_fluxes]]
branch = "inductor"
value = { parameter = "flux" }

[truncation]
cutoffs = { theta1 = 60 }
retained_levels = 6
```

A fixed flux is `value = 0.5` with `unit = "Phi0"` beside it. `branch` closes the loop, and its direction, from its first node to its second, is the direction of positive flux. Reversing it leaves the energies the same but changes the sign of `phase` and `sin_phase`.

### Truncation

`cutoffs` sets the basis in which each coordinate is solved. `retained_levels` then keeps the lowest eigenstates, and only those reach a job.

- **Periodic coordinate:** a cutoff `N` keeps the charge states from −N to N.
- **Extended coordinate:** a cutoff `N` keeps N harmonic states, and must be at least `2 × retained_levels + 1`.

These are minimum sizes, not a sign of convergence. Increase the cutoffs and the kept levels separately, and compare the quantity you will report.

### Circuits with several nodes

A circuit with more than one node besides the ground also declares its coordinates and how to group them:

```toml
# coupled-transmons.toml
format_version = "0.2.0"
id = "coupled_transmons"

[units]
energy = "GHz"
time = "ns"

[model]
kind = "circuit"
nodes = [0, 1, 2]
ground = 0
transformation = [[1, 0], [0, 1]]
offset_charges = { "1" = 0.0, "2" = 0.0 }

[[model.branches]]
id = "junction_1"
kind = "JJ"
nodes = [0, 1]
josephson_energy = { value = 15.0, unit = "GHz" }
capacitance = { value = 70.0, unit = "fF" }

[[model.branches]]
id = "junction_2"
kind = "JJ"
nodes = [0, 2]
josephson_energy = { value = 18.0, unit = "GHz" }
capacitance = { value = 80.0, unit = "fF" }

[[model.branches]]
id = "coupling"
kind = "C"
nodes = [1, 2]
capacitance = { value = 2.0, unit = "fF" }

[truncation]
cutoffs = { theta1 = 15, theta2 = 15 }
hierarchy = [[1], [2]]
hierarchy_levels = [6, 6]
```

**`transformation`** is the matrix M in φ = Mθ, from coordinates θ to node phases φ. If you leave it out, the error message gives scqubits' default to adopt. A choice of your own needs:

- an inverse, and as many periodic coordinates as the default has;
- whole numbers in the columns of periodic coordinates, with no common factor among their largest minors. If every coordinate is periodic, the determinant is then ±1. Columns of extended coordinates may hold any real numbers.

**`hierarchy`** divides the coordinates into at least two groups, and **`hierarchy_levels`** says how many eigenstates each group keeps; it replaces `retained_levels`. If you leave the hierarchy out, the error message gives one group per coordinate to adopt.

- Each group becomes a subsystem, named after its coordinates: `theta1`, or `theta2_theta3` for `[2, 3]`. The model's dimension is the product of the group levels.
- A group can keep at most two states fewer than its own basis has. For an extended coordinate, the rule for cutoffs above applies to its group's levels.
- If the transformation mixes coordinates of different groups, many more group levels can be needed. Refine them like the cutoffs.

### Operator names

| Circuit | Operators |
|---|---|
| One periodic coordinate | `charge`, `cos_phase`, `sin_phase` |
| One extended coordinate | `charge`, `phase`, and with a junction `cos_phase`, `sin_phase` |
| Several nodes | `node1.charge` for every node, and `node1.phase` where only extended coordinates contribute |

Charges count Cooper pairs relative to the offset, and phases are in radians.

## Composites

A composite lists its subsystems, then their couplings. This one takes a transmon from the file above and adds a readout resonator with loss and a drive:

```toml
# readout.toml
format_version = "0.2.0"
id = "transmon_readout"

[units]
energy = "GHz"
time = "ns"

[model]
kind = "composite"

[[model.subsystems]]
id = "q"
source = "transmon.toml"

[[model.subsystems]]
id = "r"
kind = "oscillator"
frequency = { value = 7.0, unit = "GHz" }
retained_levels = 10

[[model.interactions]]
coefficient = { value = 0.05, unit = "GHz" }
factors = ["q.charge", "r.position"]

[[drives]]
id = "readout"
factors = ["r.position"]

[[dissipators]]
id = "resonator_loss"
factors = ["r.annihilation"]
rate = { value = 0.01, unit = "1/ns" }
```

### Subsystems

A subsystem has an `id` and either a `source` file or a constructor `kind` with exactly these fields:

| `kind` | Fields | Operators |
|---|---|---|
| `"oscillator"` | `frequency`, `retained_levels` | `annihilation`, `number`, `position`, which is a + a† |
| `"transmon"` | `josephson_energy`, `charging_energy`, `ng`, `cutoff`, `retained_levels` | `charge`, `cos_phase`, `sin_phase` |
| `"fluxonium"` | `josephson_energy`, `charging_energy`, `inductive_energy`, `flux`, `cutoff`, `retained_levels` | `charge`, `phase`, `cos_phase`, `sin_phase` |

A constructor has a single `cutoff`; a circuit has `[truncation]` with `cutoffs`.

A `source` file lies beside the composite and holds a circuit or an operator model, not another composite. Several subsystems may use the same file. Drives and losses belong in the composite, not in the source file.

- **Names.** Operators take the subsystem's ID in front: `q.charge`, `r.position`.
- **Parameters.** A job changes `EJ` in the file of `q` under the name `"q.EJ"`, for that subsystem only.
- **A circuit with several nodes** joins as its groups. As the source of `chip`, it gives the subsystems `chip.theta1` and `chip.theta2`, with operators such as `chip.node1.charge`.

The order of the list is the tensor order, and the last subsystem's index varies fastest. Circuits and constructors enter in their kept eigenstates, and explicit matrices in the basis they were declared in.

### Couplings

An interaction is a `coefficient` in GHz times the product of its `factors`, in the order given. The complete Hamiltonian must be Hermitian: for a product that is not, set `add_hermitian_conjugate = true` to add its conjugate.

### A constructor's flux sign

The `fluxonium` constructor follows scqubits' sign. It matches a circuit whose inductor is the closing branch, directed `[1, 0]`, at the same flux value.

## Explicit matrices

An operator model reads its matrices from an NPZ file beside it:

```toml
# two-level.toml
format_version = "0.2.0"
id = "two_level"

[units]
energy = "GHz"
time = "ns"

[model]
kind = "operators"
dimensions = [2]
basis = "ground_excited"
array_file = "two-level.npz"
hamiltonian = "H0"
operators = { x = "sigma_x", lower = "lowering" }

[[drives]]
id = "x_drive"
factors = ["x"]

[[dissipators]]
id = "relaxation"
factors = ["lower"]
rate = { value = 0.01, unit = "1/ns" }
```

```python
# two-level.py
import numpy as np

np.savez(
    "two-level.npz",
    H0=np.diag([0.0, 5.0]),
    sigma_x=np.array([[0.0, 1.0], [1.0, 0.0]]),
    lowering=np.array([[0.0, 1.0], [0.0, 0.0]]),
)
```

`operators` maps the names used in the model to the arrays in the file. `dimensions` holds one number, and every matrix is square with that size. The Hamiltonian is in GHz and Hermitian; the operators are dimensionless. Arrays must be numeric: pickled objects are refused.

`basis` is a name of your choice. The name `isolated_eigenstates` requires a diagonal Hamiltonian.

## Drives and losses

- A `[[drives]]` entry names a Hermitian, dimensionless product of operators. Its amplitude, in GHz, comes from the [simulation](protocols.md#dynamics) or the control pulse.
- A `[[dissipators]]` entry names a product A and a `rate` γ in `1/ns`, zero or more. The collapse operator is √γ A, without 2π.

In a circuit or an operator model, use the names without a prefix, such as `charge`.

Very small matrix elements are treated as rounding. In circuits and constructors these are entries up to `1e-12` of the operator's largest one. For explicit matrices, scale operators near one, because entries below `1e-14` can be dropped.

## Validate and read the model

`validate_system`, or `entanglix validate FILE` in a terminal, checks the file and builds the model without starting a job. It reports:

- the dimensions, the basis and every operator with its meaning;
- for a circuit, the transformation, the converted energies, the hierarchy, the offsets applied and dropped, and the direction of each flux loop.

A valid file is not yet a converged or a correct model. Compare the reported quantity at larger cutoffs and more levels, and check signs with a signed quantity such as `phase`, not with energies.

## Common mistakes

| Message | What to do |
|---|---|
| `Input tag 'transmon' … does not match any of the expected tags` | The root `kind` is `circuit`, `composite` or `operators`. Write a single transmon as a circuit |
| `subsystems: List should have at least 2 items` | A composite needs two subsystems. Write a single one as a circuit |
| `subsystems.1.type: Extra inputs are not permitted` | The key is `kind` |
| `subsystems.1.cutoffs: Extra inputs are not permitted` | A constructor has `cutoff`, a single number |
| `truncation.cutoffs: Field required` | A circuit's cutoffs go in `cutoffs = { theta1 = 30 }` |
| `branches.0.id: Field required` | Every branch needs an `id` |
| `offset_charges: Field required` | Every circuit needs it; use `{}` if no coordinate is periodic |
| `offset_charges requires an explicit value for every node …` | Give each listed node a value, zero included |
| `external_fluxes: give one closure branch and value per independent loop` | Add an entry for each loop, also at zero flux |
| `harmonic cutoff theta1 = 10 gives at most 4 usable levels` | Raise the cutoff to the number in the message |
| `josephson_energy…: Input should be a valid dictionary` | Write `{ value = 15.0, unit = "GHz" }`, not a plain number |
| `unknown operator 'n'; available: […]` | Choose from the listed names |

To load a model in Python, see [Python interface](python.md#load-a-model).
