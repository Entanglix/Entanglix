# ADR-0002: System Model Representation

**Date:** 2026-09-29, revised 2026-12-23
**Status:** Accepted
**Purpose:** fix how a system specification describes circuits, coupled subsystems, and explicit operators, so that an authored file keeps one physical meaning across scqubits versions and engine exports. The syntax and field reference are documented with the implementation.

---

## 1. Context

[ADR-0001](0001-mandate.md) §3.1 requires modeling of component-defined circuits, coupled quantum subsystems, and explicit operators, with declared bases, units, truncations, and parameter provenance, and it leaves the concrete representation to this record. §3.3 fixes GHz and ns, a single explicit angular-frequency conversion, and declared, separately refined cutoffs and retained levels.

scqubits quantizes circuits through a coordinate transformation `φ = Mθ` from node fluxes `φ` to quantized coordinates `θ`, classifies each coordinate as periodic, extended, or eliminated (frozen or free), and numbers coordinates and loops internally. Those internal choices depend on topology and can change between releases. The decisions below keep authored inputs tied to user-named objects wherever the physics allows it.

A multi-node circuit's full construction basis is the product of its coordinates' bases, so it soon becomes too large to diagonalize. scqubits can instead diagonalize a circuit hierarchically: groups of coordinates first, then the circuit in the product of the groups' lowest eigenstates.

## 2. Decisions

### 2.1 Model kinds and constructors

- A system is one of three kinds: `circuit` (grounded circuits built from C, L, and JJ branches), `composite` (ordered subsystems with interactions), or `operators` (finite-dimensional numerical arrays).
- Composites reference leaf systems (circuit or operators specs) one level deep, or use a named constructor. A referenced spec cannot itself be composite, so reference cycles cannot occur.
- A parameter override names a parameter of a referenced spec as `<subsystem>.<name>`. Subsystems may share a referenced file; an override changes it for the named subsystem only.
- Named constructors are a closed list: `oscillator`, `transmon`, and `fluxonium`, built with scqubits' corresponding classes and exposing their conventional parameters. Others are added when a workflow needs them.
- System specifications are data. No user-supplied Python expression is evaluated.

**Rationale:** circuits remain the general path, and the constructors cover the common cases with short files and mature, well-tested scqubits classes. Because every subsystem exposes the same operator names (§2.6), the constructors add no second naming scheme, and the reference tests that compare circuits against scqubits' classes also check the constructors.

### 2.2 Units

- The unit vocabulary is fixed: `GHz`, `ns`, `1/ns`, `fF`, `nH`, `Phi0`, and `dimensionless`. There is no general units library. Unsupported units, or quantities incompatible with a field, are rejected.
- Every parameter carries its unit. A circuit branch takes either a physical quantity or the corresponding energy, never both. The supplied quantity and its conversion are kept as provenance.
- `[units]` declares the units of unlabelled numerical array data and of reported outputs. At present only `energy = "GHz"` and `time = "ns"` are supported.
- Dissipators are a dimensionless operator `A` with a nonnegative rate `γ` in `1/ns`. Engines receive `L = sqrt(γ) A`, and rates receive no angular-frequency conversion.

**Rationale:** a closed vocabulary covers every quantity the supported models need, and it keeps conversion auditable. Physical-to-energy conversions use the same constants as scqubits, so references agree.

### 2.3 Circuit coordinates and the transformation

- Quantized coordinates are identified as `thetaK`, where `K` is the coordinate index under the circuit's transformation.
- Circuits with a single quantized coordinate, and the three constructors, need no transformation input.
- A multi-node circuit's active coordinates may be periodic, extended, or a mixture. Free and frozen coordinates are not supported and produce a diagnostic.
- A multi-node circuit specification includes its transformation matrix `M`. It is passed to scqubits as the transformation. `M` must preserve the periodic identification lattice, so that the integer charge basis of §2.4 represents the same quantum system. The periodic columns must form a primitive basis of the circuit's periodic identification lattice; changes between such bases are integer and unimodular. It must also keep the supported coordinate categories separate. A matrix that violates either condition produces a diagnostic. `validate` can print scqubits' default transformation for the author to adopt.

**Rationale:** cutoffs must address quantized coordinates (§2.4), so the meaning of `thetaK` must not depend on scqubits' default choice. Pinning `M` in the file prevents a scqubits upgrade from silently reassigning an existing file's cutoffs.

### 2.4 Construction bases, cutoffs, and retained levels

- Each active quantized coordinate declares an explicit cutoff. There is no universal default.
- Periodic coordinates use a charge basis: cutoff `N` means charge states `−N…N`. Extended coordinates use a harmonic basis: cutoff `N` means `N` oscillator states.
- `retained_levels` is separate from the construction cutoffs and sets the number of eigenstates a single-coordinate circuit or a constructor keeps after diagonalization. The `transmon` and `fluxonium` constructors use the same cutoff meanings for their single coordinate. The `oscillator` constructor takes only `retained_levels`, because its Fock basis is already its energy eigenbasis.
- A multi-node circuit is diagonalized hierarchically, never in its full construction basis:
  - its truncation declares a `hierarchy`, which partitions the active coordinates into at least two groups, each coordinate in exactly one, and `hierarchy_levels`, the number of eigenstates each group keeps;
  - each group is diagonalized in its construction basis, and the product of the groups' kept eigenstates is the circuit's basis; construction does not diagonalize the whole circuit, which declares no `retained_levels`;
  - groups are not nested.
- The partition and the group levels are declared explicitly, like cutoffs. `validate` offers one coordinate per group as a partition to adopt; the levels are the author's.
- A multi-node circuit without a hierarchy is refused at construction, with a diagnostic that gives the partition to adopt.

**Rationale:** these meanings follow scqubits' conventions, and keeping cutoffs separate from retained levels lets each one be refined independently, as ADR-0001 §3.3 requires. Diagonalizing groups first bounds a multi-node circuit's basis by the product of the groups' kept levels, not the product of every coordinate's basis. How fast a partition converges depends on the circuit and its transformation, so neither the partition nor the levels has a default, and the group levels are refined like the other truncations. A single group would be the full basis, so at least two are required. Requiring a hierarchy keeps one construction path for multi-node circuits.

### 2.5 Biases

- **Offset charges** are authored per circuit node, in dimensionless Cooper-pair units. The harness converts them to coordinate offsets as `q_θ = Mᵀ q_φ`:
  - components on extended coordinates are removable by a gauge transformation, so they are dropped and reported;
  - a nonzero component on an eliminated coordinate produces a diagnostic;
  - every node whose offset reaches a periodic coordinate requires an explicit value, including zero;
  - `validate` reports the derived offset of each coordinate.
- Offsets enter charging terms as `n − ng` on every construction path. Adapters convert to each backend's convention, which differs between scqubits' `Circuit` (`n + ng`) and `Transmon` (`n − ng`) classes.
- The `transmon` constructor keeps its conventional `ng`. The `fluxonium` constructor has no offset, because its coordinate is extended.
- A node offset and `ng` are numbers or references to a dimensionless parameter.
- **Static flux biases**, in `Phi0`, are attached to loops identified by closure branches:
  - the specification gives a complete closure set, one closure branch per independent loop, and each branch is passed to scqubits as a closure branch;
  - positive flux follows the closure branch's direction, from its first node to its second;
  - every loop requires an explicit value, including zero;
  - `validate` reports the resulting oriented loops.

**Rationale:** nodes and branches are objects the author names, so biases keep their meaning regardless of scqubits' internal coordinate and loop numbering. Coordinate conversion is the harness's responsibility, and the device model stays tied to physical islands and loops.

### 2.6 Operator names

Operators are referenced as `<subsystem>.<name>`. Available names depend on the model:

| Subsystem | Names |
|---|---|
| Periodic single-coordinate (transmon, single-junction circuit) | `charge`, `cos_phase`, `sin_phase` |
| Extended single-coordinate (fluxonium) | `charge`, `phase`, `cos_phase`, `sin_phase` |
| Oscillator | `annihilation`, `number`, `position` (`a + a†`) |
| Multi-node circuit | `nodeK.charge` and, where available, `nodeK.phase` |
| Explicit operators | the names the specification declares |

- `charge` means charge relative to the offset, `n − ng`, in Cooper-pair units. For a periodic coordinate it therefore need not have integer eigenvalues. For an extended coordinate, removing the offset by a gauge transformation leaves exactly this quantity.
- Node charges are reconstructed from these coordinate charges as `q_φ = M⁻ᵀ q_θ`. A node charge that depends on an eliminated coordinate is unavailable and reported as such.
- A node phase `φ_K = Σⱼ M_Kj θⱼ` is available only when every coordinate with a nonzero weight is a supported extended coordinate. Otherwise a diagnostic gives the reason.
- Branch-phase operators, such as the cosine of a junction phase, are not provided until a coupling or drive needs them.
- `validate` lists each subsystem's available names and their meaning. Unsupported names report the available choices.

**Rationale:** names that describe physical quantities make files independent of scqubits' variable numbering and basis-dependent operator names. A periodic coordinate has no single-valued phase operator, so availability follows the physics rather than a uniform list. Charge relative to the offset is uniform across coordinate types and is the quantity a capacitive coupling derived from the full circuit acts on.

### 2.7 Composite basis and tensor order

- Single-coordinate circuits and constructor subsystems are diagonalized, and their lowest `retained_levels` eigenstates form their basis. Interaction, drive, and dissipator operators are expressed in that basis.
- A hierarchical circuit is the tensor product of its groups. Each group is a subsystem named after its coordinates, such as `theta1` or `theta2_theta3`, with its kept eigenstates as basis. A circuit joins a composite as its groups, whose names then start with the circuit's ID, as in `chip.theta1`.
- Explicit-operator subsystems keep their declared basis and dimensions, which may carry computational-state meaning. A later optional basis change must transform operators and state definitions together.
- A model is a sum of terms, each a coefficient with at most one factor per subsystem:
  - scqubits builds and solves each circuit group or constructor subsystem once per load, and that eigensystem gives its bare energies and the basis its operators are projected on;
  - an explicit-operator subsystem enters with its declared matrices, its declared basis states, in declared order, as bare states, and the diagonal of its declared Hamiltonian as bare energies.
- The Hamiltonian, operators, drives, and dissipators keep this form. A full matrix is formed from the terms when it is first read, in the storage format QuTiP derives from the factors.
- One function solves a model for its lowest eigenstates, for spectral runs, calibration, and checks. A single-coordinate circuit's are those its construction found. Any other model's Hamiltonian goes to a dense eigensolver or, where it is stored sparse, large, and few of its states are wanted, to a sparse one. No spec names the solver, and the points of a sweep share it.
- Loads that differ only in values build each circuit once. A circuit's varied values are set in place and the circuit is diagonalized again; a subsystem whose values are unchanged is reused with its eigensystem. The result is the model that the same file gives when loaded alone, up to the arbitrary eigenvector phases. A circuit whose update fails is built again at the next load.
- Interactions are sums of operator products with explicit coefficients, assembled by Entanglix. The couplings between a circuit's groups are those scqubits derives from its netlist, kept as terms with one factor per group.
- Subsystem list order determines the tensor product, and the rightmost subsystem index varies fastest in flattened arrays. The Hamiltonian's terms list the local Hamiltonians first, in subsystem order, then the couplings inside circuits, then the interactions in declared order.

**Rationale:** the eigenbasis gives the smallest dimensions for composites and dynamics. A circuit kept as its groups has the same form as a composite of the same modes, so frames, populations, drives, quantities, and labels address its modes the same way. Keeping only the lowest eigenstates of the whole circuit would remove that structure. Eigenvector phases are arbitrary, so comparisons use phase-invariant quantities or projectors. Terms keep the tensor structure that rotating frames and cuDensityMat use, and every other form follows from them without projecting an operator again. A full matrix grows with the square of the whole dimension, so one that nothing reads is not formed. Most of a circuit's construction is the symbolic analysis of its topology, which a value change does not alter.

### 2.8 Explicit-operator arrays

- Arrays are read from numeric NPZ files with explicit keys. Object arrays and pickle loading are rejected.
- Shapes are checked against the declared dimensions. The Hamiltonian is in the `[units]` energy unit, and other declared operators are dimensionless. The file's content digest is kept as provenance.

**Rationale:** a numeric-only format supports effective and custom models without executing stored code.

### 2.9 Dressed-state labels

- Labelling is done on request, by the same code in the session and in a spectral run whose spec names a quantity of labelled states. The model is a composite or a hierarchical circuit; a run refuses such a quantity for any other. Construction adds no labels.
- A label assigns a dressed state the bare product state it corresponds to: one entry per subsystem in tensor order, where a hierarchical circuit's groups are subsystems.
- A run uses one method, declared once for all its quantities:
  - `DE`, the default, matches a bare and a dressed state whose squared overlap exceeds one half, so each has at most one match. A state without a match is reported as unassigned, and a quantity that needs it as unavailable with the reason.
  - `LX` gives the dressed ground state the bare label `(0, …, 0)` and climbs each subsystem's excitation ladder, the last subsystem of the chosen order first, so it applies only where each declared basis is the intended excitation ladder and its first state the intended ground state. It gives every state a label whatever its overlap. It needs every dressed state, so a run that solves fewer refuses it.
- A run stores the smallest squared overlap behind each value.
- One eigensystem serves a point's energies, vectors, and labels. A degenerate level's states can differ between two solutions, so labels of one never name states of another.
- A model derived with a different Hamiltonian, such as a rotating-frame control model, has no labels.

**Rationale:** labels interpret a model for a study the user chooses. Constructing or running the model does not need them, and an assignment that suits one study can mislead in another. Above one half the match is unique in both directions, so an ambiguous state is left unassigned instead of being forced to a label. Both methods follow scqubits' definitions, applied to the solution the run already has; scqubits' own lookup would solve every subsystem and the model again. A derived model's bare states are not those of its Hamiltonian, so labels would describe a different operator.

## 3. Alternatives not adopted

| Alternative | Reason |
|---|---|
| scqubits variable names (`n1`, `Q1`, `θ1`) | Depend on the default coordinate transformation and the basis choice; the same qubit has different names on scqubits' class and circuit paths |
| Loop indices for flux biases | scqubits' loop numbering is internal and can change with topology or release |
| Offsets addressed by quantized coordinate | Simpler adapter, but ties authored biases to coordinates instead of physical islands |
| Unpinned transformation for multi-node circuits | A scqubits upgrade could silently reassign cutoffs in existing files |
| Construction basis for composites | Much larger dimensions for composites and dynamics |
| Full construction basis for multi-node circuits | Grows as the product of the coordinates' bases and soon cannot be diagonalized |
| Optional hierarchy, with the full basis when absent | Leaves two construction paths, one of which fails at realistic cutoffs |
| The whole circuit's lowest eigenstates as a multi-node circuit's basis | Hides its modes from frames, populations, and drives, and truncates a second time |
| A default partition or default group levels | Convergence depends on the circuit and its transformation; a default would hide a truncation choice |
| Composites assembled by scqubits' `HilbertSpace` | Projects and tensors every operator a second time and forms the full matrix at construction; its factored output needs an optional GPU package |
| Explicit-operator subsystems diagonalized for labels | Replaces the declared basis, which may carry computational-state meaning |
| Dressed-state labels in every model or spectrum result | Labelling is an interpretation chosen per study, which most runs do not use |
| Canonical charge `n` as `charge` | Differs between coordinate types after gauge removal, and interactions built from it omit single-subsystem terms |
| Each backend's own offset sign | scqubits' construction paths disagree, so the same authored offset would mean different physics |
| Oscillator as the only constructor | Once names are shared, the transmon and fluxonium constructors cost little and reuse existing reference tests |

## 4. Consequences

- The schema, `validate`, and the model adapter implement these rules. The derived coordinate offsets, available operator names, and scqubits' default transformation are reported by `validate`.
- The coordinate maps `Mᵀ` and `M⁻ᵀ`, the gauge and eliminated-coordinate rules, the transformation constraint, and the node-phase availability rule need tests. The custom two-mode circuit fixture exercises them.
- Offset and flux signs need observable checks, such as charge expectations or a multi-loop case, because opposite signs can give identical spectra.
- The couplings between groups need tests against the Hamiltonian scqubits assembles.
- The partition rules, the convergence of group levels against the full basis where it is small enough, and a transformation that slows convergence need tests.
- Models updated in place need tests against models built from the same values, with one alignment of the eigenstates applied to every operator.
- Labels need tests against scqubits' lookup.
- Composite construction needs tests of the matrix, of the terms and their order, and of an explicit-operator subsystem whose declared Hamiltonian is off-diagonal and unsorted.
- Branch-phase operators, further constructors, nested hierarchies, and additional units or bases are extensions.
