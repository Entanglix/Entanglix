# Simulation and sweep protocols

`entanglix simulate simulate.toml` runs one declared computation and retains its
inputs, arrays, observable plot, summaries, and execution outcome. No check runs
automatically. `--runs-root PATH` chooses the history root; `--parent-run ID` links
an earlier attempt. Inspect the returned path with `read-run`.

The [Purcell example](../../examples/readout/purcell.toml) evolves an excited qubit
with an empty lossy resonator for 1600 ns. It uses the
[system conventions](system-spec.md) and [run lifecycle](runs.md). With the `readout`
example copied into the project ([commands and examples](runs.md#commands-and-examples)):

```sh
entanglix simulate readout/purcell.toml
entanglix check research_runs/<system_id>/<run_id>
entanglix check research_runs/<system_id>/<run_id> integrity segments diagnostics
entanglix read-run research_runs/<system_id>/<run_id>
entanglix rerun research_runs/<system_id>/<run_id>
```

## Specification

A simulation spec has `format_version = "0.2.0"`, an adjacent `system` filename or a
promoted device's `system_entry` ID (exactly one), and `kind =
"lindblad"`, `"schrodinger"` or `"spectrum"`. Files must stay beside the protocol;
referenced subsystem files follow the system specification's rules. Optional
`[parameters]` overrides named system parameters in their declared units. Frozen
`system.toml` contains the values actually used.

Catalog entries resolve in the configured runs root; see [device reuse](catalog.md#reusing-a-device).
The run freezes their system and referenced files and records the entry and source-run lineage.

`[needs]` declares `gradients` (default false) and `device` (`"cpu"`, the default, or
`"cuda"`). Optional top-level `engine` names the engine, built in or from an installed
plugin; leave it unset to use the user's default for the device or the built-in rule:
non-gradient CPU requests use QuTiP, CUDA requests use cuDensityMat, and gradient
requests use dynamiqs on the declared device. A named or default engine that is
missing or cannot meet the needs refuses the run; no other engine replaces it
([engine selection](system-spec.md#engine-selection-policy)). This selects capability,
not performance. There is no harness-imposed dimension cap or pre-launch memory
estimate. CUDA requests require exactly one visible GPU, selected automatically;
`CUDA_VISIBLE_DEVICES` can restrict visibility. Its UUID is recorded in the attempt,
not the portable protocol.

A spectrum takes no gradients. It has engines of its own, to which default engines do not
apply. They find the `levels` lowest states:

| Device | Engine | Used for |
|---|---|---|
| CPU | `scipy` | Every spectrum |
| CUDA | `cudensitymat` | A single spectrum, by default |
| CUDA | `jax-filter` | A sweep, by default, or a single spectrum |
| CUDA | `jax-davidson` | A sweep or a single spectrum |

On CUDA, name the engine that suits the model's couplings. Divide the absolute value of each
coupling's matrix element between the lowest levels, in GHz, by the lower transition frequency
of the two modes that it joins. The largest ratio counts, in the whole model and over the
whole sweep:

| Largest ratio | Single spectrum | Sweep |
|---|---|---|
| Up to about a half | `jax-davidson` | `jax-davidson` |
| Above, up to about a million states | `jax-filter` | `jax-filter` |
| Above, larger models | `cudensitymat` | `jax-filter` |

This tells which engine is likely to be the fastest, not which results are correct.

- **`scipy`** uses `eigsh` where the Hamiltonian is stored sparse, its dimension is at least
  1000 and `levels` is below 5% of it, and `eigh` otherwise.
- **`cudensitymat`** is cuDensityMat's Krylov eigensolver. It finds at most about a tenth of
  the states: the launch refuses more `levels`, and so `LX` labels, which need every state.
- **`jax-davidson`** starts from the states without couplings and corrects them. For
  couplings of a few percent of the frequencies, it is usually 5 to 20 times faster than
  `jax-filter` in sweeps and large models, and it needs the least memory. Stronger couplings
  slow it down, as do levels within about 1 MHz of each other. It can then fail to converge,
  and the message suggests `jax-filter`.
- **`jax-filter`** depends little on the couplings. It needs the most memory: on a GPU
  with 96 GB, it held about 23 million states, and the other two 50 million or more.

These engines work on the model's tensor terms, without the full matrix. The JAX engines
take any number of `levels`, so `LX` labels work too: for up to 128 states, or when `levels`
is 5% of the states or more, both diagonalize the full matrix, which JAX could not do above
about 11,580 states. Otherwise they work until every residual is at most `1e-8 GHz`.

The result's `method` names the solver: `jax-eigh` is the full diagonalization. A sweep uses
the one chosen for its base model at every point. A run, or a point of a sweep, fails when
its solver does not converge. A circuit with one coordinate is not solved again after its
construction, on either device.

Two states whose energies are very close can come out of a successful JAX solve mixed, or
one in place of the other, because its residuals cannot tell them apart. Their labels and
quantities are then wrong too. This was seen for energies up to about `1e-7 GHz` apart, which
is not a guaranteed limit. If `levels` cuts through a larger group of such states than
`levels + max(8, levels // 2)`, `jax-filter` may not converge. Neither applies to `jax-eigh`.

For `"lindblad"` and `"schrodinger"`, `[evolution]` supplies:

- `initial_state = [1, 0]`: one isolated retained-basis level per subsystem, in
  tensor order. For arbitrary numeric states, use `array_file = "state.npz"` and
  `initial_state = "psi"` to select an NPZ array. Pickle arrays are never loaded.
- `times_ns`: explicit output times, or `{start = 0, stop = 100, count = 101}`,
  including both endpoints. Times must increase.
- `observables`: system operator names, retained-level projectors such as
  `excited = {kind = "population", subsystem = "q", level = 1}`, or
  `{kind = "coherence", subsystem = "q"}`, the retained-basis operator `|1⟩⟨0|` on `q`
  with identity on the other subsystems, whose complex expectation is `ρq,01`.
  Expectations are kept at every saved time.
- Scalar or interval-valued `drive_amplitudes_ghz`, `carriers`, and an optional
  `frame`, using the [shared evolution conventions](system-spec.md#carriers-and-rotating-frames).
- Optional `rtol`, `atol`, and `max_steps`, with the shared solver defaults.

`"schrodinger"` evolves a ket, so its stored states are kets. It runs on every built-in
engine, on CPU or CUDA, and on a plugin engine whose capabilities declare `kets`. A
dissipator with a positive rate, a density-matrix initial state or another engine refuses
the run before admission; in a sweep, so does a positive rate at any point.

For `"spectrum"`, provide a positive `levels` count instead of evolution; only
those lowest energies are reported.

Optional `[refinement.<subsystem>]` declares `retained_levels_step` and applicable
`cutoff_steps`. Steps must be positive integers. Checks currently require every
truncated subsystem to be covered, at least one added retained level and two cutoff
units. A hierarchical circuit declares `hierarchy_levels_steps` instead of
`retained_levels_step`: one step per group in hierarchy order, each at least the
retained-level minimum. The refined group levels must stay within the eigensolver's
limits at the refined cutoffs. In a composite, the table names the circuit's own ID.
A missing or below-policy declaration does not block computation: the launch
lists the affected checks as unavailable, with the reason. Explicit finite matrices
have no truncation refinement. When a rotating frame declares `excitation_numbers` for
a refined subsystem, they must be the canonical `0, 1, …`; refinement extends them to
the added levels. Other numbers make the refinement checks unavailable, with the
reason. A check request can replace the entire declaration with `--refinement FILE`,
using the same `[refinement.*]` tables. The request is frozen with its linked check
run, and the source remains unchanged.

`result.toml` summarizes each observable's endpoints and maximum magnitude, and its
`metrics` hold the real numbers: the final expectation of each Hermitian observable, and
each requested quantity that is one real number. Complex values and arrays stay in
`artifacts/output.npz`, as `observable.<name>` and `quantity.<name>`, and
`archived_only` names them. The archive also holds the states and all expectations;
`artifacts/observables.png` plots real and nonzero imaginary parts.

### Quantities

A run computes the quantities its spec requests as `[quantities.<name>]`, and no others.
Their names differ from the observables'. A spectrum has these built-in kinds, with the
other subsystems in their ground states:

| `kind` | Fields | Value (GHz) |
|---|---|---|
| `cross_kerr` | `subsystems = ["a", "b"]` | `E11 − E10 − E01 + E00` |
| `dispersive_shift` | `qubit`, `resonator` | Half of that: `χ` in `χ a†a σz`, so exciting the qubit moves the resonator by `2χ` |
| `self_kerr` | `subsystem` | `E2 − 2 E1 + E0` |
| `lamb_shift` | `subsystem` | The dressed 0–1 transition minus the bare one |
| `dressed_labels` | | No energy: the bare label of each of the `levels` lowest states, `-1` where a state has none |

The energies are those of dressed states named by bare product states of the model's
subsystems, a hierarchical circuit's groups such as `theta1` included. A model with one
subsystem has no such states, so these kinds are refused at submission.
`result.toml` names the basis. By default a bare and a dressed state match when their
squared overlap exceeds 0.5, so each has at most one match (`DE`). The smallest squared
overlap behind each value is stored with it. A state these kinds use must be among the
`levels` lowest.

An optional `[labels]` table sets the method for the whole run, Python quantities
included:

```toml
[labels]
method = "LX"
order = ["fluxonium_a", "transmon_b", "readout"]
```

`"LX"` climbs each subsystem's excitation ladder from the dressed ground state and gives
every state a label, whatever its overlap. `order` names every subsystem once, the last
climbed first; without it, the system file's order. `"LX"` needs every state, so
`levels` must equal the model's dimension.

A Python quantity names a file beside the spec and a function at its top level. This one
is a dressed matrix element, in a spectrum:

```toml
[quantities.element]
kind = "python"
file = "quantities.py"
function = "element"
```

```python
import numpy as np


def element(point):
    ground, excited = point.dressed_index((0, 0)), point.dressed_index((1, 0))
    operator = point.operators["q.charge"]
    return np.vdot(point.vectors[:, excited], operator @ point.vectors[:, ground])
```

The file alone is frozen with the run, so it imports installed packages only, and an
investigation's base lists its digest. Submission checks that the function is defined,
without running the file. The job calls it with the whole result, read-only, before
anything is dropped, and stores only what it returns: a finite number, or an array of the
`shape` the quantity declares, such as `shape = [2, 2]`, at every point.

- Always: `parameters` by name (`q.EJ` for one in a referenced file), `operators` by name
  in the model's basis, `dimensions` and `subsystem_ids`.
- For a spectrum: the `levels` lowest `energies_ghz`, their `vectors` in columns
  in the model's basis, which is the bare product basis when there are several subsystems,
  each subsystem's `bare_energies_ghz`, `dressed_index(label)`,
  which raises where none of those states matches, and `bare_label(index)`, `None` where a state has
  no label.
- For dynamics: `times_ns`, `states` at every saved time, and `expectations`.

A quantity that cannot be computed, because a label has no match or its function raised or
returned another shape, does not fail the run. `result.toml` lists it under `unavailable`
with the reason.

Optional `timeout_seconds` limits the computation, measured from its start record,
including job imports. Validation and environment synchronization precede it.
Requested checks have their own `--timeout SECONDS`. Cancellation and recovery use
`abort-run` and `reconcile-run` as described in the run reference.

## GPU configuration and checks

The bundled CUDA engines come with an installation's GPU component. It needs a
Turing or newer GPU and NVIDIA driver 580 or newer, and the job environment then takes
about 6 GB, mostly NVIDIA libraries:

```sh
entanglix components add gpu
entanglix simulate readout/purcell-cuda.toml
```

Adding it runs the GPU environment check on each device it can lock and reports the
outcome; a device another run owns is reported unchecked, and its first CUDA job
checks it at launch. Without the component, a request for a bundled CUDA engine is
refused with this command. CPU dynamiqs comes with the base installation.

A project set up before the component was added keeps its CPU-only device, and a
plain refresh keeps it too. Move the project in `DIR` to the GPU, then start a fresh session,
since a running session keeps its server's old device:

```sh
entanglix setup-project DIR --refresh --device auto
```

With several GPUs, name one with `--device UUID` instead.

In a checkout, set one `ENTANGLIX_RUNNER_EXTRAS` list for every invocation sharing
`.venv-runner`, such as `cuquantum,differentiable-cuda`. It overrides
`[tool.entanglix.runner].extras`; an empty value selects no extras, and CPU dynamiqs
needs `differentiable`. CPU jobs and requested checks use the same pinned extras with
CUDA hidden. A different extras list is rejected before synchronization; the
[run reference](runs.md) explains the environment profile. Numeric indices in `CUDA_VISIBLE_DEVICES` are
resolved in `nvidia-smi` order, which may differ from CUDA's order on a multi-GPU
machine; use a GPU UUID to select a device unambiguously. CUDA jobs see only the
allocated UUID, and JAX preallocation is disabled before initialization. The gate
probes the job environment and confirms the device and driver; for cuDensityMat it
also records native runtime versions and initializes the library on the device. A
CUDA plugin engine needs no cuQuantum stack.
Device ownership is taken before the probe and admission. A busy device refuses
the launch without creating an attempt or using investigation allowance; the
[ownership reference](runs.md#local-gpu-ownership) covers reconciliation and dry runs.
GPU ownership persists through runner loss while an inheriting job survives;
reconcile a lost attempt before reusing that GPU. No scientific check precedes a
GPU launch. Requested checks run afterwards on CPU.

## Requested checks and segment tolerances

`check RUN` lists relevant checks without computing them. Supply names to run them
as one linked verification attempt. Each check reports pass, fail, or inapplicable
with a reason; diagnostics report quantities without pass/fail. There is no run-level
verdict. Execution code `0` means the requested checks completed, even if a check failed.

- `integrity`: trace, Hermiticity and minimum eigenvalue of every stored density matrix,
  or the norm of every stored ket, initial-state agreement in the lab basis, and
  consistency of stored expectations and metrics. The initial-state limit, `1e-8` in the
  Frobenius norm, cannot detect a fault shared by the declared and stored state. Where
  only the final state is stored, the check covers that state and the final expectations.
  In a sweep it also compares the points' own values with every grid the spec declares in
  the aggregate archive, and with the real scalar ones `result.toml` repeats; a failed
  point's cell, or an unavailable quantity's, must be empty in each.
- `segments`: local convergence comparisons in the source frame, using the source's
  built-in CPU engine, or QuTiP for GPU and plugin-engine runs. Tightened tolerances
  and refined truncation can share systematic error with the source and do not
  validate the engine. For a plugin-engine run the comparison also includes engine
  differences, and its scope says so; no check needs the plugin, so a run is read
  and checked where its plugin is not installed.
- `diagnostics`: top-level populations, ordered static cutoff shifts and outside
  weights, and static full/RWA shifts when applicable. Missing refinement omits
  cutoff quantities with the reason. These are not dynamics error estimates.
- `spectral_refinement`: changes in reported excitation energies at refined truncation,
  using an absolute `1e-5 GHz` limit. It applies only to spectra with refinable subsystems.

No built-in check measures whole-window error or the accuracy of a rotating-wave
approximation. To compare frames or more levels, run another `simulate` with the
changed declaration and compare the reported quantities. Copy the protocol and model
files into a separate directory, increase the model's retained levels and applicable
cutoffs, and retain the same initial-state meaning, frame, drives and output grid. The
[readout example](../../examples/readout/README.md) demonstrates lab-frame CPU and
rotating-frame CUDA computations and records limits of its sampled frame comparisons.

Each window compares the stored states with a fresh solve from its first one by trace
distance, the largest over the window's saved times. It bounds the difference of any
population, observed or not. The default limit is `1e-4`; an optional top-level
`segment_tolerance` sets the run's own. Set it lower for a long run, whose windows can each
pass while their errors add up, and higher where a small amplitude in the added levels is
acceptable: a trace distance sees that amplitude, the square root of their population. Kets
are compared as the states they represent: a norm off by more than `1e-6` fails
`stored_norm`, and the distance is taken on normalized copies.
The stored state enters the refined model by `embedding_matrix`, which matches ordered
levels and their phases. It does not follow levels that swap, or rotations among
degenerate levels, under refinement; these read as a large distance. Physicality and
consistency thresholds are fixed separately.

At most eight segments span two stored output intervals each (one when only one
exists). Start, middle, end and drive changes are candidates; extra change candidates
are spread evenly across the remaining slots. Reports give sampled windows, covered
interval fraction, and uncovered changes as a count with the first and last times.
A coarse output grid can make a segment long. The listing shows windows, source and
refined dimensions, CPU engine, and the tolerance before a check is requested.
Segments run in one process; `--timeout` and cancellation control execution cost.

`simulate --dry-run simulate.toml` validates and previews model dimensions, output
count, chosen engine/device with the source of the choice and the engine's distribution
version and record digest, and the same check listing shown before a real launch
and by `read_run`. It creates no attempt and runs no scientific solve. Environment
synchronization and a requested-device probe still run.

## Replay

`rerun RUN` on a simulation uses the frozen protocol and data under a new ID with `RUN`
as its parent. It rejects changed input digests and records current code and its
actual environment. It runs on the parent's engine, whatever the current default, and
is refused if that engine is not installed. The command reports `replay.code_matches` and
`replay.environment_matches` against the parent; differing provenance does not block
execution. The earlier record remains unchanged. For an interrupted attempt,
reconcile its process ownership first. Matching provenance and numerical output
agreement provide reproduction evidence. A replay runs no checks automatically.
Plots and elapsed times need not match byte for byte.

## Grid sweeps

`entanglix sweep sweep.toml` runs one static or dynamic grid as one attempt.
It requires an adjacent `base` simulation spec and at least one axis.
The base supports every computation kind; dynamic sweeps use its declared lab
or rotating frame, drives, initial state and solver settings. Each point computes the
base's observables and [quantities](#quantities).

```toml
format_version = "0.2.0"
base = "simulate.toml"
store = "all"

[[axes]]
id = "frequency"
target = "parameters.frequency"
values = [0.2, 0.3, 0.4]
```

Optional `store` names what each point keeps beside its quantities and expectations:

| Base | `store` | Kept |
|---|---|---|
| Spectrum | `"quantities"` | Nothing more |
| | `"energies"` (default) | The `levels` lowest energies |
| | `"eigenvectors"` | Those energies, their states in the basis `result.toml` names, and, where that is a product basis, the bare product energies |
| Dynamics | `"final"` (default) | The final state |
| | `"all"` | Every saved state |

Checks cover what is stored. Segments need `"all"` and spectral refinement needs energies;
otherwise they are inapplicable, with the reason. With `"final"`, QuTiP keeps only the last
state while solving; other engines return every state, and a Python quantity needs them, so
the job drops them at the end of the point.

Axis IDs and targets are unique. Values are finite and distinct, and the last
axis varies fastest. Targets name declared scalar fields: `parameters.NAME`
(`parameters.q.EJ` for parameter `EJ` in the file subsystem `q` references),
`evolution.drive_amplitudes_ghz.NAME`,
`evolution.carriers.NAME.frequency_ghz`, or
`evolution.frame.frequencies_ghz.SUBSYSTEM`. A parameter must already appear in
the base's `[parameters]` overrides and be declared by its system.

Optional `[axes.linked_values]` maps other targets to a list of the same length,
paired with that axis's values. The [readout sweep](../../examples/readout/dephasing.toml)
uses this for the carrier and frame frequencies at each `EJ`. It is explicit data,
with no expressions or automatic frequency updates. A target belongs to one axis.
Every point's effective model and plan are frozen before admission;
refinement retains that point's frequencies and initial-state meaning. The base is
built once at launch. Each point's declarations and values are checked there without
building it, so an unknown name, a wrong unit, an invalid value or a positive rate the
selected engine cannot evolve refuses the sweep.

```sh
entanglix sweep sweep.toml --dry-run
entanglix sweep sweep.toml
entanglix check research_runs/<system_id>/<run_id> integrity segments diagnostics
entanglix rerun research_runs/<system_id>/<run_id>
```

Points use the base's selected engine and device; a sweep rerun keeps the parent's
engine. The job reuses the subsystems its launch solved. It builds a circuit whose values
are swept once, or once in each worker, and sets the values in it; a subsystem whose
values are unchanged is not diagonalized again. What the sweep stores remains in
per-point artifacts. A point
publishes its array archive first and then its atomic result. `read-run` shows
completed points while the run is active or interrupted. No aggregate result
establishes completion until the runner writes `FINISHED`. The aggregate archive holds a
grid of each quantity, of each observable's final expectation, and of each quantity's
smallest overlap (`overlap.<name>`). The result repeats the real grids with their extrema,
names the complex and array-valued ones in `archived_only`, and links plots: line plots for
one varying axis, heatmaps for two, and point-order plots for larger grids or a single
point; a complex grid is plotted by magnitude. No scientific diagnostic runs unless
requested.

Points run one at a time unless the sweep declares `workers = N`, for device `cpu`, or
`batch`, for device `cuda`. A sweep declares only one of them.

With `workers`, N processes compute points, or one per point if there are fewer, each with
its own model. Points finish in any order, and values agree within numerical precision.
Each worker adds memory, and more workers can be slower than fewer, so try a modest
number first. `result.toml` records `workers`, and `threads_per_worker` when there are
several: the limit set for BLAS and OpenMP libraries in each worker. JAX can create
additional threads. A worker that ends unexpectedly, as when memory runs out, ends the
sweep `failed`. After an error that ends the sweep, points already given to a worker
finish and no other starts.

With `batch = N`, the GPU solves the next N points in grid order in one call. Spectra
need nothing more. Dynamics need dynamiqs, so the base names `engine = "dynamiqs"`; the
launch refuses other engines. Small models gain most. Values agree with separate solves
within numerical precision, except for spectral levels that lie [very close
together](#specification). In dynamics, each point takes its own number of steps, and
points where a loss rate is zero are solved apart from those where it is not. With
`jax-davidson`, the points of a batch share their rounds until the last one has
converged. JAX compiles once for a batch size, so a smaller batch is filled up with
copies of a point, whose results are dropped. `batch` has no effect where construction
has already solved every point.

With `batch = "auto"`, the engine chooses N when the job starts: enough points to keep the
GPU busy, as far as they should fit in its memory, in equal batches. It gives about:

| Points | 30 states | 150 states | 1,000 states | 10,000 states |
|---|---|---|---|---|
| Density matrices | 1,100 | 44 | 1 | 1 |
| Kets and spectra | 33,000 | 6,700 | 1,000 | 100 |

The choice rests on estimates from the base, so give a number where another one works
better. A large ket model needs one if its base has a coupling at zero: the operators of the
other points then take more memory than the base shows.

A batch is solved once. A point whose spectrum does not converge, or whose evolution does
not finish within `max_steps`, is recorded as failed, and the others keep their results. A
batch ends with its slowest point, so a failing point holds up the others until it reaches
its limit. Where points of a dynamics sweep may fail, a lower `max_steps` in the base
shortens the wait, but it must leave enough steps for the good points. If the whole batch
fails, as when memory runs out, the sweep ends `failed`
with its finished points readable, and a smaller N may fit. The sweep's `result.toml`
records N as `batch`, and each point's record how many of the sweep's points were solved in
its call.

A point that fails in building or solving is recorded and the sweep continues. Its
grid entry is `nan` in `result.toml` and the array archive, and `null` in `read-run`
and MCP replies. `result.toml` lists it under `failed_points` with its index,
coordinate and error, and the traceback is in the run log. The run ends `completed`,
or `failed` if every point fails; a job that stops early keeps the runner's outcome,
`failed` or `aborted`. A changed frozen input or engine detected while processing a
point is not a point failure: the sweep ends `failed`, with its finished points
readable. A file edited after its point's final digest check is detected by a later
check or staging request. The launch result and `read-run` show `failed_count` beside
the status. Failed points are not investigated further unless requested.

An unavailable quantity is not a failed point. Its grid entry is empty in the same way, the
point's other values stand, and `result.toml` lists it under `unavailable` with its index,
coordinate and reason.

On request, integrity and diagnostics cover every retained dynamic point, and no
check covers a failed one. Segments
and spectral refinement select at most eight points: corners first, then ranked
truncation warnings when `diagnostics` is requested in the same check run. Selection and ties are deterministic
in grid order. A failed point is never selected, and a check left without a point is
inapplicable. Listings describe the checks once using the base; reports
record the actual selection. Every warning is reported, and uncovered
warning points are identified without expanding the bound. If corners alone exceed
eight, the sweep still runs; the bounded checks are inapplicable. Other checks remain
available. Reports list each checked and uncovered point, local windows, reasons,
residuals and tolerances. Passing sampled checks makes no convergence claim at
unsampled points or about whole-window/RWA accuracy.

A sweep-level `timeout_seconds` covers the whole job, including imports and all points;
the base's single-simulation timeout does not apply separately at each point.
Cancellation and runner-loss recovery use the existing run lifecycle. `rerun` on a sweep
checks frozen input digests, recomputes the entire grid with current code/environment,
and reports provenance matches against its parent. To explore a narrower or finer
grid, copy and edit the specs and launch with `--parent-run ID`. Partial points are
retained for inspection; replay does not resume them. Checks remain separate commands.
