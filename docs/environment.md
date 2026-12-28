# GPU Environment

Initial compatibility was demonstrated on 2026-09-29 with Python 3.13.12 and both GPU dynamics stacks. Reference-size dynamics, drive gradients, storage selection, and numerical refinement passed on this workstation on 2026-09-30. The project locks the optional cuDensityMat and dynamiqs dependencies. Validation covers the bundled fixtures; it makes no performance or arbitrary-system accuracy claim.

## Observed workstation and packages

| Component | Observed value |
|---|---|
| OS / architecture / kernel | Linux / x86_64 / `7.0.0-56-generic` |
| GPU | NVIDIA GeForce RTX 5090, compute capability 12.0 |
| GPU memory reported by NVIDIA-SMI | 32607 MiB |
| NVIDIA driver | 595.112.07 |
| Loaded CUDA runtime / driver API | 13.5 / 13.2 |
| Python | 3.13.12 |
| QuTiP / qutip-cuquantum | 5.4.0 / 0.3.0.dev6+960a649 |
| cuquantum-python-cu13 / cudensitymat-cu13 | 26.12.0 / 0.8.0 |
| cupy-cuda13x | 14.3.0 |
| dynamiqs | 0.3.7 |
| JAX / jaxlib / CUDA plugin / CUDA PJRT | 0.12.2 |
| NumPy / SciPy | 2.5.3 / 1.18.1 |

The driver API value and loaded runtime identify different components. The initial compatibility probe used a disposable environment with `qutip-cuquantum[cuda12]` and `jax[cuda12]`; its full package snapshot is [m1_gpu.requirements.txt](../tests/probes/m1_gpu.requirements.txt). The project extras `cuquantum`, `differentiable-cuda`, and CPU-only `differentiable` are now resolved in `uv.lock`; an installation's base includes `differentiable`, and its GPU component adds the other two. The compatibility tests below use exact syncs, so stray installed packages cannot influence them; runner jobs keep the plugins a user installs ([plugins](operations/python.md#add-your-own-engine-or-solver)).

The GPU extras use CUDA 13 wheels, which need a Turing or newer GPU and NVIDIA driver 580 or newer. The wheels include the CUDA libraries, so no CUDA toolkit has to be installed.

## Compatibility result

The [probe](../tests/probes/m1_gpu.py) evolves an initially excited two-level system with `H = 2π × diag(0, 0.2) rad/ns` and `L = sqrt(0.01/ns) × |0><1|`. Eleven output times cover 0–50 ns. The excited-state population must agree with `exp(-0.01 × t)` within `1e-7`; the final trace error must be at most `1e-9`. Both engines use complex128 states, `rtol = 1e-9`, and `atol = 1e-11`.

| Engine / method | Maximum population error | Final trace error | Device evidence |
|---|---|---|---|
| cuDensityMat through qutip-cuquantum / CuVern7 | `9.7244e-13` | `0` | `CuState` backed by a CuPy array on CUDA device 0; RTX 5090 identity queried |
| dynamiqs / Tsit5 | `1.0738e-10` | `0` | Returned complex128 state arrays on `cuda:0`; RTX 5090 identity queried |

[The retained JSON result](../tests/probes/m1_gpu_results.json) records all installed package versions, device identities, times, populations, solver settings, residuals, and execution timestamp for the initial probe. The engines ran sequentially in separate processes.

The [cuDensityMat](../tests/test_engine_cuquantum.py) and [dynamiqs](../tests/test_engine_dynamiqs.py) adapter suites passed on the RTX 5090. The [acceptance matrix](../tests/test_engine_acceptance.py) adds two-level, oscillator, and populated qubit–resonator evolution with constant and interval-valued controls, loss-disabled comparisons, independent Lindblad exponentials, and integration refinement. CPU QuTiP, CPU dynamiqs, and both CUDA adapters pass the same numerical limits. Separate oscillator/composite truncation refinements and scalar/piecewise nonzero drive gradients also pass. Complex coherences and seeded random complex initial states exercise state layout.

[Retained acceptance results](../tests/probes/m1_acceptance_results.json) contain exact commands, test counts, per-case residuals, package/device observations, lockfile digest, and source snapshots identified by each run. The largest state-reference residual is approximately `3.7e-8`, and the largest integration-refinement change is `3.4e-8`, below the `1e-7` limits. The lowest tested density-matrix eigenvalue is approximately `-7.1e-10`, above the `-1e-8` floor. [The numerical reference](#numerical-checks-for-the-bundled-models) owns thresholds and rationale; [the selection policy](operations/protocols.md#engines) owns engine choice by spec, user default and built-in rule, and its refusals. No harness dimension cap or pre-launch memory estimate is imposed.

After a test run, the [results collector](../tests/probes/collect_m1_acceptance.py) appends its JUnit counts and properties while retaining earlier runs and source snapshots. Run it before changing the tested sources: `python tests/probes/collect_m1_acceptance.py --junit new-run /tmp/report.xml 'exact test command'`. Generate the XML with `-o junit_family=legacy --junitxml=/tmp/report.xml` to retain numerical properties. Repeated `--junit` arguments collect multiple runs.

cuDensityMat tests compare evolved states with QuTiP below `1e-7` for diagonal, narrow-band, and dense operators, and compare factorized composites with the CPU and exact references. They do not measure a performance crossover.

Run the GPU adapter tests in separate processes after exact synchronization of both extras:

```sh
uv sync --locked --exact --extra cuquantum --extra differentiable-cuda
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --locked --exact --extra cuquantum --extra differentiable-cuda pytest -q tests/test_engine_cuquantum.py tests/test_engine_acceptance.py -k 'not dynamiqs' -m gpu --require-gpu
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda,cpu uv run --locked --exact --extra cuquantum --extra differentiable-cuda pytest -q tests/test_engine_dynamiqs.py tests/test_spectrum_jax.py tests/test_engine_acceptance.py -k 'dynamiqs or spectrum_jax' -m gpu --require-gpu
```

For CPU acceptance, use `uv run --locked --exact pytest -q`. The CPU-only optional lane uses `JAX_PLATFORMS=cpu uv run --locked --exact --extra differentiable pytest -q tests/test_engine_dynamiqs.py tests/test_spectrum_jax.py tests/test_engine_acceptance.py -m 'not gpu' -k 'dynamiqs or spectrum_jax or gradient'`. These exact runs keep GPU extras out of the CPU environment. `--require-gpu` turns missing devices and skipped GPU tests into failures. The GPU suites assert the engine and actual device identity; this workstation reports an RTX 5090. [Loss comparisons](../examples/dynamics_reference.py) and [differentiable evolution](../examples/differentiable_reference.py) provide runnable examples.

## Runner GPU environment check

The [runner environment test](../tests/test_gpu_environment.py) passes on the RTX 5090 in a separate exact test environment with both GPU extras. It matches device UUID `GPU-f2a6e8aa-b32b-ae8e-6dc6-03612dd6b829` and observes driver `595.112.07`, loaded CUDA `13.5.0` and native cuDensityMat `0.8.0`, with no memory estimate. The [GPU report](../tests/probes/m2_simulation_gpu.xml) retains the device observations and environment hash of an earlier run on CUDA 12. This records pre-dispatch environment compatibility.

Run this check alone in a separate exact environment without reshaping the development or CPU runner environment:

```sh
UV_PROJECT_ENVIRONMENT=/var/tmp/entanglix-gpu-test uv run --locked --exact --extra cuquantum --extra differentiable-cuda pytest -q tests/test_gpu_environment.py -m gpu --require-gpu
```

The CPU cases in the same test file exercise missing dependencies, driver/library failures, invisible devices, and environment identity independent of memory availability. The [run reference](operations/runs.md#environment-and-code) defines the API and recorded fields.

## Installation disk use

Observed on this workstation. A job environment with both GPU extras takes 5.6 GB, about 4.1 GB of it NVIDIA's CUDA libraries, which JAX and cuQuantum ship as wheels instead of using a system CUDA; this is why GPU engines are a separate component. In the [clean-install run](../tests/probes/clean_install_results.json), Entanglix's uv cache, `~/.local/share/entanglix/cache`, took 0.86 GB, a first version with the Piccolo component 3.7 GB (mostly its Julia and precompiled depot), and a second, base-only version 190 MB more, its unchanged packages hardlinked from the cache, which sits beside the versions on one filesystem. Removing the last version deletes the cache.

## Project session setup

With setup's project settings, Claude Code 2.1.318 and Codex 0.166.0 hide CUDA from session commands while jobs use the GPU. Started with the GPU visible, each session's shell found no CUDA device, and each completed one cuDensityMat job through MCP ([probe](../tests/probes/project_session.py), [results](../tests/probes/project_session_results.json)). The check covers non-interactive sessions, with Codex trusting the workspace explicitly and running without a device sandbox, and with Claude Code's tool calls allowed for the test. It makes no command-restriction claim.

To repeat the check, choose a fresh workspace outside the checkout and a GPU installation:

```sh
python tests/probes/project_session.py --installation /path/to/installed/version \
  --workspace /path/to/fresh/workspace --device GPU-UUID --output /tmp/project-session-results.json
```

## Reproduce GPU compatibility from a source checkout

Run where the NVIDIA driver and GPU device are accessible.

```sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
uv venv --python 3.13.12 /tmp/entanglix-gpu-probe/.venv
uv pip sync --python /tmp/entanglix-gpu-probe/.venv/bin/python \
  tests/probes/m1_gpu.requirements.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false \
  MPLCONFIGDIR=/tmp/entanglix-gpu-probe/matplotlib \
  JAX_PLATFORMS=cuda,cpu \
  /tmp/entanglix-gpu-probe/.venv/bin/python tests/probes/m1_gpu.py \
  --output /tmp/entanglix-gpu-probe/reproduced.json
```

Allow CPU devices for JAX host callbacks while explicitly checking GPU placement of the simulated states. `JAX_PLATFORMS=cuda` alone failed a dynamiqs callback in this probe. Disable JAX preallocation before initialization; each engine process releases its allocations when it exits. The Matplotlib cache uses a writable temporary directory.

## Numerical checks for the bundled models

The [carrier/frame tests](../tests/test_carriers_frames.py) compare analytic
carrier integrals, an independent lossy-oscillator ODE, phase-sensitive RWA evolution,
and a tensor-projected composite on CPU and CUDA. Their state and integration-refinement
limits are `1e-7` in Frobenius norm, with the existing `1e-8` physicality limits.
Carrier-gradient comparisons use QuTiP finite differences at `1e-3` and `1e-4 GHz`,
with relative limits `1e-3` and `1e-4`, respectively, and absolute `1e-6`. The
[readout example](../examples/readout/README.md) owns full-window frame bounds
and their metric-resolution limits. These limits are specific to that fixture;
segment tolerances do not bound whole-window or RWA error.

The CPU fixture tests compare constructed circuits with independently configured scqubits or analytic references. For the LC circuit at a fixed basis and shared eigenvector gauge, projected operator matrices use a relative Frobenius residual limit of `1e-12`, with an absolute floor of `1e-12` in the operator's units. Across separately constructed models, phase-invariant operator diagonals or magnitudes use absolute limits of `1e-8` for the junction, two-mode circuit, and transmon offset checks; the direct fluxonium constructor phase check uses `2e-8`. The fluxonium circuit/constructor signed `phase` and `sin_phase` checks use `1e-7`, above observed residuals of about `3.6e-8` and `2.2e-8`. Excitation energies compared with a direct reference use an absolute limit of `2e-8 GHz`; the fluxonium fixture's observed residual is about `1.55e-8 GHz` between separate circuit and constructor calculations. These limits check representation agreement at the same cutoff, not physical convergence.

The bundled fluxonium, two-mode, and qubit–resonator fixtures vary cutoff and retained levels separately where applicable. Accepted refinements shift the first four excitation energies by no more than `1e-5 GHz` and tested ground-state expectations by no more than `1e-6` in their declared dimensionless units. The fluxonium check includes signed `sin_phase`; smaller fluxonium and two-mode cutoffs deliberately fail the energy limit. These are acceptance limits for the included fixtures; a new system needs its own convergence study before treating its numerical outputs as stable.

The qubit–resonator evolution regression uses a seeded random complex initial ket, times from 0 to 10 ns at 1 ns spacing, and a dense `900×900` Lindblad generator built directly from the Hamiltonian and collapse operators. An exact 1 ns matrix exponential supplies the reference at each output. The maximum density-matrix Frobenius difference must be below `1e-7`, one tenth of the `1e-6` cross-engine comparison limit. QuTiP's `vern9` replaced Adams after Adams exceeded the comparison limit on this case despite `rtol = 1e-10` and `atol = 1e-12`. A diagonalization-based solver is not used as the default, so tolerance refinement continues to exercise numerical integration.

The [dynamics acceptance matrix](../tests/test_engine_acceptance.py) covers two-level decay/coherence/drives, oscillator decay/drives, and populated qubit–resonator decay/drives on all three engines. Dissipative cases use populated initial states and `γT = 0.1–1`; lossy outputs must differ from loss-disabled evolution by a Frobenius norm above `0.02`. Independent Lindblad exponentials use the authored constant or interval-valued drives. Each engine must agree with that reference below `1e-7` in density-matrix Frobenius norm and `1e-6` in dimensionless observables; pairwise engine differences are therefore bounded below the `1e-6` comparison limit. Trace and Hermiticity residuals must be below `1e-8`, and minimum density-matrix eigenvalues at least `-1e-8`, including loss-disabled outputs. Tightening `rtol/atol` from `1e-9/1e-11` to `1e-10/1e-12` and increasing the step ceiling from `200_000` to `400_000` must change states by less than `1e-7`.

Driven oscillator population changes must remain below `1e-6` when increasing from 6 to 8 Fock states; the intentionally insufficient 2-state basis exceeds that limit. Driven coupled-system photon populations must change by less than `1e-6` when refining the circuit cutoff, qubit levels, and resonator levels separately. The [gradient tests](../tests/test_engine_dynamiqs.py) check nonzero derivatives against QuTiP central differences at `1e-3` and `1e-4 GHz`, plus the analytic closed-system Rabi derivative; accepted derivative differences use `rtol = 1e-4`, `atol = 1e-6 expectation/GHz`. These limits apply to the bundled fixtures and do not establish accuracy for a physical device or an arbitrary new system.

The [dimension-64 agreement case](../tests/test_engine_acceptance.py) compares a short 8 × 8 composite evolution with a complex initial state and active loss across the engines at `1e-7` in state Frobenius norm and `1e-6` in observable values. The dimension-48 exact regression remains a separate engine test. These tested sizes do not impose a ceiling.
