# Python interface

Use Python for work that the files do not cover: inspecting a model in a session, a numerical experiment in an [authored script](runs.md#your-own-script), or a derivative with respect to a drive. Results from a session have no run record.

An installation's Python is the one named in a project's Entanglix MCP entry. Session work runs on CPU, with QuTiP. dynamiqs and JAX are installed for jobs only, so use them in an authored script, which runs on CPU too. For a GPU, use a [simulation, sweep](protocols.md) or [control solve](control.md).

## Load a model

```python
from entanglix.models import load_system

system = load_system("readout.toml", parameters={"q.EJ": 14.5})
```

`parameters` sets declared parameters, as a job's `[parameters]` does. The result has:

| Attribute | Content |
|---|---|
| `hamiltonian_ghz` | The Hamiltonian, a QuTiP operator in the kept basis |
| `operators` | Dimensionless operators by name, such as `"q.charge"` |
| `drives`, `dissipators` | The declared drives, and each loss operator without √γ together with its rate |
| `dimensions`, `subsystem_ids`, `basis` | The tensor structure |
| `hamiltonian_terms`, `operator_terms`, `drive_terms`, `dissipator_terms` | The same operators as sums of tensor terms |
| `charge_basis_vectors` | For a circuit with one periodic coordinate, its states in the charge basis |
| `provenance` | Converted energies, offsets, flux loops and file digests |

A full matrix is formed when you first read it, and `.full()` gives it as a NumPy array. A `TensorTerm` is a coefficient with one matrix per subsystem, or `None` for an identity. Large models are best used through their terms.

`load_circuit("transmon.toml")`, from the same module, returns the scqubits `Circuit` instead. Loading a circuit or constructor needs scqubits' unit setting to be GHz, which is its default.

For energies and labels, see `solve_spectrum` in the modeling skill.

## Evolve a state

```python
# evolve.py
import numpy as np

from entanglix.engines import EvolutionInput, QuTiPIntegrator
from entanglix.models import TensorTerm, load_system

system = load_system("two-level.toml")
excited = (TensorTerm(1, (np.diag([0.0, 1.0]),)),)
request = EvolutionInput(
    initial_state=np.array([0, 1]),
    times_ns=np.linspace(0, 100, 11),
    observables={"excited": excited},
)
result = QuTiPIntegrator().evolve(system, request)
population = result.expectations["excited"][-1].real  # exp(-1), for a rate of 0.01 per ns
```

`EvolutionInput` has the fields of a simulation's [`[evolution]`](protocols.md#dynamics), with the same units and conventions, plus:

- `observables`, each a sequence of tensor terms, such as `system.operator_terms["r.number"]`;
- `carriers` as `Carrier(frequency_ghz, phase_rad)`, and `frame` as `RotatingFrame(frequencies_ghz, rwa=True)`;
- `kets=True` for the Schrödinger equation. Otherwise a ket evolves as a density matrix;
- `final_only=True` if you need only the last state.

The result has `times_ns`, `states`, `expectations`, `dimensions`, and the engine, its method, device and diagnostics.

An observable without a short sum of terms, such as the projector on a dressed state, is better computed from the returned states.

| Engine | Class | Method |
|---|---|---|
| QuTiP, on CPU | `entanglix.engines.QuTiPIntegrator()` | `vern9` |
| cuDensityMat, on CUDA | `entanglix.engines.cudensitymat.CuQuantumIntegrator()` | `CuVern7` |
| dynamiqs | `entanglix.engines.dynamiqs_jax.DynamiqsIntegrator(device_kind="cpu")`, or `"gpu"` | `Tsit5` |

The GPU engines work in double precision. If JAX shares a GPU with another library, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before it starts.

`select_engine` in `entanglix.engines.selection` applies the [order of engines](protocols.md#engines) without starting a job.

## Differentiate with respect to a drive

JAX is not in the session's Python, so this is a [script that runs as a job](runs.md#your-own-script):

```python
# gradient.py
import os
from pathlib import Path

import jax
import numpy as np

from entanglix.engines import EvolutionInput
from entanglix.engines.dynamiqs_jax import DynamiqsIntegrator
from entanglix.models import TensorTerm, load_system
from entanglix.runner import publish_toml

jax.config.update("jax_enable_x64", True)
system = load_system(os.environ["ENTANGLIX_SYSTEM_SPEC"])
excited = (TensorTerm(1, (np.diag([0.0, 1.0]),)),)
request = EvolutionInput(np.array([1, 0]), np.linspace(0, 2, 5), {"excited": excited})
engine = DynamiqsIntegrator(device_kind="cpu")


def population(amplitude):
    result = engine.evolve_jax(system, request, drive_amplitudes_ghz={"x_drive": amplitude})
    return result.expectations["excited"][-1].real


value, derivative = jax.value_and_grad(population)(0.1)  # per GHz
metrics = {"population": float(value), "derivative_per_ghz": float(derivative)}
result = {"engine": "dynamiqs", "metrics": metrics}
publish_toml(Path(os.environ["ENTANGLIX_RUN_DIR"]) / "result.toml", result, replace=True)
```

```sh
entanglix run-script gradient.py --system two-level.toml
```

- Build the model and the request outside the function that you differentiate.
- An amplitude is a real number, or an array with one value per output interval. It replaces the one in the request. A frame, if there is one, stays fixed.
- Only the evolution is differentiated, not the construction of the model.
- If the state does not change in an undriven interval, the solver takes few steps there, and the derivative with respect to that interval's amplitude can be less accurate. Compare it with a finite difference, or use shorter intervals.

## Add your own engine or solver

A plugin is a Python package that registers an engine for dynamics or a [control solver](control.md). An installation adds it to the environment of its jobs:

```bash
entanglix plugins add PATH       # a project directory with a pyproject.toml, or a wheel
entanglix plugins                # what is installed, and what it registers
entanglix plugins remove NAME
```

A small project with its code in `src/my_integrator/` is enough:

```toml
[project]
name = "my-integrator"
version = "0.1.0"
dependencies = ["numpy"]

[project.entry-points."entanglix.integrators"]
my-integrator = "my_integrator:Engine"

[build-system]
requires = ["uv_build>=0.12,<0.13"]
build-backend = "uv_build"
```

`Engine` returns an object with two methods. `evolve(system, request)` returns an `EvolutionResult`, and `capabilities()` an `EngineCapabilities`, which states the name, the device, and whether the engine handles losses and kets. Both types are in `entanglix.engines`. Entanglix checks these, and uses plugin engines for runs without gradients and batches. Control solvers register under `entanglix.solvers`.

- **Names** must differ from the built-in engines and from each other.
- **After editing the code,** run `plugins add` again. It reinstalls the plugin, and dependencies that it declares as local folders.
- **Imports** must come from the plugin or its declared dependencies, because a run records installed packages only.
- **Versions:** a plugin cannot replace a package that Entanglix pins. Launches are refused until the plugin accepts the pinned version. Packages installed in editable mode are refused too.
- Plugins can change only while no launch or job uses the installation.

In a source checkout, install a plugin with `uv pip install --python .venv-runner/bin/python PATH` after the first launch.
