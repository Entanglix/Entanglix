"""cuDensityMat evolution and spectra through qutip-cuquantum; imported only when requested."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import replace

import numpy as np

from entanglix.engines.frames import prepare_dynamics
from entanglix.evolution import (
    EngineCapabilities,
    EvolutionInput,
    EvolutionResult,
    expectations,
    normalize_input,
)
from entanglix.models import ConstructedSystem


def _operator(terms, dimensions, scale=1.0):
    """A sum of tensor terms as a QuTiP operator, which holds their factors without identities."""
    import qutip as qt
    from qutip_cuquantum.operator import CuOperator, ProdTerm, Term
    from qutip_cuquantum.utils import Transform

    data = CuOperator(hilbert_dims=tuple(dimensions))
    data.terms = [
        Term(
            [
                ProdTerm(qt.core.data.Dense(factor), (mode,), Transform.DIRECT)
                for mode, factor in enumerate(term.factors)
                if factor is not None
            ],
            complex(scale * term.coefficient_ghz),
        )
        for term in terms
    ]
    return qt.Qobj(data, dims=[list(dimensions)] * 2, copy=False)


def _hamiltonian(prepared, normalized, dimensions):
    """In rad/ns, with the drives in use. Those that change in time read their interval."""
    import qutip as qt

    base, timed = list(prepared.hamiltonian), []
    for name, amplitude in normalized.drive_amplitudes_ghz.items():
        terms, carrier = prepared.drives[name], prepared.carriers.get(name)
        if not np.any(amplitude):
            continue
        if carrier is None and np.ndim(amplitude) == 0:
            base += [
                replace(term, coefficient_ghz=amplitude * term.coefficient_ghz) for term in terms
            ]
            continue
        amplitudes = np.broadcast_to(amplitude, len(normalized.times_ns) - 1)

        def value(t, interval, amplitudes=amplitudes, carrier=carrier):
            if carrier is None:
                return amplitudes[interval]
            angle = 2 * math.pi * carrier.frequency_ghz * t + carrier.phase_rad
            return amplitudes[interval] * math.cos(angle)

        timed.append(
            [
                _operator(terms, dimensions, 2 * np.pi),
                qt.coefficient(value, args={"interval": 0}),
            ]
        )
    # Compressing would compare the operators as full matrices.
    return qt.QobjEvo([_operator(base, dimensions, 2 * np.pi), *timed], compress=False)


def lowest_states(system: ConstructedSystem, levels: int, states: bool = True):
    """A model's lowest ``levels`` energies, and their states in columns or None.

    Raises where the solver does not converge.
    """
    import scqubits as scq
    from scqubits.core.diag import esys_cuquantum, evals_cuquantum

    # With scqubits' defaults, many solves for few levels of a large model do not converge. The
    # ratio gives 80 vectors where they fit, and at least 5 for every level.
    fit = (math.prod(system.dimensions) - 1) // (2 * levels)
    scq.settings.CUQUANTUM_MAX_BUFFER_RATIO = max(5, min(math.ceil(80 / levels), fit))
    scq.settings.CUQUANTUM_MAX_RESTARTS = 1000
    hamiltonian = _operator(system.hamiltonian_terms, system.dimensions)
    if not states:
        return evals_cuquantum(hamiltonian, levels), None
    energies, vectors = esys_cuquantum(hamiltonian, levels)
    return energies, np.column_stack([vector.full() for vector in vectors])


@contextmanager
def _solving_on(workspace):
    """The QuTiP settings of a solve, for its duration.

    `CuQuantumBackend` and `CoreOptions` can also switch the default data type, which this adapter
    does not need: QuTiP then rebuilds all its dispatch tables, twice for every solve.
    """
    import qutip as qt

    core, gpu = qt.settings.core, qt.settings.cuDensity
    previous = core["auto_real_casting"], gpu["ctx"]
    core["auto_real_casting"], gpu["ctx"] = False, workspace
    try:
        yield
    finally:
        core["auto_real_casting"], gpu["ctx"] = previous


class CuQuantumIntegrator:
    """An engine whose solves share one GPU workspace; each builds and records its own solver."""

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = device_id
        self._workspace = None

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities("cudensitymat", "cuda", True, False, kets=True)

    def evolve(self, system: ConstructedSystem, request: EvolutionInput) -> EvolutionResult:
        normalized = normalize_input(system, request)
        prepared = prepare_dynamics(system, normalized)
        try:
            import cupy as cp
            import qutip as qt
            import qutip_cuquantum as qcu
            from cuquantum.densitymat import WorkStream
        except ImportError as exc:
            raise RuntimeError("install the cuquantum extra to use cuDensityMat") from exc

        times, dimensions = normalized.times_ns, system.dimensions
        device = cp.cuda.Device(self.device_id)
        self._workspace = self._workspace or WorkStream(device_id=self.device_id)
        with device, _solving_on(self._workspace):
            properties = cp.cuda.runtime.getDeviceProperties(self.device_id)
            observables = {
                name: [
                    replace(
                        term,
                        factors=[
                            None if item is None else cp.asarray(item) for item in term.factors
                        ],
                    )
                    for term in terms
                ]
                for name, terms in normalized.observables.items()
            }
            states, values = [], {name: [] for name in observables}

            def record(t, state):
                # Only the states asked for leave the GPU.
                array = state.data.to_cupy()
                array = array[:, 0] if request.kets else array
                [lab] = prepared.lab_states(array[None], [t], xp=cp)
                for name, terms in observables.items():
                    values[name].append(expectations(terms, lab[None], dimensions, xp=cp))
                if not request.final_only or t == times[-1]:
                    states.append(cp.asnumpy(lab))

            hamiltonian = _hamiltonian(prepared, normalized, dimensions)
            options = {
                "method": "CuVern7",
                "rtol": normalized.rtol,
                "atol": normalized.atol,
                "nsteps": normalized.max_steps,
                "normalize_output": False,
            }
            if request.kets:
                solver = qt.SESolver(hamiltonian, options=options)
            else:
                collapse = [_operator(terms, dimensions) for terms in prepared.collapse]
                # Given a Hamiltonian, MESolver would compress the Liouvillian it builds.
                generator = -1j * (qt.spre(hamiltonian) - qt.spost(hamiltonian.dag()))
                solver = qt.MESolver(generator, collapse, options=options)
            initial = qt.Qobj(
                qcu.CuState(cp.asarray(prepared.initial_state(normalized)), dimensions),
                dims=[list(dimensions), [1] if request.kets else list(dimensions)],
                copy=False,
            )
            solver.start(initial, times[0])
            record(times[0], initial)
            for interval, t in enumerate(times[1:]):
                # New arguments restart the solver, with the operator that it has.
                args = {"interval": interval} if normalized.piecewise and interval else None
                record(t, solver.step(t, args=args, copy=False))
            return EvolutionResult(
                times_ns=times,
                states=tuple(states),
                expectations={
                    name: np.real_if_close(cp.asnumpy(cp.concatenate(items)))
                    for name, items in values.items()
                },
                dimensions=dimensions,
                engine="cudensitymat",
                method="CuVern7",
                dtype=str(states[-1].dtype),
                device=f"cuda:{self.device_id}",
                diagnostics={
                    "segments": len(times) - 1 if normalized.piecewise else 1,
                    "max_steps": normalized.max_steps,
                    "step_limit_scope": "per_output_interval",
                    "state_storage": "CuState",
                    "gpu_name": properties["name"].decode(),
                    "compute_capability": f"{properties['major']}.{properties['minor']}",
                    **prepared.diagnostics,
                },
            )
