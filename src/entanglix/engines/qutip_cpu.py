"""QuTiP CPU reference evolution."""

from __future__ import annotations

import numpy as np
import qutip as qt

from entanglix.engines.frames import prepare_dynamics
from entanglix.evolution import (
    EngineCapabilities,
    EvolutionInput,
    EvolutionResult,
    expectations,
    normalize_input,
)
from entanglix.models import ConstructedSystem, Formed, TensorTerm, full_matrix


def timed_hamiltonian(base, drives, amplitudes: dict[str, float], carriers) -> qt.QobjEvo:
    """Angular-frequency operators: constant drives join the base, carrier drives a cosine."""
    timed = [base]
    for name, amplitude in amplitudes.items():
        carrier = carriers.get(name)
        if carrier is None:
            timed[0] += amplitude * drives[name]
        else:

            def coefficient(t, amplitude=amplitude, carrier=carrier):
                return amplitude * np.cos(2 * np.pi * carrier.frequency_ghz * t + carrier.phase_rad)

            timed.append([drives[name], coefficient])
    return qt.QobjEvo(timed)


class QuTiPIntegrator:
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities("qutip-cpu", "cpu", True, False, kets=True)

    def evolve(self, system: ConstructedSystem, request: EvolutionInput) -> EvolutionResult:
        normalized = normalize_input(system, request)
        prepared = prepare_dynamics(system, normalized)
        dimensions = list(system.dimensions)
        qdims = [dimensions, dimensions]
        initial = prepared.initial_state(normalized)
        state = qt.Qobj(initial, dims=[dimensions, [1]] if request.kets else qdims)

        def formed(terms):
            return full_matrix(terms, system.dimensions)

        if normalized.frame is None:
            base, drives = system.hamiltonian_ghz, system.drives
        else:
            base, drives = formed(prepared.hamiltonian), Formed(formed, prepared.drives)
        # Sparse operators keep reference-size CPU solves practical without changing vern9.
        base_hamiltonian = 2 * np.pi * base.to("CSR")
        drives = {
            name: 2 * np.pi * drives[name].to("CSR") for name in normalized.drive_amplitudes_ghz
        }
        collapse = [formed(terms).to("CSR") for terms in prepared.collapse]
        # A rotating frame has already absorbed the carriers.
        carriers = normalized.carriers if normalized.frame is None else {}

        def hamiltonian(amplitudes: dict[str, float]):
            return timed_hamiltonian(base_hamiltonian, drives, amplitudes, carriers)

        options = {
            "method": "vern9",
            "rtol": normalized.rtol,
            "atol": normalized.atol,
            "nsteps": normalized.max_steps,
            "store_states": False,
            "store_final_state": True,
            "normalize_output": False,
        }
        states = []
        values = {name: [] for name in normalized.observables}

        def record(t, state):
            # QuTiP calls this at each output time, so only the states asked for are kept.
            array = state.full()
            [lab] = prepared.lab_states([array[:, 0] if request.kets else array], [t])
            for name, terms in normalized.observables.items():
                values[name].extend(expectations(terms, lab[None], system.dimensions))
            if request.final_only:
                states.clear()
            states.append(lab)

        def solve(amplitudes, state, times, e_ops):
            arguments = (hamiltonian(amplitudes), state, times)
            if request.kets:
                return qt.sesolve(*arguments, e_ops=e_ops, options=options).final_state
            return qt.mesolve(*arguments, c_ops=collapse, e_ops=e_ops, options=options).final_state

        times = normalized.times_ns
        if normalized.piecewise:
            # Restart at each boundary; the value on [t_i, t_{i+1}) is index i.
            record(times[0], state)
            for index in range(len(times) - 1):
                state = solve(
                    normalized.amplitudes_for_interval(index), state, times[index : index + 2], None
                )
                record(times[index + 1], state)
        else:
            solve(normalized.amplitudes_for_interval(0), state, times, record)
        return EvolutionResult(
            times_ns=normalized.times_ns,
            states=tuple(states),
            expectations={
                name: np.real_if_close(np.asarray(items)) for name, items in values.items()
            },
            dimensions=system.dimensions,
            engine="qutip-cpu",
            method="vern9",
            dtype="complex128",
            device="cpu",
            diagnostics={
                "segments": len(normalized.times_ns) - 1 if normalized.piecewise else 1,
                "max_steps": normalized.max_steps,
                "step_limit_scope": "per_output_interval",
                "operator_storage": "CSR",
                **prepared.diagnostics,
            },
        )


def evolve_cpu(
    system: ConstructedSystem,
    initial_state: np.ndarray,
    times_ns: np.ndarray,
    *,
    observables: dict[str, tuple[TensorTerm, ...]] | None = None,
    drive_amplitudes_ghz: dict[str, float | np.ndarray] | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_steps: int = 100_000,
    carriers=None,
    frame=None,
) -> EvolutionResult:
    """Evolve a small model on the CPU with constant or interval-valued drives."""
    return QuTiPIntegrator().evolve(
        system,
        EvolutionInput(
            initial_state,
            times_ns,
            observables or {},
            drive_amplitudes_ghz or {},
            rtol,
            atol,
            max_steps,
            carriers or {},
            frame,
        ),
    )
