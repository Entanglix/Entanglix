"""dynamiqs/JAX evolution; optional imports stay inside the adapter."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

import numpy as np

from entanglix.engines.frames import prepare_dynamics
from entanglix.evolution import (
    EngineCapabilities,
    EvolutionInput,
    EvolutionInputError,
    EvolutionResult,
    normalize_input,
)
from entanglix.models import ConstructedSystem, full_matrix


@dataclass(frozen=True)
class JaxEvolutionResult:
    """Device arrays that preserve differentiation through drive amplitudes."""

    times_ns: np.ndarray
    states: Any
    expectations: dict[str, Any]
    dimensions: tuple[int, ...]
    device: str
    diagnostics: dict[str, object]


@cache
def _compiled_evolution():
    import jax

    return jax.jit(_evolve, static_argnames=("carrier_mask", "kets"))


def _evolve(state, base, drives, collapse, controls, times, carriers, method, carrier_mask, kets):
    import dynamiqs as dq
    import jax
    import jax.numpy as jnp

    def hamiltonian(values):
        total = base
        for index, (value, operator) in enumerate(zip(values, drives, strict=True)):
            if carrier_mask[index]:
                frequency, phase = carriers[index]

                def coefficient(t, value=value, frequency=frequency, phase=phase):
                    return value * jnp.cos(2 * jnp.pi * frequency * t + phase)

                total = total + dq.modulated(coefficient, operator)
            else:
                total = total + value * operator
        return total

    def solve(values, state, times):
        options = {"method": method, "progress_meter": False}
        if kets:
            return dq.sesolve(hamiltonian(values), state, times, **options).states
        return dq.mesolve(hamiltonian(values), collapse, state, times, **options).states

    if any(value.ndim for value in controls):

        def step(raw, inputs):
            start, end, interval_values = inputs
            selected = iter(interval_values)
            values = tuple(next(selected) if value.ndim else value for value in controls)
            solved = solve(values, dq.asqarray(raw, dims=state.dims), jnp.stack([start, end]))
            raw = solved[-1].to_jax()
            return raw, raw

        initial = state.to_jax()
        _, states = jax.lax.scan(
            step,
            initial,
            (times[:-1], times[1:], tuple(value for value in controls if value.ndim)),
        )
        return jnp.concatenate([initial[None], states])
    return solve(controls, state, times).to_jax()


def _qarrays(operators, dimensions):
    """QuTiP operators for dynamiqs: by diagonals when QuTiP stores all of them sparse, else dense.

    One dense operator would make dynamiqs convert the rest, with a warning each time.
    """
    import dynamiqs as dq
    from qutip.core.data import Dense

    if any(isinstance(operator.data, Dense) for operator in operators):
        return [dq.asqarray(operator.full(), dims=dimensions) for operator in operators]
    arrays = []
    for operator in operators:
        # Passed one by one: dynamiqs forms the dense matrix of a QuTiP operator first.
        stored = operator.to("Dia").data.as_scipy()
        size = stored.shape[0]
        diagonals = {
            int(offset): values[max(offset, 0) : size + min(offset, 0)]
            for offset, values in zip(stored.offsets, stored.data)
        }
        # A zero operator stores no diagonal, and dynamiqs needs one.
        diagonals = diagonals or {0: np.zeros(size, dtype=complex)}
        arrays.append(dq.sparsedia_from_dict(diagonals, dims=dimensions))
    return arrays


class DynamiqsIntegrator:
    def __init__(self, device_kind: Literal["cpu", "gpu"] = "gpu", device_id: int = 0) -> None:
        self.device_kind = device_kind
        self.device_id = device_id

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            "dynamiqs", "cuda" if self.device_kind == "gpu" else "cpu", True, True, kets=True
        )

    def evolve(self, system: ConstructedSystem, request: EvolutionInput) -> EvolutionResult:
        result = self.evolve_jax(system, request)
        return EvolutionResult(
            times_ns=result.times_ns,
            states=tuple(np.asarray(result.states)),
            expectations={
                name: np.real_if_close(np.asarray(v)) for name, v in result.expectations.items()
            },
            dimensions=result.dimensions,
            engine="dynamiqs",
            method="Tsit5",
            dtype="complex128",
            device=result.device,
            diagnostics=result.diagnostics,
        )

    def evolve_jax(
        self,
        system: ConstructedSystem,
        request: EvolutionInput,
        *,
        drive_amplitudes_ghz: dict[str, Any] | None = None,
    ) -> JaxEvolutionResult:
        """Evolve with JAX controls; model construction and request validation stay outside autodiff."""
        normalized = normalize_input(system, request)
        prepared = prepare_dynamics(system, normalized)
        try:
            import jax
            import jax.numpy as jnp

            jax.config.update("jax_enable_x64", True)
            import dynamiqs as dq
        except ImportError as exc:
            raise RuntimeError("install the differentiable extra to use dynamiqs") from exc

        dq.set_precision("double")
        try:
            device = jax.devices(self.device_kind)[self.device_id]
        except (IndexError, RuntimeError) as exc:
            raise RuntimeError(
                f"no {self.device_kind} device {self.device_id} is available"
            ) from exc

        with jax.default_device(device):
            controls = {}
            for name, amplitude in {
                **normalized.drive_amplitudes_ghz,
                **(drive_amplitudes_ghz or {}),
            }.items():
                if name not in system.drive_terms:
                    raise EvolutionInputError(
                        f"unknown drive {name!r}; available: {sorted(system.drive_terms)}"
                    )
                value = jnp.asarray(amplitude)
                if value.dtype.kind not in "iuf" or value.shape not in (
                    (),
                    (len(normalized.times_ns) - 1,),
                ):
                    raise EvolutionInputError(
                        f"drive {name!r} must be real and scalar or one value per output interval"
                    )
                if not isinstance(value, jax.core.Tracer) and not np.all(
                    np.isfinite(np.asarray(value))
                ):
                    raise EvolutionInputError(f"drive {name!r} amplitude must be finite")
                controls[name] = value.astype(jnp.float64)
            piecewise = any(value.ndim == 1 for value in controls.values())
            initial = prepared.initial_state(normalized)
            state = dq.asqarray(
                initial[:, None] if request.kets else initial, dims=system.dimensions
            )
            names = sorted(controls)
            if normalized.frame is None:
                base = system.hamiltonian_ghz
            else:
                base = full_matrix(prepared.hamiltonian, system.dimensions)
            drives = [full_matrix(prepared.drives[name], system.dimensions) for name in names]
            base_hamiltonian, *operators = _qarrays(
                [
                    *(2 * np.pi * operator for operator in (base, *drives)),
                    *(full_matrix(terms, system.dimensions) for terms in prepared.collapse),
                ],
                system.dimensions,
            )

            method = dq.method.Tsit5(
                atol=normalized.atol, rtol=normalized.rtol, max_steps=normalized.max_steps
            )
            carriers = [
                normalized.carriers.get(name) if normalized.frame is None else None
                for name in names
            ]
            raw = _compiled_evolution()(
                state,
                base_hamiltonian,
                tuple(operators[: len(names)]),
                tuple(operators[len(names) :]),
                tuple(controls[name] for name in names),
                jnp.asarray(normalized.times_ns),
                jnp.asarray(
                    [
                        (carrier.frequency_ghz, carrier.phase_rad) if carrier else (0.0, 0.0)
                        for carrier in carriers
                    ]
                ).reshape(len(names), 2),
                method,
                carrier_mask=tuple(carrier is not None for carrier in carriers),
                kets=request.kets,
            )
            if request.kets:
                raw = raw[..., 0]
            if str(raw.dtype) != "complex128":
                raise RuntimeError("dynamiqs returned states with the wrong dtype")
            if not isinstance(raw, jax.core.Tracer):
                raw.block_until_ready()
                if any(item != device for item in raw.devices()):
                    raise RuntimeError("dynamiqs returned states on the wrong device")
            raw = prepared.lab_states(raw, normalized.times_ns, xp=jnp)
            formula = ("ti,ij,tj->t", raw.conj()) if request.kets else ("ij,tji->t",)
            expectations = {
                name: jnp.einsum(*formula, jnp.asarray(operator), raw)
                for name, operator in normalized.observables.items()
            }
        return JaxEvolutionResult(
            times_ns=normalized.times_ns,
            states=raw,
            expectations=expectations,
            dimensions=system.dimensions,
            device=str(device),
            diagnostics={
                "segments": len(normalized.times_ns) - 1 if piecewise else 1,
                "max_steps": normalized.max_steps,
                "step_limit_scope": "per_solve",
                "device_kind": device.device_kind,
                **prepared.diagnostics,
            },
        )
