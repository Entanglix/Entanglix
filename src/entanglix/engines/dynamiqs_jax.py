"""dynamiqs/JAX evolution; optional imports stay inside the adapter."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partial
from typing import Any, Literal

import numpy as np

from entanglix._jax import configured_jax
from entanglix.engines.frames import lab_states, prepare_dynamics
from entanglix.evolution import (
    EngineCapabilities,
    EvolutionInput,
    EvolutionInputError,
    EvolutionResult,
    expectations,
    normalize_input,
)
from entanglix.models import ConstructedSystem, TensorTerm, full_matrix


@dataclass(frozen=True)
class JaxEvolutionResult:
    """Device arrays that preserve differentiation through drive amplitudes."""

    times_ns: np.ndarray
    states: Any
    expectations: dict[str, Any]
    dimensions: tuple[int, ...]
    device: str
    diagnostics: dict[str, object]


# The numbers in the states of a batch that keep a GPU busy, measured on two GPUs.
FULL_GPU = 1_000_000


@cache
def _compiled_evolution(batched=False):
    import jax

    def evolve(*arguments, **fixed):
        solve = partial(_evolve, **fixed)
        if batched:
            # dynamiqs keeps its compiled solves. This callback, which saves nothing, keeps those
            # of a batch, whose failures return, apart from all others.
            solve = partial(solve, save_extra=lambda t, state: ())
            # The output times, the method and its limit are shared.
            solve = jax.vmap(solve, in_axes=(0, 0, 0, 0, 0, 0, None, None, None))
        return solve(*arguments)

    return jax.jit(evolve, static_argnames=("dimensions", "carrier_mask", "final_only"))


def _evolve(
    operators,
    state,
    controls,
    carriers,
    frame_levels,
    observables,
    times,
    method,
    max_steps,
    dimensions,
    carrier_mask,
    final_only,
    save_extra=None,
):
    """The lab-frame states, or only the last one, and the expectation values at every time.

    The third result tells whether the solve took more than ``max_steps``, which only a method
    with a higher limit can. The operators are the Hamiltonian without its drives, one for each
    control, and the losses.
    """
    import dynamiqs as dq
    import jax
    import jax.numpy as jnp

    base, *others = _qarrays(operators, dimensions)
    drives, collapse = others[: len(controls)], others[len(controls) :]
    kets = state.ndim == 1
    state = dq.asqarray(state[:, None] if kets else state, dims=dimensions)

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

    def solve(values, state, times, **options):
        options = {"save_extra": save_extra} | options
        options |= {"method": method, "progress_meter": False}
        if kets:
            solved = dq.sesolve(hamiltonian(values), state, times, **options)
        else:
            solved = dq.mesolve(hamiltonian(values), collapse, state, times, **options)
        return solved, solved.infos.nsteps > max_steps

    def observe(raw, times):
        states = lab_states(frame_levels, raw[..., 0] if kets else raw, times, xp=jnp)
        return states, {
            name: expectations([TensorTerm(*term) for term in terms], states, state.dims, xp=jnp)
            for name, terms in observables.items()
        }

    def expectations_at(t, raw):
        return {name: value[0] for name, value in observe(raw[None], t[None])[1].items()}

    if any(value.ndim for value in controls):

        def step(raw, inputs):
            start, end, interval_values = inputs
            selected = iter(interval_values)
            values = tuple(next(selected) if value.ndim else value for value in controls)
            solved, stopped = solve(
                values, dq.asqarray(raw, dims=state.dims), jnp.stack([start, end])
            )
            # Zero stays zero in a few steps, so a stopped solve holds up only one interval.
            raw = jnp.where(stopped, 0, solved.final_state.to_jax())
            return raw, (expectations_at(end, raw) if final_only else raw, stopped)

        initial = state.to_jax()
        last, (later, stopped) = jax.lax.scan(
            step,
            initial,
            (times[:-1], times[1:], tuple(value for value in controls if value.ndim)),
        )
        saved = jax.tree.map(
            lambda first, rest: jnp.concatenate([first[None], rest]),
            expectations_at(times[0], initial) if final_only else initial,
            later,
        )
        stopped = stopped.any()
    elif final_only:
        solved, stopped = solve(
            controls,
            state,
            times,
            save_states=False,
            save_extra=lambda t, raw: expectations_at(t, raw.to_jax()),
        )
        last, saved = solved.final_state.to_jax(), solved.extra
    else:
        solved, stopped = solve(controls, state, times)
        saved = solved.states.to_jax()
    if final_only:
        return observe(last[None], times[-1:])[0], saved, stopped
    return *observe(saved, times), stopped


def _stored(solves):
    """Each solve's QuTiP operators by diagonals when QuTiP stores all of them sparse, else dense.

    One dense operator would make dynamiqs convert the rest, with a warning each time.
    """
    from qutip.core.data import Dense

    if any(isinstance(operator.data, Dense) for operators in solves for operator in operators):
        return [[operator.full() for operator in operators] for operators in solves]
    return [[_diagonals(operator) for operator in operators] for operators in solves]


def _diagonals(operator):
    """The diagonals a QuTiP operator stores, by offset."""
    stored = operator.to("Dia").data.as_scipy()
    size = stored.shape[0]
    # A zero operator stores no diagonal, and dynamiqs needs one.
    return {
        int(offset): values[max(offset, 0) : size + min(offset, 0)]
        for offset, values in zip(stored.offsets, stored.data)
    } or {0: np.zeros(size, dtype=complex)}


def _aligned(solves, offsets, size):
    """Operators stored by diagonals, each with the ones in its set of ``offsets`` and its own.

    The sets gain what the solves bring.
    """
    if not isinstance(solves[0][0], dict):
        return solves
    for operators in solves:
        for known, operator in zip(offsets, operators, strict=True):
            known.update(operator)

    def padded(operator, known):
        missing = known - operator.keys()
        return operator | {offset: np.zeros(size - abs(offset), complex) for offset in missing}

    return [list(map(padded, operators, offsets)) for operators in solves]


def _qarrays(operators, dimensions):
    """Stored operators for dynamiqs, which forms the dense matrix of a QuTiP operator first."""
    import dynamiqs as dq

    return [
        (dq.sparsedia_from_dict if isinstance(operator, dict) else dq.asqarray)(
            operator, dims=dimensions
        )
        for operator in operators
    ]


def _arguments(system, request, normalized, prepared, controls):
    """What `_evolve` takes for one solve, with QuTiP's operators, and what is fixed in its code."""
    names = sorted(controls)
    if normalized.frame is None:
        base = system.hamiltonian_ghz
    else:
        base = full_matrix(prepared.hamiltonian, system.dimensions)
    drives = [full_matrix(prepared.drives[name], system.dimensions) for name in names]
    operators = [
        *(2 * np.pi * operator for operator in (base, *drives)),
        *(full_matrix(terms, system.dimensions) for terms in prepared.collapse),
    ]
    carriers = [prepared.carriers.get(name) for name in names]
    arguments = (
        prepared.initial_state(normalized),
        tuple(controls[name] for name in names),
        np.array(
            [
                (carrier.frequency_ghz, carrier.phase_rad) if carrier else (0.0, 0.0)
                for carrier in carriers
            ]
        ).reshape(len(names), 2),
        prepared.frame_levels_ghz,
        {
            name: [(term.coefficient_ghz, term.factors) for term in terms]
            for name, terms in normalized.observables.items()
        },
    )
    fixed = {
        "dimensions": tuple(system.dimensions),
        "carrier_mask": tuple(carrier is not None for carrier in carriers),
        "final_only": request.final_only,
    }
    return operators, arguments, fixed


def _method(normalized, spare_steps=0):
    import dynamiqs as dq

    max_steps = normalized.max_steps + spare_steps
    return dq.method.Tsit5(atol=normalized.atol, rtol=normalized.rtol, max_steps=max_steps)


@contextmanager
def _failures_returned():
    """Let diffrax return from a solve that fails; dynamiqs has no option for it.

    Raising would fail a whole batch for one member.
    """
    import diffrax

    solve = diffrax.diffeqsolve
    diffrax.diffeqsolve = partial(solve, throw=False)
    try:
        yield
    finally:
        diffrax.diffeqsolve = solve


def _prepared(system, request):
    """A solve's checked request, its dynamics, and what `_arguments` makes of them."""
    normalized = normalize_input(system, request)
    prepared = prepare_dynamics(system, normalized)
    controls = normalized.drive_amplitudes_ghz
    return normalized, prepared, *_arguments(system, request, normalized, prepared, controls)


def _check(states, device):
    from jax.core import Tracer

    if str(states.dtype) != "complex128":
        raise RuntimeError("dynamiqs returned states with the wrong dtype")
    if not isinstance(states, Tracer):
        states.block_until_ready()
        if any(item != device for item in states.devices()):
            raise RuntimeError("dynamiqs returned states on the wrong device")


def _diagnostics(normalized, prepared, device, piecewise):
    return {
        "segments": len(normalized.times_ns) - 1 if piecewise else 1,
        "max_steps": normalized.max_steps,
        "step_limit_scope": "per_solve",
        "device_kind": device.device_kind,
        **prepared.diagnostics,
    }


def _result(times, states, values, dimensions, device, diagnostics) -> EvolutionResult:
    return EvolutionResult(
        times_ns=times,
        states=tuple(np.asarray(states)),
        expectations={name: np.real_if_close(np.asarray(v)) for name, v in values.items()},
        dimensions=dimensions,
        engine="dynamiqs",
        method="Tsit5",
        dtype="complex128",
        device=device,
        diagnostics=diagnostics,
    )


class DynamiqsIntegrator:
    def __init__(self, device_kind: Literal["cpu", "gpu"] = "gpu", device_id: int = 0) -> None:
        self.device_kind = device_kind
        self.device_id = device_id
        # The largest batch of each kind so far, and the diagonals each operator has had.
        self._earlier_batches = {}

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            "dynamiqs",
            "cuda" if self.device_kind == "gpu" else "cpu",
            True,
            True,
            batched=True,
            kets=True,
        )

    def _device(self):
        """The chosen device, with JAX and dynamiqs set up."""
        try:
            jax = configured_jax()
            import dynamiqs as dq
        except ImportError as exc:
            raise RuntimeError("install the differentiable extra to use dynamiqs") from exc

        dq.set_precision("double")
        try:
            return jax.devices(self.device_kind)[self.device_id]
        except (IndexError, RuntimeError) as exc:
            raise RuntimeError(
                f"no {self.device_kind} device {self.device_id} is available"
            ) from exc

    def evolve(self, system: ConstructedSystem, request: EvolutionInput) -> EvolutionResult:
        result = self.evolve_jax(system, request)
        return _result(
            result.times_ns,
            result.states,
            result.expectations,
            result.dimensions,
            result.device,
            result.diagnostics,
        )

    def batch_size(self, system: ConstructedSystem, request: EvolutionInput) -> int:
        """How many solves like this one keep the GPU busy and fit in half of JAX's memory."""
        dimension = math.prod(system.dimensions)
        size = dimension if request.kets else dimension**2
        filling = FULL_GPU // size
        # Such a large state nearly fills a GPU by itself, and a few together gain nothing.
        if filling < 8:
            return 1
        memory = self._device().memory_stats()["bytes_limit"] // 2
        import jax

        # The solver's working space, and at most three states for each saved time and four
        # copies of the operators.
        states = 18 + (0 if request.final_only else 3 * len(request.times_ns))
        _, _, operators, *_ = _prepared(system, request)
        held = sum(values.size for values in jax.tree.leaves(_stored([operators])))
        return max(1, min(filling, memory // (16 * (size * states + 4 * held))))

    def evolve_batch(self, members) -> list[EvolutionResult | Exception]:
        """Solve pairs of a system and a request together, as this engine's solve under ``vmap``.

        They have the same dimensions, terms, output times and solver settings. JAX compiles for
        each size and each set of diagonals, so a batch smaller than an earlier one of the same
        kind is filled up with its last member, and its operators also hold that one's diagonals.

        A member that does not finish within its ``max_steps`` is returned as an error. The
        batch has one step more, which tells it from one that finishes on its last step.
        """
        device = self._device()
        import jax

        solves = [_prepared(*member) for member in members]
        normalized, prepared, operators, arguments, fixed = zip(*solves, strict=True)
        first = normalized[0]
        if any(item != fixed[0] for item in fixed) or any(
            (item.rtol, item.atol, item.max_steps) != (first.rtol, first.atol, first.max_steps)
            or not np.array_equal(item.times_ns, first.times_ns)
            for item in normalized
        ):
            raise EvolutionInputError(
                "a batch shares its dimensions, carriers, output times and solver settings"
            )
        kind = (*fixed[0].values(), len(operators[0]), arguments[0][0].shape, len(first.times_ns))
        earlier = self._earlier_batches.setdefault(
            kind, {"size": 0, "offsets": [set() for _ in operators[0]]}
        )
        operators = _aligned(
            _stored(operators), earlier["offsets"], math.prod(fixed[0]["dimensions"])
        )
        size = max(len(solves), earlier["size"])
        filled = list(zip(operators, arguments, strict=True))
        filled += filled[-1:] * (size - len(filled))
        with jax.default_device(device), _failures_returned():
            stacked, others = jax.tree.map(lambda *values: np.stack(values), *filled)
            states, values, stopped = _compiled_evolution(batched=True)(
                stacked,
                *others,
                first.times_ns,
                _method(first, spare_steps=1),
                first.max_steps,
                **fixed[0],
            )
            _check(states, device)
        # Recorded only now, so that a size that ran out of memory is not filled up to.
        earlier["size"] = size
        states, values, stopped = jax.tree.map(np.asarray, (states, values, stopped))
        return [
            RuntimeError(f"the solve did not finish within max_steps = {item.max_steps}")
            if stopped[index]
            else _result(
                item.times_ns,
                states[index],
                {name: value[index] for name, value in values.items()},
                fixed[0]["dimensions"],
                str(device),
                _diagnostics(item, dynamics, device, item.piecewise),
            )
            for index, (item, dynamics) in enumerate(zip(normalized, prepared, strict=True))
        ]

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
        device = self._device()
        import jax
        import jax.numpy as jnp

        with jax.default_device(device):
            controls = {
                name: jnp.asarray(value, jnp.float64)
                for name, value in normalized.drive_amplitudes_ghz.items()
            }
            for name, amplitude in (drive_amplitudes_ghz or {}).items():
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
            operators, arguments, fixed = _arguments(
                system, request, normalized, prepared, controls
            )
            [stored] = _stored([operators])
            states, values, _ = _compiled_evolution()(
                stored,
                *arguments,
                normalized.times_ns,
                _method(normalized),
                normalized.max_steps,
                **fixed,
            )
            _check(states, device)
        return JaxEvolutionResult(
            times_ns=normalized.times_ns,
            states=states,
            expectations=values,
            dimensions=system.dimensions,
            device=str(device),
            diagnostics=_diagnostics(normalized, prepared, device, piecewise),
        )
