"""Shared inputs and results for reference-size evolution engines."""

from __future__ import annotations

import itertools
import math
import string
from dataclasses import dataclass, field
from numbers import Integral
from typing import Literal, Protocol

import numpy as np

from entanglix.models import ConstructedSystem, TensorTerm


class EvolutionInputError(ValueError):
    """An evolution input is invalid for the constructed system."""


@dataclass(frozen=True)
class Carrier:
    frequency_ghz: float
    phase_rad: float = 0.0


@dataclass(frozen=True)
class RotatingFrame:
    frequencies_ghz: dict[str, float]
    rwa: bool = False
    excitation_numbers: dict[str, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class EvolutionInput:
    initial_state: np.ndarray
    times_ns: np.ndarray
    # Each a sum of tensor terms, such as ``system.operator_terms["r.number"]``.
    observables: dict[str, tuple[TensorTerm, ...]] = field(default_factory=dict)
    drive_amplitudes_ghz: dict[str, float | np.ndarray] = field(default_factory=dict)
    rtol: float = 1e-10
    atol: float = 1e-12
    max_steps: int = 100_000
    carriers: dict[str, Carrier] = field(default_factory=dict)
    frame: RotatingFrame | None = None
    # Evolve the initial ket by the Schrödinger equation; states are then kets.
    kets: bool = False
    # Only the last state is wanted; an engine may return every state all the same.
    final_only: bool = False


@dataclass(frozen=True)
class EngineCapabilities:
    name: str
    device_kind: Literal["cpu", "cuda"]
    open_system: bool
    differentiable: bool
    batched: bool = False
    kets: bool = False


@dataclass(frozen=True)
class EvolutionResult:
    times_ns: np.ndarray
    states: tuple[np.ndarray, ...]
    expectations: dict[str, np.ndarray]
    dimensions: tuple[int, ...]
    engine: str
    method: str
    dtype: str
    device: str
    diagnostics: dict[str, object] = field(default_factory=dict)


class Integrator(Protocol):
    """An engine; one that is ``batched`` also has ``evolve_batch`` and ``batch_size``.

    ``evolve_batch`` takes pairs of a system and a request that differ only in values, and returns
    a result for each, or the error of one that failed by itself. ``batch_size`` tells how many
    solves like the given one it should take.
    """

    def capabilities(self) -> EngineCapabilities: ...

    def evolve(self, system: ConstructedSystem, request: EvolutionInput) -> EvolutionResult: ...


@dataclass(frozen=True)
class NormalizedInput:
    # A ket for Schrödinger evolution, otherwise a density matrix.
    initial_state: np.ndarray
    times_ns: np.ndarray
    observables: dict[str, tuple[TensorTerm, ...]]
    drive_amplitudes_ghz: dict[str, float | np.ndarray]
    rtol: float
    atol: float
    max_steps: int
    carriers: dict[str, Carrier]
    frame: RotatingFrame | None

    @property
    def piecewise(self) -> bool:
        return any(isinstance(value, np.ndarray) for value in self.drive_amplitudes_ghz.values())

    def amplitudes_for_interval(self, index: int) -> dict[str, float]:
        return {
            name: float(value[index]) if isinstance(value, np.ndarray) else value
            for name, value in self.drive_amplitudes_ghz.items()
        }


def refuse_dissipation(rates: dict[str, float], label: str = "") -> None:
    """Refuse positive rates, which Schrödinger evolution cannot apply."""
    if positive := sorted(name for name, rate in rates.items() if rate > 0):
        raise EvolutionInputError(
            f"{label}Schrödinger evolution takes no dissipator with a positive rate: {positive}"
        )


def _observable(name: str, terms, dimensions: tuple[int, ...]) -> tuple[TensorTerm, ...]:
    if not isinstance(terms, (list, tuple)) or not terms:
        raise EvolutionInputError(f"observable {name!r} must be a sequence of tensor terms")
    checked = []
    for term in terms:
        if not isinstance(term, TensorTerm) or len(term.factors) != len(dimensions):
            raise EvolutionInputError(
                f"observable {name!r} must consist of tensor terms with one factor per subsystem"
            )
        try:
            factors = tuple(
                None if factor is None else np.asarray(factor, dtype=np.complex128)
                for factor in term.factors
            )
        except (TypeError, ValueError) as exc:
            raise EvolutionInputError(f"observable {name!r} must be numeric") from exc
        if not np.isfinite(term.coefficient_ghz) or any(
            factor is not None and (factor.shape != (size, size) or not np.all(np.isfinite(factor)))
            for factor, size in zip(factors, dimensions)
        ):
            raise EvolutionInputError(
                f"observable {name!r} needs finite factors of the subsystems' sizes {dimensions}"
            )
        checked.append(TensorTerm(term.coefficient_ghz, factors))
    return tuple(checked)


def normalize_input(system: ConstructedSystem, request: EvolutionInput) -> NormalizedInput:
    if request.kets:
        refuse_dissipation({name: rate for name, (_, rate) in system.dissipator_terms.items()})
    if (
        isinstance(request.max_steps, bool)
        or not isinstance(request.max_steps, Integral)
        or request.max_steps <= 0
    ):
        raise EvolutionInputError("max_steps must be a positive integer")
    try:
        times = np.asarray(request.times_ns, dtype=float)
    except (TypeError, ValueError) as exc:
        raise EvolutionInputError("times_ns must be a finite, increasing uniform grid") from exc
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
        or not np.allclose(np.diff(times), times[1] - times[0], rtol=1e-10, atol=1e-12)
    ):
        raise EvolutionInputError("times_ns must be a finite, increasing uniform grid")
    if not (
        math.isfinite(request.rtol)
        and math.isfinite(request.atol)
        and request.rtol > 0
        and request.atol > 0
    ):
        raise EvolutionInputError("solver tolerances must be positive and finite")
    dimension = math.prod(system.dimensions)
    try:
        initial = np.asarray(request.initial_state, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise EvolutionInputError("initial state must contain finite numeric values") from exc
    if not np.all(np.isfinite(initial)):
        raise EvolutionInputError("initial state must contain finite values")
    if initial.shape == (dimension,):
        if not np.isclose(np.vdot(initial, initial), 1, rtol=0, atol=1e-10):
            raise EvolutionInputError("initial ket must have unit norm")
        if not request.kets:
            initial = np.outer(initial, initial.conj())
    elif request.kets:
        raise EvolutionInputError(
            f"Schrödinger evolution starts from a ket ({dimension},), not a density matrix"
        )
    elif initial.shape == (dimension, dimension):
        if not np.allclose(initial, initial.conj().T, rtol=0, atol=1e-10):
            raise EvolutionInputError("initial density matrix must be Hermitian")
        if not np.isclose(np.trace(initial), 1, rtol=0, atol=1e-10):
            raise EvolutionInputError("initial density matrix must have unit trace")
        if np.linalg.eigvalsh(initial).min() < -1e-10:
            raise EvolutionInputError("initial density matrix must be positive semidefinite")
    else:
        raise EvolutionInputError(
            f"initial state must be a ket ({dimension},) or density matrix ({dimension}, {dimension})"
        )
    observables = {
        name: _observable(name, terms, system.dimensions)
        for name, terms in request.observables.items()
    }
    amplitudes = {}
    for name, amplitude in request.drive_amplitudes_ghz.items():
        if name not in system.drive_terms:
            raise EvolutionInputError(
                f"unknown drive {name!r}; available: {sorted(system.drive_terms)}"
            )
        try:
            value = np.asarray(amplitude, dtype=float)
        except (TypeError, ValueError) as exc:
            raise EvolutionInputError(
                f"drive {name!r} amplitude must be a finite scalar or one value per output interval"
            ) from exc
        if not np.all(np.isfinite(value)):
            raise EvolutionInputError(f"drive {name!r} amplitude must be finite")
        if value.ndim == 0:
            amplitudes[name] = float(value)
        elif value.shape == (len(times) - 1,):
            amplitudes[name] = value
        else:
            raise EvolutionInputError(
                f"drive {name!r} amplitude must be a finite scalar or one value per output interval"
            )
    for name, carrier in request.carriers.items():
        if name not in system.drive_terms:
            raise EvolutionInputError(f"unknown carrier drive {name!r}")
        if not (
            math.isfinite(carrier.frequency_ghz)
            and carrier.frequency_ghz > 0
            and math.isfinite(carrier.phase_rad)
        ):
            raise EvolutionInputError("carrier frequency must be positive and phase finite")
    return NormalizedInput(
        initial,
        times,
        observables,
        amplitudes,
        request.rtol,
        request.atol,
        int(request.max_steps),
        request.carriers,
        request.frame,
    )


def expectations(terms, states, dimensions: tuple[int, ...], xp=np):
    """The expectation of a sum of terms in each of a stack of kets or density matrices.

    Only the subsystems that a term acts on are taken apart, so no operator is formed.
    """
    states, total = xp.asarray(states), 0
    kets = states.ndim == 2
    for term in terms:
        names, shape, ket, bra, factors = iter(string.ascii_letters), [], "", "", {}
        for untouched, group in itertools.groupby(
            zip(dimensions, term.factors), key=lambda pair: pair[1] is None
        ):
            if untouched:
                shape.append(math.prod(size for size, _ in group))
                ket, bra = ket + (name := next(names)), bra + name
                continue
            for size, factor in group:
                shape.append(size)
                ket, bra = ket + next(names), bra + next(names)
                factors[bra[-1] + ket[-1]] = factor
        if kets:
            axes = ["..." + bra, "..." + ket]
            stacks = [states.conj().reshape(-1, *shape), states.reshape(-1, *shape)]
        else:
            axes, stacks = ["..." + ket + bra], [states.reshape(-1, *shape, *shape)]
        formula = ",".join([*axes, *factors]) + "->..."
        value = xp.einsum(formula, *stacks, *factors.values(), optimize=True)
        total = total + term.coefficient_ghz * value
    return total
