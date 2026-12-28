"""Numeric rotating-wave projection, retaining local tensor factors for all engines."""

import math
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from entanglix.evolution import Carrier, EvolutionInputError, NormalizedInput
from entanglix.models import ConstructedSystem, TensorTerm

FREQUENCY_ATOL_GHZ = 1e-10


@dataclass(frozen=True)
class PreparedDynamics:
    hamiltonian: tuple[TensorTerm, ...]
    drives: dict[str, tuple[TensorTerm, ...]]
    collapse: tuple[tuple[TensorTerm, ...], ...]
    # Those an engine still has to apply: a rotating frame's drives have absorbed theirs.
    carriers: dict[str, Carrier]
    frame_levels_ghz: np.ndarray | None
    diagnostics: dict[str, object]

    def initial_state(self, request):
        state = request.initial_state
        if self.frame_levels_ghz is None:
            return state
        phase = np.exp(2j * np.pi * request.times_ns[0] * self.frame_levels_ghz)
        if state.ndim == 1:
            return phase * state
        return phase[:, None] * state * phase.conj()[None, :]

    def lab_states(self, states, times, *, xp=np):
        return lab_states(self.frame_levels_ghz, states, times, xp=xp)


def lab_states(frame_levels_ghz, states, times, *, xp=np):
    if frame_levels_ghz is None:
        return states
    phase = xp.exp(-2j * xp.pi * xp.asarray(times)[:, None] * xp.asarray(frame_levels_ghz))
    states = xp.asarray(states)
    if states.ndim == 2:
        return phase * states
    return phase[:, :, None] * states * phase.conj()[:, None, :]


def _sectors(factor, frequency, numbers):
    """A factor's entries by the change of excitation number they make, if that shifts them."""
    if factor is None or not frequency:
        return [(0, factor)]
    changes = np.subtract.outer(numbers, numbers)
    # Rounding leaves entries where symmetry has none.
    magnitude = abs(factor)
    present = magnitude > 1e-12 * magnitude.max()
    return [
        (change, np.where(changes == change, factor, 0)) for change in np.unique(changes[present])
    ]


def _split(terms, frequencies, numbers):
    """A sum of terms as (shift, term) parts, one for each change of the excitation numbers."""
    for term in terms:
        for parts in product(*map(_sectors, term.factors, frequencies, numbers)):
            changes, factors = zip(*parts)
            yield float(np.dot(frequencies, changes)), replace(term, factors=factors)


def prepare_dynamics(system: ConstructedSystem, request: NormalizedInput) -> PreparedDynamics:
    hamiltonian, drives = system.hamiltonian_terms, system.drive_terms
    collapse = tuple(
        tuple(
            replace(term, coefficient_ghz=math.sqrt(rate) * term.coefficient_ghz) for term in terms
        )
        for terms, rate in system.dissipator_terms.values()
        if rate > 0
    )
    recorded = {
        name: {"frequency_ghz": value.frequency_ghz, "phase_rad": value.phase_rad}
        for name, value in request.carriers.items()
    }
    if request.frame is None:
        return PreparedDynamics(
            hamiltonian,
            drives,
            collapse,
            request.carriers,
            None,
            {"frame": {"kind": "lab"}, "carriers": recorded},
        )

    frame = request.frame
    if frame.rwa is not True:
        raise EvolutionInputError("rotating frames require an explicit rwa=True")
    ids = system.subsystem_ids or (system.id,)
    if not frame.frequencies_ghz or set(frame.frequencies_ghz) - set(ids):
        raise EvolutionInputError(f"frame frequencies must name subsystems from {list(ids)}")
    if set(frame.excitation_numbers) - set(ids):
        raise EvolutionInputError("frame excitation numbers name an unknown subsystem")
    bases = system.provenance.get("subsystem_bases", {ids[0]: system.basis})
    frequencies, levels, numbers = [], [], {}
    for name, dimension in zip(ids, system.dimensions):
        frequency = frame.frequencies_ghz.get(name, 0.0)
        if not math.isfinite(frequency) or frequency < 0:
            raise EvolutionInputError("frame frequencies must be finite and nonnegative")
        values = frame.excitation_numbers.get(name)
        if values is None:
            if frequency and bases.get(name) != "isolated_eigenstates":
                raise EvolutionInputError(
                    f"explicit-operator subsystem {name!r} requires excitation_numbers"
                )
            values = list(range(dimension))
        array = np.asarray(values)
        if array.shape != (dimension,) or array.dtype.kind not in "iu" or np.any(array < 0):
            raise EvolutionInputError(
                f"{name}: excitation_numbers must be {dimension} nonnegative integers"
            )
        numbers[name] = array.tolist()
        frequencies.append(frequency)
        levels.append(frequency * array)
    total_levels = np.zeros(system.dimensions)
    for axis, local in enumerate(levels):
        shape = [1] * len(levels)
        shape[axis] = len(local)
        total_levels += local.reshape(shape)
    if not np.all(np.isfinite(total_levels)):
        raise EvolutionInputError("total frame frequencies must be finite")

    untouched = (None,) * len(levels)
    static, removed = [], set()
    for shift, term in _split(hamiltonian, frequencies, numbers.values()):
        if abs(shift) <= FREQUENCY_ATOL_GHZ:
            static.append(term)
        else:
            removed.add(shift)
    for axis, local in enumerate(levels):
        factors = list(untouched)
        factors[axis] = np.diag(local)
        static.append(TensorTerm(-1, tuple(factors)))

    projected_drives, removed_drives = {}, {}
    for name, drive in drives.items():
        carrier = request.carriers.get(name)
        # Each kept shift with the factor its terms take.
        if carrier is None:
            kept = [(0.0, 1)]
        else:
            kept = [
                (sign * carrier.frequency_ghz, np.exp(-sign * 1j * carrier.phase_rad) / 2)
                for sign in (-1, 1)
            ]
        retained, dropped = [], set()
        for shift, term in _split(drive, frequencies, numbers.values()):
            scales = [scale for at, scale in kept if abs(shift - at) <= FREQUENCY_ATOL_GHZ]
            if not scales:
                dropped.add(shift)
            retained += [
                replace(term, coefficient_ghz=term.coefficient_ghz * scale) for scale in scales
            ]
        # A zero drive remains a valid control, including a differentiated override.
        projected_drives[name] = tuple(retained) or (TensorTerm(0, untouched),)
        removed_drives[name] = sorted(dropped)

    for terms in collapse:
        shifts = [shift for shift, _ in _split(terms, frequencies, numbers.values())]
        if shifts and max(shifts) - min(shifts) > FREQUENCY_ATOL_GHZ:
            raise EvolutionInputError(
                "rotating-frame dissipators must have one excitation-frequency shift"
            )

    rotating = {
        "kind": "rotating",
        "rwa": True,
        "frequencies_ghz": dict(frame.frequencies_ghz),
        "excitation_numbers": numbers,
        "frequency_atol_ghz": FREQUENCY_ATOL_GHZ,
        "removed_hamiltonian_shifts_ghz": sorted(removed),
        "removed_drive_shifts_ghz": removed_drives,
        "returned_state_basis": "lab",
    }
    return PreparedDynamics(
        tuple(static),
        projected_drives,
        collapse,
        {},
        total_levels.ravel(),
        {"frame": rotating, "carriers": recorded},
    )
