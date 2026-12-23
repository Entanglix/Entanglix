"""Numeric rotating-wave projection, retaining local tensor factors for all engines."""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from entanglix.evolution import EvolutionInputError, NormalizedInput
from entanglix.models import CANCELLED, ConstructedSystem, TensorTerm, factor_norm, terms_size

FREQUENCY_ATOL_GHZ = 1e-10


@dataclass(frozen=True)
class PreparedDynamics:
    hamiltonian: tuple[TensorTerm, ...]
    drives: dict[str, tuple[TensorTerm, ...]]
    collapse: tuple[tuple[TensorTerm, ...], ...]
    frame_levels_ghz: np.ndarray | None
    diagnose: Callable[[], dict]

    @functools.cached_property
    def diagnostics(self) -> dict:
        """The frame and carriers as applied, worked out when first read."""
        return self.diagnose()

    def initial_state(self, request):
        state = request.initial_state
        if self.frame_levels_ghz is None:
            return state
        phase = np.exp(2j * np.pi * request.times_ns[0] * self.frame_levels_ghz)
        if state.ndim == 1:
            return phase * state
        return phase[:, None] * state * phase.conj()[None, :]

    def lab_states(self, states, times, *, xp=np):
        if self.frame_levels_ghz is None:
            return states
        phase = xp.exp(-2j * xp.pi * xp.asarray(times)[:, None] * xp.asarray(self.frame_levels_ghz))
        states = xp.asarray(states)
        if states.ndim == 2:
            return phase * states
        return phase[:, :, None] * states * phase.conj()[:, None, :]


def _sectors(factor, levels):
    if factor is None:
        return [(0.0, None)]
    differences = levels[:, None] - levels[None, :]
    remaining = np.abs(factor) > 0
    parts = []
    while np.any(remaining):
        row, column = np.argwhere(remaining)[0]
        shift = differences[row, column]
        mask = np.abs(differences - shift) <= FREQUENCY_ATOL_GHZ
        parts.append((float(shift), np.where(mask, factor, 0)))
        remaining &= ~mask
    return parts


def _split(terms, levels):
    """A sum of terms as (shift, terms), one for each change of frame frequency."""
    groups = {}
    for term in terms:
        for parts in product(
            *(_sectors(factor, local) for factor, local in zip(term.factors, levels))
        ):
            shift = sum(part[0] for part in parts)
            groups.setdefault(round(shift / FREQUENCY_ATOL_GHZ), (shift, []))[1].append(
                TensorTerm(term.coefficient_ghz, tuple(part[1] for part in parts))
            )
    return list(groups.values())


def prepare_dynamics(system: ConstructedSystem, request: NormalizedInput) -> PreparedDynamics:
    hamiltonian, drives = system.hamiltonian_terms, system.drive_terms
    collapse = tuple(
        tuple(
            replace(term, coefficient_ghz=math.sqrt(rate) * term.coefficient_ghz) for term in terms
        )
        for terms, rate in system.dissipator_terms.values()
        if rate > 0
    )
    carriers = {
        name: {"frequency_ghz": value.frequency_ghz, "phase_rad": value.phase_rad}
        for name, value in request.carriers.items()
    }
    if request.frame is None:
        return PreparedDynamics(
            hamiltonian,
            drives,
            collapse,
            None,
            lambda: {"frame": {"kind": "lab"}, "carriers": carriers},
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
    levels, numbers = [], {}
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
        levels.append(frequency * array)
    total_levels = np.zeros(system.dimensions)
    for axis, local in enumerate(levels):
        shape = [1] * len(levels)
        shape[axis] = len(local)
        total_levels += local.reshape(shape)
    if not np.all(np.isfinite(total_levels)):
        raise EvolutionInputError("total frame frequencies must be finite")

    untouched = (None,) * len(levels)
    static, removed = [], {}
    for shift, terms in _split(hamiltonian, levels):
        if abs(shift) <= FREQUENCY_ATOL_GHZ:
            static += terms
        else:
            removed[shift] = terms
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
        retained, dropped = [], {}
        for shift, terms in _split(drive, levels):
            scales = [scale for at, scale in kept if abs(shift - at) <= FREQUENCY_ATOL_GHZ]
            if not scales:
                dropped[shift] = terms
            retained += [
                replace(term, coefficient_ghz=term.coefficient_ghz * scale)
                for scale in scales
                for term in terms
            ]
        # A zero drive remains a valid control, including a differentiated override.
        projected_drives[name] = tuple(retained) or (TensorTerm(0, untouched),)
        removed_drives[name] = dropped

    for terms in collapse:
        # Parts of different terms can cancel, such as those of two node charges multiplied.
        size = terms_size(terms, system.dimensions)
        shifts = [
            shift
            for shift, parts in _split(terms, levels)
            if factor_norm([parts], system.dimensions) > CANCELLED * size
        ]
        if shifts and max(shifts) - min(shifts) > FREQUENCY_ATOL_GHZ:
            raise EvolutionInputError(
                "rotating-frame dissipators must have one excitation-frequency shift"
            )

    def diagnose():
        rotating = {
            "kind": "rotating",
            "rwa": True,
            "frequencies_ghz": dict(frame.frequencies_ghz),
            "excitation_numbers": numbers,
            "frequency_atol_ghz": FREQUENCY_ATOL_GHZ,
            "removed_hamiltonian_frobenius_ghz": factor_norm(removed.values(), system.dimensions),
            "removed_hamiltonian_shifts_ghz": sorted(removed),
            "removed_drive_frobenius": {
                name: factor_norm(dropped.values(), system.dimensions)
                for name, dropped in removed_drives.items()
            },
            "removed_drive_shifts_ghz": {
                name: sorted(dropped) for name, dropped in removed_drives.items()
            },
            "returned_state_basis": "lab",
        }
        return {"frame": rotating, "carriers": carriers}

    return PreparedDynamics(
        tuple(static), projected_drives, collapse, total_levels.ravel(), diagnose
    )
