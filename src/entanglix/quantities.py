"""Observables and quantities a job computes, by built-in formulas or a user's function."""

import ast
import functools
import itertools
import math
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from entanglix.models import (
    ConstructedSystem,
    Formed,
    StrictModel,
    TensorTerm,
    full_matrix,
    unavailable_operators,
)

# A bare and a dressed state match above a squared overlap of 0.5, so each has at most one match.
# The margin keeps rounding from giving an equal mixture two.
MATCH = 0.5 + 1e-9


class Population(StrictModel):
    kind: Literal["population"]
    subsystem: str
    level: int = Field(strict=True, ge=0)


class Coherence(StrictModel):
    kind: Literal["coherence"]
    subsystem: str


Observable = Annotated[Population | Coherence, Field(discriminator="kind")]


def observable_operator(system, definition):
    """The full operator of a declared observable, as a QuTiP operator."""
    if isinstance(definition, str):
        if definition not in system.operators:
            if reason := unavailable_operators(system.provenance).get(definition):
                raise ValueError(f"observable operator {definition!r} is unavailable: {reason}")
            raise ValueError(f"unknown observable operator: {definition}")
        return system.operators[definition]
    if definition.subsystem not in system.subsystem_ids:
        raise ValueError(f"unknown population subsystem: {definition.subsystem}")
    axis = system.subsystem_ids.index(definition.subsystem)
    size = system.dimensions[axis]
    level = definition.level if definition.kind == "population" else 1
    if level >= size:
        raise ValueError("population level exceeds the subsystem's retained basis")
    local = np.zeros((size, size))
    local[level, level if definition.kind == "population" else 0] = 1
    factors = [None] * len(system.dimensions)
    factors[axis] = local
    return full_matrix([TensorTerm(1, tuple(factors))], system.dimensions)


class Labels(StrictModel):
    """How a spectrum's dressed states are labelled by bare product states."""

    method: Literal["DE", "LX"]
    # LX only: every subsystem once, the last climbed first; omitted, the system file's order.
    order: list[str] | None = None

    @model_validator(mode="after")
    def check_order(self):
        if self.order is not None and self.method != "LX":
            raise ValueError("labels.order applies to method LX only")
        return self


class _Labelled(StrictModel):
    """A quantity of dressed states named by the bare product states they match."""

    def terms(self) -> list[tuple[float, dict[str, int]]]:
        """Coefficients of dressed energies, each state by its excited factors' levels."""
        return []


def _cross_kerr(first, second, scale=1):
    return [
        (scale, {first: 1, second: 1}),
        (-scale, {first: 1}),
        (-scale, {second: 1}),
        (scale, {}),
    ]


class CrossKerr(_Labelled):
    kind: Literal["cross_kerr"]
    subsystems: list[str] = Field(min_length=2, max_length=2)

    def terms(self):
        return _cross_kerr(*self.subsystems)


class DispersiveShift(_Labelled):
    kind: Literal["dispersive_shift"]
    qubit: str
    resonator: str

    def terms(self):
        return _cross_kerr(self.qubit, self.resonator, 0.5)


class SelfKerr(_Labelled):
    kind: Literal["self_kerr"]
    subsystem: str

    def terms(self):
        return [(1, {self.subsystem: 2}), (-2, {self.subsystem: 1}), (1, {})]


class LambShift(_Labelled):
    kind: Literal["lamb_shift"]
    subsystem: str

    def terms(self):
        return [(1, {self.subsystem: 1}), (-1, {})]


class DressedLabels(_Labelled):
    kind: Literal["dressed_labels"]


class PythonQuantity(StrictModel):
    kind: Literal["python"]
    file: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*\.py$")
    function: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    # The shape the function returns at every point; empty, one number.
    shape: list[Annotated[int, Field(strict=True, gt=0)]] = Field(default_factory=list)


Quantity = Annotated[
    CrossKerr | DispersiveShift | SelfKerr | LambShift | DressedLabels | PythonQuantity,
    Field(discriminator="kind"),
]


def check_quantities(system: ConstructedSystem, definitions: dict) -> None:
    """Refuse built-in quantities whose bare states the model does not have."""
    for name, definition in definitions.items():
        if isinstance(definition, PythonQuantity):
            continue
        if len(system.bare_energies_ghz) < 2:
            raise ValueError(
                f"quantity {name}: {definition.kind} labels states by bare product states, which "
                "only a composite or a hierarchical circuit has"
            )
        for _, state in definition.terms():
            if unknown := sorted(set(state) - set(system.subsystem_ids)):
                raise ValueError(
                    f"quantity {name}: unknown {unknown}; available: {list(system.subsystem_ids)}"
                )
            for owner, level in state.items():
                size = system.dimensions[system.subsystem_ids.index(owner)]
                if level >= size:
                    raise ValueError(f"quantity {name}: {owner} keeps {size} levels, not {level}")
        if definition.kind == "dispersive_shift" and definition.qubit == definition.resonator:
            raise ValueError(f"quantity {name}: the qubit and the resonator are one subsystem")
        if definition.kind == "cross_kerr" and len(set(definition.subsystems)) == 1:
            raise ValueError(f"quantity {name}: a cross-Kerr needs two subsystems")


def check_labels(system: ConstructedSystem, labels: Labels | None, levels: int) -> None:
    """Refuse a labelling the model or the reported levels do not allow."""
    if labels is None:
        return
    if len(system.bare_energies_ghz) < 2:
        raise ValueError("labels: only a composite or a hierarchical circuit has product states")
    dimension = math.prod(system.dimensions)
    if labels.method == "LX" and levels != dimension:
        raise ValueError(f"labels: LX needs every state; set levels = {dimension}")
    if labels.order is not None and sorted(labels.order) != sorted(system.subsystem_ids):
        raise ValueError(f"labels.order must name each of {list(system.subsystem_ids)} once")


def check_function(content: bytes, file: str, name: str) -> None:
    """Refuse a file that defines no such function, without running it."""
    try:
        body = ast.parse(content, filename=file).body
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"quantity file {file}: {exc}") from exc
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in body):
        raise ValueError(f"quantity file {file} defines no function {name!r} at its top level")


@functools.lru_cache
def _namespace(content: bytes, file: str) -> dict:
    namespace = {"__name__": Path(file).stem}
    exec(compile(content, file, "exec"), namespace)
    return namespace


def named_basis(system: ConstructedSystem) -> dict:
    """The basis a spectrum's stored eigenvectors and labels are in."""
    if len(system.dimensions) == 1:
        return {"kind": system.basis}
    return {
        "kind": "subsystem product",
        "factors": list(system.subsystem_ids),
        "dimensions": list(system.dimensions),
    }


def _read_only(array):
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class _Point:
    """What a quantity function receives, all read-only: later points reuse the model's arrays."""

    dimensions: tuple[int, ...]
    subsystem_ids: tuple[str, ...]
    # Values by name, `subsystem.name` for one in a referenced file.
    parameters: Mapping[str, float]
    # Operators by name, in the model's basis, each formed when it is read.
    operators: Mapping[str, np.ndarray]


def _model_fields(system: ConstructedSystem) -> dict:
    values = {}
    sources = {"": system.provenance, **system.provenance.get("subsystems", {})}
    for owner, provenance in sources.items():
        for name, item in provenance.get("parameters", {}).items():
            values[f"{owner}.{name}" if owner else name] = item["value"]
    return {
        "dimensions": system.dimensions,
        "subsystem_ids": system.subsystem_ids,
        "parameters": MappingProxyType(values),
        "operators": Formed(lambda matrix: _read_only(matrix.full()), system.operators),
    }


@dataclass(frozen=True)
class Spectrum(_Point):
    """A spectral point: its model and eigensystem."""

    # The number of lowest levels the run reports; the eigensystem is the model's whole one.
    levels: int
    energies_ghz: np.ndarray
    # Eigenvectors in columns, in the model's basis: the bare product states of several subsystems.
    vectors: np.ndarray
    # Each subsystem's own energies.
    bare_energies_ghz: tuple[np.ndarray, ...]
    # Each state's bare product state by index, or -1 where it has none.
    labels: np.ndarray | None
    method: str

    def match(self, label) -> tuple[int, float]:
        """A bare product state's dressed index, and their squared overlap."""
        if self.labels is None:
            raise ValueError("the model has no bare product states")
        label = tuple(label)
        bare = np.ravel_multi_index(label, self.dimensions)
        weights = abs(self.vectors[bare]) ** 2
        found = np.flatnonzero(self.labels == bare)
        if not len(found):
            raise ValueError(
                f"no dressed state matches {label}: the largest squared overlap, "
                f"{weights.max():.4f}, is not above 0.5"
            )
        return int(found[0]), float(weights[found[0]])

    def dressed_index(self, label) -> int:
        """The dressed index of a bare product state, one level per subsystem."""
        return self.match(label)[0]

    def bare_label(self, index) -> tuple[int, ...] | None:
        """A dressed state's bare product state, one level per subsystem, or None without one."""
        if self.labels is None or self.labels[index] < 0:
            return None
        return tuple(map(int, np.unravel_index(self.labels[index], self.dimensions)))


@dataclass(frozen=True)
class Trajectory(_Point):
    """A dynamic point: its model and evolution."""

    times_ns: np.ndarray
    # One ket or density matrix per time, in the model's basis.
    states: np.ndarray
    expectations: Mapping[str, np.ndarray]


def trajectory(system: ConstructedSystem, times_ns, states, expectations) -> Trajectory:
    return Trajectory(
        **_model_fields(system),
        times_ns=_read_only(times_ns),
        states=_read_only(states),
        expectations=MappingProxyType(
            {name: _read_only(values) for name, values in expectations.items()}
        ),
    )


def _closest(vectors: np.ndarray) -> np.ndarray:
    """DE: each dressed state takes the bare state it overlaps by more than one half."""
    weights = abs(vectors) ** 2
    best = weights.argmax(axis=0)
    return np.where(weights.max(axis=0) > MATCH, best, -1)


def _climbed(vectors: np.ndarray, dimensions, oscillators, order) -> np.ndarray:
    """LX: climb the ladder of bare states, the last axis of ``order`` first.

    From the dressed ground state, each step raises the state below by one level and takes the
    unassigned dressed state closest to it, as scqubits' lexical branch analysis does.
    """
    adjoint = vectors.conj().T
    free = np.ones(len(vectors), dtype=bool)
    dressed = np.zeros(dimensions, dtype=int)
    for levels in itertools.product(*(range(dimensions[axis]) for axis in order)):
        bare = [0] * len(dimensions)
        for axis, level in zip(order, levels):
            bare[axis] = level
        climbed = [axis for axis, level in zip(order, levels) if level]
        if climbed:
            axis = climbed[-1]
            below = bare.copy()
            below[axis] -= 1
            state = np.moveaxis(vectors[:, dressed[tuple(below)]].reshape(dimensions), axis, -1)
            raised = np.zeros_like(state)
            steps = np.arange(1, dimensions[axis])
            raised[..., 1:] = state[..., :-1] * (np.sqrt(steps) if oscillators[axis] else 1)
            raised = np.moveaxis(raised, -1, axis).ravel()
            dressed[tuple(bare)] = np.argmax(np.where(free, abs(adjoint @ raised), -1))
        free[dressed[tuple(bare)]] = False
    labels = np.empty(len(vectors), dtype=int)
    labels[dressed.ravel()] = np.arange(len(vectors))
    return labels


def solve_spectrum(
    system: ConstructedSystem, levels: int, labels: Labels | None = None
) -> Spectrum:
    """The model's eigensystem, solved once, and its states' labels."""
    energies, vectors = np.linalg.eigh(system.hamiltonian_ghz.full())
    assigned = None
    if labels is not None and labels.method == "LX":
        children = system.provenance.get("subsystems", {})
        assigned = _climbed(
            vectors,
            system.dimensions,
            [
                children.get(name, {}).get("constructor") == "oscillator"
                for name in system.subsystem_ids
            ],
            [system.subsystem_ids.index(name) for name in labels.order or system.subsystem_ids],
        )
    elif len(system.bare_energies_ghz) > 1:
        assigned = _closest(vectors)
    return Spectrum(
        **_model_fields(system),
        levels=levels,
        energies_ghz=_read_only(energies),
        vectors=_read_only(vectors),
        bare_energies_ghz=tuple(map(_read_only, system.bare_energies_ghz)),
        labels=None if assigned is None else _read_only(assigned),
        method="numpy-eigh",
    )


def _dressed_labels(spectrum):
    """The bare label of each reported dressed state, -1 where it has none."""
    bare = spectrum.labels[: spectrum.levels]
    labels = np.full((spectrum.levels, len(spectrum.dimensions)), -1)
    assigned = np.flatnonzero(bare >= 0)
    labels[assigned] = np.transpose(np.unravel_index(bare[assigned], spectrum.dimensions))
    overlaps = abs(spectrum.vectors[bare[assigned], assigned]) ** 2
    return labels, float(overlaps.min()) if len(overlaps) else None


def _built_in(definition, spectrum):
    """A built-in quantity's value, and the smallest squared overlap of the states it uses."""
    if definition.kind == "dressed_labels":
        return _dressed_labels(spectrum)
    value, overlaps = 0.0, []
    for coefficient, state in definition.terms():
        label = tuple(state.get(owner, 0) for owner in spectrum.subsystem_ids)
        index, overlap = spectrum.match(label)
        if index >= spectrum.levels:
            raise ValueError(
                f"{label} is dressed state {index}, outside the run's {spectrum.levels} levels"
            )
        value += coefficient * spectrum.energies_ghz[index]
        overlaps.append(overlap)
    if definition.kind == "lamb_shift":
        bare = spectrum.bare_energies_ghz[spectrum.subsystem_ids.index(definition.subsystem)]
        value -= bare[1] - bare[0]
    return value, min(overlaps)


def quantity_shape(definition, system: ConstructedSystem, levels: int | None) -> tuple[int, ...]:
    """The shape a quantity has at every point."""
    if isinstance(definition, PythonQuantity):
        return tuple(definition.shape)
    if definition.kind == "dressed_labels":
        return levels, len(system.dimensions)
    return ()


def assemble_grids(plan, rows: dict[int, dict], shape) -> dict[str, np.ndarray]:
    """The grids a sweep's base plan declares, empty at points without a value.

    ``rows`` maps points to their reported values.
    """
    definition = plan.definition
    sizes = {
        f"observable.{name}": () for name in (plan.request.observables if plan.request else ())
    }
    for name, item in definition.quantities.items():
        sizes[f"quantity.{name}"] = quantity_shape(item, plan.system, definition.levels)
        if not isinstance(item, PythonQuantity):
            sizes[f"overlap.{name}"] = ()
    grids = {}
    for name, size in sizes.items():
        present = {
            index: row[name]
            for index, row in rows.items()
            if name in row and row[name].shape == size
        }
        kinds = {value.dtype.kind for value in present.values()}
        grid = np.full(
            (int(np.prod(shape)), *size), np.nan, dtype=complex if "c" in kinds else float
        )
        for index, value in present.items():
            grid[index] = value
        grids[name] = grid.reshape(*shape, *size)
    return grids


def number_grids(grids: dict[str, np.ndarray], shape) -> dict[str, np.ndarray]:
    """The grids a sweep result repeats by metric name: real numbers, not overlaps."""
    return {
        metric_name(name): values
        for name, values in grids.items()
        if metric_name(name) and values.shape == tuple(shape) and values.dtype.kind != "c"
    }


def evaluate(definitions: dict, data, functions: dict[str, bytes]) -> tuple[dict, list]:
    """Arrays of the requested quantities, and the unavailable ones with their reasons."""
    from entanglix.runner import failure_message

    arrays, unavailable = {}, []
    for name, definition in definitions.items():
        overlap = None
        try:
            if isinstance(definition, PythonQuantity):
                namespace = _namespace(functions[definition.file], definition.file)
                value = np.array(namespace[definition.function](data))
                if value.shape != tuple(definition.shape):
                    raise ValueError(
                        f"returned shape {value.shape}; the spec declares {tuple(definition.shape)}"
                    )
            else:
                value, overlap = _built_in(definition, data)
                value = np.array(value)
            if value.dtype.kind not in "biufc" or not np.isfinite(value).all():
                raise ValueError("a quantity is a finite number or an array of them")
        except Exception as exc:
            reason = failure_message(exc)
            if isinstance(definition, PythonQuantity):
                traceback.print_exc()
                reason = f"{type(exc).__name__}: {exc}"
            unavailable.append({"quantity": name, "reason": reason})
            continue
        arrays[f"quantity.{name}"] = value
        if overlap is not None:
            arrays[f"overlap.{name}"] = np.array(overlap)
    return arrays, unavailable


def reported_values(observables: dict[str, np.ndarray], arrays: dict) -> dict[str, np.ndarray]:
    """What a point reports: final expectations, quantities and the overlaps they rest on.

    A Hermitian observable's expectation is real; any other stays complex.
    """
    values = {}
    for name, operator in observables.items():
        final = arrays[f"observable.{name}"][-1]
        if not np.isfinite(final):
            raise ValueError(f"observable {name}: nonfinite final expectation")
        hermitian = np.allclose(operator, operator.conj().T, rtol=0, atol=1e-12)
        values[f"observable.{name}"] = np.array(final.real if hermitian else complex(final))
    for name, value in arrays.items():
        if name.startswith(("quantity.", "overlap.")):
            values[name] = value
    return values


def metric_name(name: str) -> str | None:
    """The name a reported value has among the metrics; overlaps are kept apart."""
    group, _, metric = name.partition(".")
    return metric if group in {"observable", "quantity"} else None


def real_number(value: np.ndarray) -> bool:
    return value.ndim == 0 and value.dtype.kind != "c"


def metrics_of(values: dict[str, np.ndarray]) -> dict[str, float]:
    """The real numbers among a point's values; complex values and arrays stay in the archive."""
    return {
        metric_name(name): float(value)
        for name, value in values.items()
        if metric_name(name) and real_number(value)
    }


def archived_only(values: dict[str, np.ndarray]) -> list[str]:
    return [
        metric_name(name)
        for name, value in values.items()
        if metric_name(name) and not real_number(value)
    ]
