"""Observables and quantities a job computes, by built-in formulas or a user's function."""

import ast
import functools
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from entanglix.models import ConstructedSystem, StrictModel, unavailable_operators

# A bare and a dressed state match above a squared overlap of 0.5, so each has at most one match.
# The margin keeps rounding from giving an equal mixture two.
MATCH = 0.5 + 1e-9
# One model's states agree within this between solvers; only another set of states exceeds it.
SAME_STATES_ATOL = 1e-6


class Population(StrictModel):
    kind: Literal["population"]
    subsystem: str
    level: int = Field(strict=True, ge=0)


class Coherence(StrictModel):
    kind: Literal["coherence"]
    subsystem: str


Observable = Annotated[Population | Coherence, Field(discriminator="kind")]


def observable_operator(system, definition):
    if isinstance(definition, str):
        if definition not in system.operators:
            if reason := unavailable_operators(system.provenance).get(definition):
                raise ValueError(f"observable operator {definition!r} is unavailable: {reason}")
            raise ValueError(f"unknown observable operator: {definition}")
        return system.operators[definition]
    if definition.subsystem not in system.subsystem_ids:
        raise ValueError(f"unknown population subsystem: {definition.subsystem}")
    axis = system.subsystem_ids.index(definition.subsystem)
    level = definition.level if definition.kind == "population" else 1
    if level >= system.dimensions[axis]:
        raise ValueError("population level exceeds the subsystem's retained basis")
    result = np.ones((1, 1))
    for index, size in enumerate(system.dimensions):
        local = np.eye(size)
        if index == axis:
            local = np.zeros((size, size))
            if definition.kind == "population":
                local[level, level] = 1
            else:
                local[1, 0] = 1
        result = np.kron(result, local)
    return result


class _Labelled(StrictModel):
    """A quantity of dressed states named by the bare product states they match."""

    ordering: Literal["DE", "LX", "BE"] = "DE"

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
        basis = system.product_basis
        if basis is None:
            raise ValueError(
                f"quantity {name}: {definition.kind} labels states by bare product states, which "
                "only a composite or a hierarchical circuit has"
            )
        for _, state in definition.terms():
            if unknown := sorted(set(state) - set(basis.factors)):
                raise ValueError(
                    f"quantity {name}: unknown {unknown}; available: {list(basis.factors)}"
                )
            for factor, level in state.items():
                size = basis.dimensions[basis.factors.index(factor)]
                if level >= size:
                    raise ValueError(f"quantity {name}: {factor} keeps {size} levels, not {level}")
        if definition.kind == "dispersive_shift" and definition.qubit == definition.resonator:
            raise ValueError(f"quantity {name}: the qubit and the resonator are one subsystem")
        if definition.kind == "cross_kerr" and len(set(definition.subsystems)) == 1:
            raise ValueError(f"quantity {name}: a cross-Kerr needs two subsystems")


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
    product = system.product_basis
    if product is None:
        return {"kind": system.basis}
    return {
        "kind": product.kind,
        "factors": list(product.factors),
        "dimensions": list(product.dimensions),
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
    # Operators by name, in the model's basis.
    operators: Mapping[str, np.ndarray]


def _model_fields(system: ConstructedSystem) -> dict:
    values = {}
    sources = {"": system.provenance, **system.provenance.get("subsystems", {})}
    for owner, provenance in sources.items():
        for name, item in provenance.get("parameters", {}).items():
            values[f"{owner}.{name}" if owner else name] = item["value"]
    operators = {name: _read_only(value) for name, value in system.operators.items()}
    return {
        "dimensions": system.dimensions,
        "subsystem_ids": system.subsystem_ids,
        "parameters": MappingProxyType(values),
        "operators": MappingProxyType(operators),
    }


@dataclass(frozen=True)
class Spectrum(_Point):
    """A spectral point: its model and eigensystem."""

    # The number of lowest levels the run reports; the eigensystem is the model's whole one.
    levels: int
    energies_ghz: np.ndarray
    # Eigenvectors in columns, in the model's basis.
    vectors: np.ndarray
    # The same columns in the bare product basis, and its factors' names and bare energies.
    overlaps: np.ndarray | None
    factors: tuple[str, ...]
    bare_energies_ghz: tuple[np.ndarray, ...]
    # The dressed index an LX or BE lookup assigns to each bare state, or why it has none.
    assignments: Mapping[str, np.ndarray | str]
    method: str

    @property
    def bare_dimensions(self) -> tuple[int, ...]:
        return tuple(len(energies) for energies in self.bare_energies_ghz)

    def assigned(self, ordering: str) -> np.ndarray:
        found = self.assignments.get(ordering, f"no quantity requests {ordering} labels")
        if isinstance(found, str):
            raise ValueError(found)
        return found

    def match(self, label, ordering="DE") -> tuple[int, float]:
        """A bare product state's dressed index, and their squared overlap."""
        if self.overlaps is None:
            raise ValueError("the model has no bare product states")
        label = tuple(label)
        bare = np.ravel_multi_index(label, self.bare_dimensions)
        weights = abs(self.overlaps[bare]) ** 2
        if ordering == "DE":
            index = weights.argmax()
            if weights[index] <= MATCH:
                raise ValueError(
                    f"no dressed state matches {label}: the largest squared overlap, "
                    f"{weights[index]:.4f}, is not above 0.5"
                )
        else:
            index = self.assigned(ordering)[bare]
            if index is None or index >= len(weights):
                raise ValueError(f"{ordering} assigns {label} no retained dressed state")
        return int(index), float(weights[index])

    def dressed_index(self, label, ordering="DE") -> int:
        """The dressed index of a bare product state, one level per factor."""
        return self.match(label, ordering)[0]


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


def _lookup(system: ConstructedSystem, ordering: str):
    """A branch analysis's dressed indices, and the eigensystem they number.

    The eigenvectors are given in the model's basis and in the bare product basis.
    """
    product = system.product_basis
    space = system.hilbert_space()
    space.generate_lookup(ordering=ordering)
    count = len(system.hamiltonian_ghz)
    energies = np.asarray(space["evals"][0])[:count]
    overlaps = np.column_stack([state.full()[:, 0] for state in space["evecs"][0][:count]])
    vectors = overlaps
    if product.vectors is not None:
        # A circuit keeps some of the product's states, whose span must be the lookup's.
        vectors = product.vectors.conj().T @ overlaps
        if not np.allclose(product.vectors @ vectors, overlaps, rtol=0, atol=SAME_STATES_ATOL):
            raise ValueError("the lookup's lowest states are not the circuit's retained states")
    if not np.allclose(
        system.hamiltonian_ghz @ vectors, vectors * energies, rtol=0, atol=SAME_STATES_ATOL
    ):
        raise ValueError("the lookup's states are not eigenstates of the model")
    return np.asarray(space["dressed_indices"][0]).ravel(), energies, vectors, overlaps


def solve_spectrum(system: ConstructedSystem, levels: int, definitions: dict) -> Spectrum:
    """The model's eigensystem, solved once; an LX or BE lookup supplies it with its labels."""
    from entanglix.runner import failure_message

    product = system.product_basis
    assignments = {}
    solved = None
    for ordering in {getattr(item, "ordering", "DE") for item in definitions.values()} - {"DE"}:
        try:
            assigned, *solved = _lookup(system, ordering)
            assignments[ordering], method = _read_only(assigned), "scqubits-lookup"
        except Exception as exc:
            # Its quantities are unavailable; the rest of the point does not need the lookup.
            assignments[ordering] = f"{ordering} labels failed: {failure_message(exc)}"
    if solved is None and product is not None and product.vectors is not None:
        # The circuit's construction solved it: its model is diagonal in its own eigenstates.
        energies = np.diag(system.hamiltonian_ghz).real
        solved, method = (energies, np.eye(len(energies)), product.vectors), "scqubits-circuit"
    elif solved is None:
        energies, vectors = np.linalg.eigh(system.hamiltonian_ghz)
        solved, method = (energies, vectors, None if product is None else vectors), "numpy-eigh"
    energies, vectors, overlaps = solved
    return Spectrum(
        **_model_fields(system),
        levels=levels,
        energies_ghz=_read_only(energies),
        vectors=_read_only(vectors),
        overlaps=None if overlaps is None else _read_only(overlaps),
        factors=() if product is None else product.factors,
        bare_energies_ghz=()
        if product is None
        else tuple(_read_only(values) for values in product.energies_ghz),
        assignments=MappingProxyType(assignments),
        method=method,
    )


def _dressed_labels(spectrum, ordering):
    """The bare label of each reported dressed state, -1 where it has none."""
    weights = abs(spectrum.overlaps[:, : spectrum.levels]) ** 2
    bare = np.full(spectrum.levels, -1)
    if ordering == "DE":
        best = weights.argmax(axis=0)
        matched = weights[best, np.arange(spectrum.levels)] > MATCH
        bare[matched] = best[matched]
    else:
        for state, index in enumerate(spectrum.assigned(ordering)):
            if index is not None and index < spectrum.levels:
                bare[index] = state
    labels = np.full((spectrum.levels, len(spectrum.factors)), -1)
    [assigned] = np.nonzero(bare >= 0)
    labels[assigned] = np.transpose(np.unravel_index(bare[assigned], spectrum.bare_dimensions))
    overlaps = weights[bare[assigned], assigned]
    return labels, float(overlaps.min()) if len(overlaps) else None


def _built_in(definition, spectrum):
    """A built-in quantity's value, and the smallest squared overlap of the states it uses."""
    if definition.kind == "dressed_labels":
        return _dressed_labels(spectrum, definition.ordering)
    value, overlaps = 0.0, []
    for coefficient, state in definition.terms():
        label = tuple(state.get(factor, 0) for factor in spectrum.factors)
        index, overlap = spectrum.match(label, definition.ordering)
        if index >= spectrum.levels:
            raise ValueError(
                f"{label} is dressed state {index}, outside the run's {spectrum.levels} levels"
            )
        value += coefficient * spectrum.energies_ghz[index]
        overlaps.append(overlap)
    if definition.kind == "lamb_shift":
        bare = spectrum.bare_energies_ghz[spectrum.factors.index(definition.subsystem)]
        value -= bare[1] - bare[0]
    return value, min(overlaps)


def quantity_shape(definition, system: ConstructedSystem, levels: int | None) -> tuple[int, ...]:
    """The shape a quantity has at every point."""
    if isinstance(definition, PythonQuantity):
        return tuple(definition.shape)
    if definition.kind == "dressed_labels":
        return levels, len(system.product_basis.factors)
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
