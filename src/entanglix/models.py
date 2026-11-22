"""Authored system specifications and the first CPU model construction path."""

from __future__ import annotations

import functools
import hashlib
import io
import itertools
import math
import tomllib
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile

import numpy as np
import scipy.sparse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from scipy.constants import e, h


class SpecError(ValueError):
    """A system cannot be validated or constructed as authored."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Units(StrictModel):
    energy: Literal["GHz"]
    time: Literal["ns"]


class UniformPrior(StrictModel):
    kind: Literal["uniform"]
    lower: float
    upper: float

    @model_validator(mode="after")
    def check_bounds(self) -> UniformPrior:
        if not (
            math.isfinite(self.lower) and math.isfinite(self.upper) and self.lower < self.upper
        ):
            raise ValueError("uniform prior requires finite lower < upper")
        return self


class Parameter(StrictModel):
    value: float
    unit: Literal["GHz", "ns", "1/ns", "fF", "nH", "Phi0", "dimensionless"]
    source: str | None = None
    prior: UniformPrior | None = None

    @model_validator(mode="after")
    def check_value(self) -> Parameter:
        if not math.isfinite(self.value):
            raise ValueError("parameter value must be finite")
        return self


class Quantity(StrictModel):
    value: float
    unit: Literal["GHz", "ns", "1/ns", "fF", "nH", "Phi0", "dimensionless"]

    @model_validator(mode="after")
    def check_value(self) -> Quantity:
        if not math.isfinite(self.value):
            raise ValueError("quantity value must be finite")
        return self


class ParameterRef(StrictModel):
    parameter: str


Value = ParameterRef | Quantity


class Branch(StrictModel):
    id: str = Field(min_length=1)
    kind: Literal["JJ", "C", "L"]
    nodes: list[int] = Field(min_length=2, max_length=2)
    josephson_energy: Value | None = None
    charging_energy: Value | None = None
    capacitance: Value | None = None
    inductive_energy: Value | None = None
    inductance: Value | None = None

    @model_validator(mode="after")
    def check_fields(self) -> Branch:
        if self.nodes[0] == self.nodes[1]:
            raise ValueError("branch endpoints must differ")
        if self.kind in ("JJ", "C"):
            if (self.charging_energy is None) == (self.capacitance is None):
                raise ValueError(
                    "JJ/C branch requires exactly one of charging_energy or capacitance"
                )
            if self.kind == "JJ" and self.josephson_energy is None:
                raise ValueError("JJ branch requires josephson_energy")
            if self.kind == "C" and self.josephson_energy is not None:
                raise ValueError("C branch cannot have josephson_energy")
            if self.inductive_energy is not None or self.inductance is not None:
                raise ValueError("JJ/C branch cannot have inductive quantities")
        else:
            if (self.inductive_energy is None) == (self.inductance is None):
                raise ValueError("L branch requires exactly one of inductive_energy or inductance")
            if any(
                x is not None
                for x in (self.charging_energy, self.capacitance, self.josephson_energy)
            ):
                raise ValueError("L branch cannot have charging or Josephson quantities")
        return self


class FluxBias(StrictModel):
    branch: str
    value: float | ParameterRef
    unit: Literal["Phi0"] | None = None

    @model_validator(mode="after")
    def check_value(self) -> FluxBias:
        if isinstance(self.value, ParameterRef):
            if self.unit is not None:
                raise ValueError("a flux parameter reference takes the parameter's unit; omit unit")
        elif self.unit is None:
            raise ValueError('a literal external flux requires unit = "Phi0"')
        elif not math.isfinite(self.value):
            raise ValueError("external flux must be finite")
        return self


class CircuitSpec(StrictModel):
    kind: Literal["circuit"]
    nodes: list[int]
    ground: int
    offset_charges: dict[str, float | ParameterRef]
    branches: list[Branch]
    transformation: list[list[float]] | None = None
    external_fluxes: list[FluxBias] = Field(default_factory=list)


class OperatorsSpec(StrictModel):
    kind: Literal["operators"]
    dimensions: list[int]
    basis: str
    array_file: str
    hamiltonian: str
    operators: dict[str, str]


class SubsystemSpec(StrictModel):
    id: str = Field(min_length=1)
    source: str | None = None
    kind: Literal["oscillator", "transmon", "fluxonium"] | None = None
    frequency: Value | None = None
    josephson_energy: Value | None = None
    charging_energy: Value | None = None
    inductive_energy: Value | None = None
    ng: float | ParameterRef | None = None
    flux: Value | None = None
    cutoff: int | None = None
    retained_levels: int | None = None

    @model_validator(mode="after")
    def check_kind(self) -> SubsystemSpec:
        fields = {
            "source": {"source"},
            "oscillator": {"frequency", "retained_levels"},
            "transmon": {"josephson_energy", "charging_energy", "ng", "cutoff", "retained_levels"},
            "fluxonium": {
                "josephson_energy",
                "charging_energy",
                "inductive_energy",
                "flux",
                "cutoff",
                "retained_levels",
            },
        }
        choice = "source" if self.source is not None else self.kind
        if choice not in fields or (self.source is not None and self.kind is not None):
            raise ValueError("subsystem requires a source or one constructor kind")
        supplied = {
            key
            for key in fields["fluxonium"] | fields["transmon"] | fields["oscillator"] | {"source"}
            if getattr(self, key) is not None
        }
        if supplied != fields[choice]:
            raise ValueError(f"{choice} subsystem requires exactly {sorted(fields[choice])}")
        if self.retained_levels is not None and self.retained_levels < 2:
            raise ValueError("subsystem retained_levels must be at least 2")
        if self.cutoff is not None and self.cutoff < 1:
            raise ValueError("subsystem cutoff must be positive")
        if self.ng is not None and not (
            isinstance(self.ng, ParameterRef) or math.isfinite(self.ng)
        ):
            raise ValueError("ng must be finite")
        return self


class Interaction(StrictModel):
    coefficient: Value
    factors: list[str] = Field(min_length=1)
    add_hermitian_conjugate: bool = False


class CompositeSpec(StrictModel):
    kind: Literal["composite"]
    subsystems: list[SubsystemSpec] = Field(min_length=2)
    interactions: list[Interaction] = Field(default_factory=list)


ModelSpec = Annotated[CircuitSpec | OperatorsSpec | CompositeSpec, Field(discriminator="kind")]


class Truncation(StrictModel):
    cutoffs: dict[str, int]
    retained_levels: int = Field(gt=0)
    hierarchy: list[list[int]] | None = None
    hierarchy_levels: list[int] | None = None

    @model_validator(mode="after")
    def check_hierarchy(self) -> Truncation:
        if (self.hierarchy is None) != (self.hierarchy_levels is None):
            raise ValueError("hierarchy and hierarchy_levels are declared together")
        return self


class Dissipator(StrictModel):
    id: str
    factors: list[str]
    rate: Value


class Drive(StrictModel):
    id: str = Field(min_length=1)
    factors: list[str] = Field(min_length=1)


class SystemSpec(StrictModel):
    format_version: Literal[1, 2, 3]
    id: str = Field(min_length=1)
    units: Units
    parameters: dict[str, Parameter] = Field(default_factory=dict)
    model: ModelSpec
    truncation: Truncation | None = None
    drives: list[Drive] = Field(default_factory=list)
    dissipators: list[Dissipator] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_version(self) -> SystemSpec:
        if self.format_version == 1 and self.truncation and self.truncation.hierarchy is not None:
            raise ValueError("truncation.hierarchy requires format_version = 2")
        offsets = (
            [item.ng for item in self.model.subsystems]
            if isinstance(self.model, CompositeSpec)
            else list(self.model.offset_charges.values())
            if isinstance(self.model, CircuitSpec)
            else []
        )
        if self.format_version < 3 and any(isinstance(value, ParameterRef) for value in offsets):
            raise ValueError("an offset charge parameter reference requires format_version = 3")
        return self


@dataclass(frozen=True)
class TensorTerm:
    coefficient_ghz: complex
    factors: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class ProductBasis:
    """The bare product states that dressed-state labels refer to."""

    kind: Literal["subsystem product", "group product"]
    # Subsystem IDs in tensor order, or a hierarchical circuit's groups.
    factors: tuple[str, ...]
    energies_ghz: tuple[np.ndarray, ...]
    # A hierarchical circuit's retained eigenstates in this basis, kept from its construction.
    vectors: np.ndarray | None = None

    @property
    def dimensions(self) -> tuple[int, ...]:
        return tuple(len(energies) for energies in self.energies_ghz)


@dataclass(frozen=True)
class ConstructedSystem:
    id: str
    hamiltonian_ghz: np.ndarray
    operators: dict[str, np.ndarray]
    dissipators: dict[str, tuple[np.ndarray, float]]
    dimensions: tuple[int, ...]
    basis: str
    provenance: dict[str, object]
    drives: dict[str, np.ndarray] = field(default_factory=dict)
    subsystem_ids: tuple[str, ...] = ()
    hamiltonian_terms: tuple[TensorTerm, ...] = ()
    operator_factors: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)
    drive_factors: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)
    dissipator_factors: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)
    # Retained eigenstates in the charge basis of a single periodic circuit coordinate.
    charge_basis_vectors: np.ndarray | None = None
    # The scqubits HilbertSpace built at load; a model derived with another Hamiltonian has none.
    scqubits_space: object | None = field(default=None, repr=False, compare=False)
    product_basis: ProductBasis | None = field(default=None, repr=False, compare=False)

    def qutip_hamiltonian(self):
        import qutip as qt

        return qt.Qobj(self.hamiltonian_ghz, dims=[list(self.dimensions), list(self.dimensions)])

    def hilbert_space(self):
        """The scqubits `HilbertSpace` of a composite or a hierarchical circuit, for labels."""
        if self.scqubits_space is None:
            raise ValueError(
                f"{self.id} provides no HilbertSpace: only a loaded composite or hierarchical "
                "circuit does, not a single-coordinate circuit, an explicit model, or a model "
                "derived with another Hamiltonian"
            )
        return self.scqubits_space


@dataclass(frozen=True)
class _Leaf:
    """A subsystem as a composite's `HilbertSpace` takes it."""

    subsystem: object
    energies: np.ndarray
    vectors: np.ndarray
    # Operators in the subsystem's own basis, offset-relative; the export projects them on vectors.
    native: dict[str, object]
    # An explicit subsystem's off-diagonal Hamiltonian, a term on that subsystem alone.
    local: np.ndarray | None = None


@functools.cache
def _declared_class():
    from scqubits.core.qubit_base import QuantumSystem

    class Declared(QuantumSystem):
        """An explicit-operator subsystem whose bare states are its declared basis states."""

        def __init__(self, energies: np.ndarray):
            # First, as in scqubits' classes: subsystems compare by attributes, the ID leading.
            super().__init__(id_str=None)
            self.energies = energies
            self.truncated_dim = len(energies)

        @staticmethod
        def default_params():
            return {}

        def hilbertdim(self):
            return self.truncated_dim

        def eigenvals(self, evals_count=None):
            return self.energies[:evals_count]

        def eigensys(self, evals_count=None):
            return self.energies[:evals_count], np.eye(self.truncated_dim)[:, :evals_count]

    return Declared


def _declared_leaf(system: ConstructedSystem) -> _Leaf:
    """Declared states in declared order, the diagonal as bare energies."""
    hamiltonian = system.hamiltonian_ghz
    energies = np.real(np.diag(hamiltonian))
    local = hamiltonian - np.diag(energies)
    return _Leaf(
        _declared_class()(energies),
        energies,
        np.eye(len(energies)),
        dict(system.operators),
        local if np.any(local) else None,
    )


def _shifted(operator, offset: float):
    """The operator minus offset times the identity, kept sparse when it is sparse."""
    if offset == 0:
        return operator
    size = operator.shape[0]
    identity = (
        scipy.sparse.identity(size, format="csc")
        if scipy.sparse.issparse(operator)
        else np.eye(size)
    )
    return operator - offset * identity


def _resolved(value: Value, parameters: dict[str, Parameter], unit: str, label: str) -> float:
    if isinstance(value, ParameterRef):
        if value.parameter not in parameters:
            raise SpecError(f"{label}: unknown parameter {value.parameter!r}")
        quantity = parameters[value.parameter]
    else:
        quantity = value
    if quantity.unit != unit:
        raise SpecError(f"{label}: expected {unit}, received {quantity.unit}")
    return quantity.value


def _offset(value: float | ParameterRef, parameters: dict[str, Parameter], label: str) -> float:
    if isinstance(value, ParameterRef):
        return _resolved(value, parameters, "dimensionless", label)
    if not math.isfinite(value):
        raise SpecError(f"{label}: expected a finite value")
    return value


def _positive(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise SpecError(f"{label}: expected a positive finite value")
    return value


def _charging_energy(branch: Branch, parameters: dict[str, Parameter]) -> float:
    if branch.charging_energy is not None:
        return _positive(_resolved(branch.charging_energy, parameters, "GHz", branch.id), branch.id)
    capacitance_ff = _positive(
        _resolved(branch.capacitance, parameters, "fF", branch.id), branch.id
    )
    return e**2 / (2 * h * capacitance_ff * 1e-15 * 1e9)


def _inductive_energy(branch: Branch, parameters: dict[str, Parameter]) -> float:
    if branch.inductive_energy is not None:
        return _positive(
            _resolved(branch.inductive_energy, parameters, "GHz", branch.id), branch.id
        )
    inductance_nh = _positive(_resolved(branch.inductance, parameters, "nH", branch.id), branch.id)
    return (h / (2 * e * 2 * math.pi)) ** 2 / (inductance_nh * 1e-9 * h * 1e9)


def hierarchy_problem(
    coordinates: dict[str, str],
    cutoffs: dict[str, int],
    groups: list[list[int]],
    levels: list[int],
    retained_levels: int,
) -> str:
    """Why these hierarchy levels cannot be kept, or an empty string."""
    # scqubits' truncated harmonic construction adds a spurious state at index N/2, which lies
    # above at least N/2 states of any group holding that coordinate.
    for group, count in zip(groups, levels, strict=True):
        for index in group:
            cutoff = cutoffs[f"theta{index}"]
            if coordinates[f"theta{index}"] == "extended" and count > cutoff // 2:
                return (
                    f"truncation: harmonic cutoff theta{index} = {cutoff} gives at most "
                    f"{cutoff // 2} usable levels to group {group}; set theta{index} to at "
                    f"least {2 * count}"
                )
    # scqubits' sparse eigensolver returns at most two fewer states than its basis holds.
    sizes = [
        math.prod(
            2 * cutoffs[f"theta{index}"] + 1
            if coordinates[f"theta{index}"] == "periodic"
            else cutoffs[f"theta{index}"]
            for index in group
        )
        for group in groups
    ]
    for index, (group, size, count) in enumerate(zip(groups, sizes, levels, strict=True)):
        if count > size - 2:
            return (
                f"truncation.hierarchy_levels[{index}] = {count} exceeds {size - 2}, the most "
                f"kept from group {group}'s {size} construction states"
            )
    product = math.prod(levels)
    if retained_levels > product - 2:
        return (
            f"truncation.retained_levels = {retained_levels} exceeds {product - 2}, the most "
            f"kept from the groups' {product} product states"
        )
    return ""


def _tensor(factors: tuple[np.ndarray, ...]) -> np.ndarray:
    result = np.array([[1]], dtype=np.complex128)
    for factor in factors:
        result = np.kron(result, factor)
    return result


def _scqubits():
    import scqubits as scq

    if scq.get_units() != "GHz":
        raise SpecError(f"scqubits units must be GHz, currently {scq.get_units()}")
    return scq


def _array(value: np.ndarray, dimension: int, label: str) -> np.ndarray:
    if value.shape != (dimension, dimension):
        raise SpecError(f"{label}: expected matrix shape ({dimension}, {dimension})")
    if value.dtype.kind not in "iufc" or not np.all(np.isfinite(value)):
        raise SpecError(f"{label}: expected a finite numeric matrix")
    return np.asarray(value, dtype=np.complex128)


def _construct_operators(file: _SystemFile):
    spec, source = file.spec, file.source
    model = spec.model
    if spec.truncation is not None:
        raise SpecError("operators model has a declared basis; omit truncation")
    if len(model.dimensions) != 1 or model.dimensions[0] < 2:
        raise SpecError("operators model requires one dimension of at least 2")
    if not model.basis.strip():
        raise SpecError("model.basis must name the declared array basis")
    asset_name = Path(model.array_file)
    if asset_name.name != model.array_file or asset_name.suffix != ".npz":
        raise SpecError("model.array_file must name an NPZ file beside the system spec")
    asset = (source.parent / asset_name).resolve()
    if asset.parent != source.parent:
        raise SpecError(
            f"model.array_file: {model.array_file!r} resolves outside the spec's directory"
        )
    if not asset.is_file():
        raise SpecError(f"model.array_file: missing NPZ file beside the spec: {model.array_file!r}")
    try:
        content = file.read(model.array_file)
    except OSError as exc:
        raise SpecError(f"model.array_file: cannot read {model.array_file!r}: {exc}") from exc
    dimension = model.dimensions[0]
    try:
        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            if model.hamiltonian not in archive:
                raise SpecError(f"model.hamiltonian: missing NPZ key {model.hamiltonian!r}")
            hamiltonian = _array(archive[model.hamiltonian], dimension, "model.hamiltonian")
            operators = {}
            for name, key in model.operators.items():
                if key not in archive:
                    raise SpecError(f"model.operators.{name}: missing NPZ key {key!r}")
                operators[name] = _array(archive[key], dimension, f"model.operators.{name}")
    except (OSError, ValueError, TypeError, BadZipFile) as exc:
        raise SpecError(f"model.array_file: cannot read numeric NPZ: {exc}") from exc
    return (
        hamiltonian,
        operators,
        (dimension,),
        model.basis,
        {"asset_sha256": hashlib.sha256(content).hexdigest()},
    )


def _determinant(rows: list[list[int]]) -> int:
    """Exact determinant of a square integer matrix, by fraction-free (Bareiss) elimination."""
    rows = [list(row) for row in rows]
    sign, previous = 1, 1
    for k in range(len(rows) - 1):
        if rows[k][k] == 0:
            swap = next((i for i in range(k + 1, len(rows)) if rows[i][k]), None)
            if swap is None:
                return 0
            rows[k], rows[swap], sign = rows[swap], rows[k], -sign
        for i in range(k + 1, len(rows)):
            for j in range(k + 1, len(rows)):
                rows[i][j] = (rows[i][j] * rows[k][k] - rows[i][k] * rows[k][j]) // previous
        previous = rows[k][k]
    return sign * rows[-1][-1]


def _primitive(columns: list[list[int]]) -> bool:
    """Whether integer columns extend to a unimodular basis: their maximal minors have gcd 1."""
    width = len(columns[0])
    minors = (
        _determinant([columns[row] for row in chosen])
        for chosen in itertools.combinations(range(len(columns)), width)
    )
    return math.gcd(*minors) == 1


@dataclass(frozen=True)
class _CircuitValues:
    """A circuit specification's numbers, as its scqubits circuit takes them."""

    # (branch index, "EJ", "EC" or "EL"), in GHz.
    branches: dict[tuple[int, str], float]
    fluxes: tuple[float, ...]
    # One per non-ground node, in node order.
    offsets: tuple[float, ...]


_BRANCH_QUANTITIES = {"L": ("EL",), "C": ("EC",), "JJ": ("EJ", "EC")}


def _circuit_values(spec: SystemSpec) -> _CircuitValues:
    """Check the declarations and resolve the values, without building the circuit."""
    model, parameters = spec.model, spec.parameters
    if model.ground != 0 or model.nodes != list(range(len(model.nodes))) or len(model.nodes) < 2:
        raise SpecError("circuit nodes must be [0, ..., N] with ground 0")
    if len({branch.id for branch in model.branches}) != len(model.branches):
        raise SpecError("model.branches: branch IDs must be unique")
    if any(not set(branch.nodes) <= set(model.nodes) for branch in model.branches):
        raise SpecError("circuit branch endpoints must be declared nodes")
    if not model.branches or not any(branch.kind in ("JJ", "L") for branch in model.branches):
        raise SpecError("circuit requires at least one JJ or L branch")
    if spec.truncation is None:
        raise SpecError("circuit requires truncation.cutoffs and retained_levels")
    branches = {}
    for index, branch in enumerate(model.branches):
        if branch.kind == "L":
            branches[index, "EL"] = _inductive_energy(branch, parameters)
            continue
        branches[index, "EC"] = _charging_energy(branch, parameters)
        if branch.kind == "JJ":
            branches[index, "EJ"] = _positive(
                _resolved(branch.josephson_energy, parameters, "GHz", branch.id), branch.id
            )
    fluxes = tuple(
        _resolved(bias.value, parameters, "Phi0", f"external_fluxes.{bias.branch}")
        if isinstance(bias.value, ParameterRef)
        else bias.value
        for bias in model.external_fluxes
    )
    nodes = [str(index) for index in model.nodes[1:]]
    if not set(model.offset_charges) <= set(nodes):
        raise SpecError("offset_charges must use finite values on declared non-ground nodes")
    offsets = tuple(
        _offset(model.offset_charges.get(node, 0.0), parameters, f"offset_charges.{node}")
        for node in nodes
    )
    return _CircuitValues(branches, fluxes, offsets)


def _circuit_structure(spec: SystemSpec) -> dict:
    """Everything a circuit's construction depends on besides its values."""
    model = spec.model
    return {
        "branches": [(branch.id, branch.kind, branch.nodes) for branch in model.branches],
        "nodes": model.nodes,
        "transformation": model.transformation,
        "closures": [bias.branch for bias in model.external_fluxes],
        "offsets": sorted(model.offset_charges),
        "truncation": spec.truncation.model_dump(),
    }


@contextmanager
def _circuit_errors():
    try:
        yield
    except SpecError:
        raise
    except (ValueError, RuntimeError, KeyError, AttributeError, np.linalg.LinAlgError) as exc:
        raise SpecError(f"circuit construction failed: {exc}") from exc


class _Circuit:
    """A scqubits circuit built once for its structure, with its current values solved."""

    def __init__(self, spec: SystemSpec, values: _CircuitValues, varied: set[str]):
        self.structure = _circuit_structure(spec)
        self.values = values
        # Only a varied parameter's branch values become scqubits symbols, set in place later.
        self.symbols = {}
        for index, branch in enumerate(spec.model.branches):
            sources = {
                "EJ": branch.josephson_energy,
                "EC": branch.charging_energy or branch.capacitance,
                "EL": branch.inductive_energy or branch.inductance,
            }
            for quantity in _BRANCH_QUANTITIES[branch.kind]:
                source = sources[quantity]
                if isinstance(source, ParameterRef) and source.parameter in varied:
                    self.symbols[index, quantity] = f"{quantity}b{index}"
        with _circuit_errors():
            self._build(spec)
            self._solve()

    def accepts(self, spec: SystemSpec, values: _CircuitValues) -> bool:
        """Whether the specification differs only in values this circuit can set in place."""
        return self.structure == _circuit_structure(spec) and all(
            key in self.symbols or value == self.values.branches[key]
            for key, value in values.branches.items()
        )

    def update(self, values: _CircuitValues) -> None:
        if values != self.values:
            with _circuit_errors():
                self._set(values)
                self._solve()

    def _build(self, spec: SystemSpec) -> None:
        scq = _scqubits()
        model, truncation = spec.model, spec.truncation
        lines = ["branches:"]
        for index, branch in enumerate(model.branches):
            entries = []
            for quantity in _BRANCH_QUANTITIES[branch.kind]:
                symbol = self.symbols.get((index, quantity))
                value = f"{self.values.branches[index, quantity]:.17g}"
                entries.append(f"{symbol} = {value}" if symbol else value)
            lines.append(
                f"- [{branch.kind}, {branch.nodes[0]}, {branch.nodes[1]}, {', '.join(entries)}]"
            )
        circuit = scq.Circuit.from_yaml_string(
            "\n".join(lines) + "\n",
            truncated_dim=truncation.retained_levels,
            ext_basis="harmonic",
        )
        count = len(model.nodes) - 1
        if count == 1 and model.transformation is not None:
            raise SpecError("single-coordinate circuit does not need a transformation matrix")
        if count > 1 and model.transformation is None:
            raise SpecError(
                "multi-node circuit requires an explicit transformation matrix; "
                f"scqubits default to adopt: {np.asarray(circuit.transformation_matrix).tolist()}"
            )
        categories = circuit.var_categories
        active = set(categories["periodic"] + categories["extended"])
        periodic_count = len(categories["periodic"])
        if active != set(range(1, count + 1)):
            raise SpecError("circuit has unsupported frozen or free coordinates")
        matrix = np.asarray(
            model.transformation
            if model.transformation is not None
            else circuit.transformation_matrix,
            dtype=float,
        )
        if matrix.shape != (count, count) or not np.all(np.isfinite(matrix)):
            raise SpecError(f"transformation must be a finite {count}x{count} matrix")
        if count == 1 and not np.isclose(abs(matrix[0, 0]), 1, atol=1e-12):
            raise SpecError("single-node transformation must preserve node orientation")
        if count > 1 and np.linalg.matrix_rank(matrix) < count:
            raise SpecError("transformation must be invertible")
        closure_ids = [bias.branch for bias in model.external_fluxes]
        if len(set(closure_ids)) != len(closure_ids):
            raise SpecError("external_fluxes: closure branches must be unique")
        branch_ids = {branch.id: index for index, branch in enumerate(model.branches)}
        if any(branch_id not in branch_ids for branch_id in closure_ids):
            raise SpecError("external_fluxes: unknown closure branch")
        if any(model.branches[branch_ids[branch_id]].kind == "C" for branch_id in closure_ids):
            raise SpecError("external_fluxes: a capacitor cannot close a flux loop")
        closures = [circuit.branches[branch_ids[key]] for key in closure_ids] or None
        if model.transformation is not None or closure_ids:
            circuit.configure(
                transformation_matrix=matrix if model.transformation is not None else None,
                closure_branches=closures,
                ext_basis="harmonic",
            )
        if len(circuit.external_fluxes) != len(closure_ids):
            raise SpecError(
                "external_fluxes: give one closure branch and value per independent loop"
            )
        categories = circuit.var_categories
        # scqubits counts a column outside the periodic subspace as extended, with a warning only.
        if (
            set(categories["periodic"] + categories["extended"]) != active
            or len(categories["periodic"]) != periodic_count
        ):
            raise SpecError("transformation changes the quantized coordinate categories")
        # The periodic columns must be a primitive basis of the periodic identification lattice.
        # They are checked exactly: construction uses these entries, so a tiny fraction counts.
        periodic = matrix[:, [index - 1 for index in categories["periodic"]]]
        if (
            count > 1
            and periodic.size
            and (
                not np.array_equal(periodic, np.rint(periodic))
                or not _primitive(np.rint(periodic).astype(int).tolist())
            )
        ):
            raise SpecError(
                "transformation: periodic columns must be integer and primitive "
                "(integer and unimodular when every coordinate is periodic)"
            )
        if set(truncation.cutoffs) != {f"theta{index}" for index in active}:
            raise SpecError(f"truncation.cutoffs must name {sorted(active)} as thetaK")
        groups, levels = truncation.hierarchy, truncation.hierarchy_levels
        singletons = [[index] for index in sorted(active)]
        if count > 1 and groups is None:
            needs = "need format_version = 2 with" if spec.format_version == 1 else "require"
            raise SpecError(
                f"multi-node circuits {needs} truncation.hierarchy and truncation.hierarchy_levels; "
                f"partition to adopt: hierarchy = {singletons}, with hierarchy_levels giving "
                "the eigenstates each group keeps"
            )
        if count == 1 and groups is not None:
            raise SpecError("a single-coordinate circuit takes no truncation.hierarchy")
        if groups is not None:
            members = sorted(index for group in groups for index in group)
            if len(groups) < 2 or not all(groups) or members != sorted(active):
                raise SpecError(
                    f"truncation.hierarchy must split coordinates {sorted(active)} into at least "
                    f"two nonempty groups, each coordinate in one; to adopt: {singletons}"
                )
            if len(levels) != len(groups) or any(level < 1 for level in levels):
                raise SpecError("truncation.hierarchy_levels needs one positive count per group")
        coordinates = {
            f"theta{index}": "periodic" if index in categories["periodic"] else "extended"
            for index in sorted(active)
        }
        for index in active:
            cutoff = truncation.cutoffs[f"theta{index}"]
            if cutoff < 1 or (index in categories["extended"] and cutoff < 2):
                raise SpecError("truncation cutoffs must be positive (extended: at least 2)")
            if index in categories["periodic"]:
                setattr(circuit, f"cutoff_n_{index}", cutoff)
            else:
                setattr(circuit, f"cutoff_ext_{index}", cutoff)
        # scqubits' truncated harmonic construction adds a spurious state at index N/2; under a
        # hierarchy the groups keep it out instead.
        for index in categories["extended"] if groups is None else ():
            cutoff = truncation.cutoffs[f"theta{index}"]
            if truncation.retained_levels > cutoff // 2:
                raise SpecError(
                    f"truncation: harmonic cutoff theta{index} = {cutoff} gives at most "
                    f"{cutoff // 2} usable levels; set theta{index} to at least "
                    f"{2 * truncation.retained_levels}"
                )
        if groups is not None:
            problem = hierarchy_problem(
                coordinates, truncation.cutoffs, groups, levels, truncation.retained_levels
            )
            if problem:
                raise SpecError(problem)
        else:
            basis_size = math.prod(
                2 * truncation.cutoffs[f"theta{index}"] + 1
                if index in categories["periodic"]
                else truncation.cutoffs[f"theta{index}"]
                for index in sorted(active)
            )
            if truncation.retained_levels > basis_size:
                raise SpecError("truncation: insufficient cutoff for retainable levels")
        # A node reaches a periodic coordinate through a nonzero entry in that coordinate's column.
        required = {
            str(node)
            for node in range(1, count + 1)
            for index in categories["periodic"]
            if matrix[node - 1, index - 1] != 0
        }
        if missing := sorted(required - set(model.offset_charges)):
            raise SpecError(
                "offset_charges requires an explicit value for every node reaching a periodic "
                f"coordinate; missing: {missing}"
            )
        self.circuit = circuit
        self.matrix = matrix
        self.categories = {name: list(categories[name]) for name in ("periodic", "extended")}
        self.coordinates = coordinates
        self.retained_levels = truncation.retained_levels
        self.has_junction = any(branch.kind == "JJ" for branch in model.branches)
        self._set(self.values, initial=True)
        if groups is not None:
            # scqubits sizes each group from the cutoffs set before the hierarchy is configured;
            # fluxes and offsets carry over.
            circuit.configure(
                transformation_matrix=matrix,
                closure_branches=closures,
                system_hierarchy=groups,
                subsystem_trunc_dims=levels,
                ext_basis="harmonic",
            )

    def _set(self, values: _CircuitValues, *, initial=False) -> None:
        """Set the values that differ from the circuit's own, or every one of them initially."""
        for key, symbol in self.symbols.items():
            if values.branches[key] != self.values.branches[key]:
                setattr(self.circuit, symbol, values.branches[key])
        for index, flux in enumerate(values.fluxes, start=1):
            if initial or flux != self.values.fluxes[index - 1]:
                setattr(self.circuit, f"Φ{index}", flux)
        offsets = self.matrix.T @ np.array(values.offsets)
        self.dropped_offsets = {
            f"theta{index}": float(offsets[index - 1])
            for index in self.categories["extended"]
            if offsets[index - 1] != 0
        }
        for index in self.categories["extended"]:
            offsets[index - 1] = 0
        for index in self.categories["periodic"]:
            if initial or offsets[index - 1] != self.offsets[index - 1]:
                setattr(self.circuit, f"ng{index}", -offsets[index - 1])
        self.offsets = offsets
        self.values = values

    def _solve(self) -> None:
        circuit, matrix = self.circuit, self.matrix
        periodic = self.categories["periodic"]
        count = len(matrix)
        eigenvalues, eigenvectors = circuit.eigensys(evals_count=self.retained_levels)
        self.charge_vectors = np.asarray(eigenvectors) if count == 1 and periodic == [1] else None
        self.unavailable = {}
        # Operators are built in the circuit's own basis, then projected on its eigenvectors.
        coordinate_charges = {
            index: _shifted(getattr(circuit, f"n{index}_operator")(), self.offsets[index - 1])
            if index in periodic
            else getattr(circuit, f"Q{index}_operator")()
            for index in range(1, count + 1)
        }
        if count == 1:
            direction = float(matrix[0, 0])
            native = {"charge": coordinate_charges[1] / direction}
            if not periodic:
                native["phase"] = direction * circuit.θ1_operator()
            if periodic or self.has_junction:
                native["cos_phase"] = circuit.cosθ1_operator()
                native["sin_phase"] = direction * circuit.sinθ1_operator()
        else:
            inverse_transpose = np.linalg.inv(matrix.T)
            native = {
                f"node{node}.charge": sum(
                    inverse_transpose[node - 1, index - 1] * coordinate_charges[index]
                    for index in range(1, count + 1)
                )
                for node in range(1, count + 1)
            }
            # φ_K = Σⱼ M_Kj θⱼ is single-valued only when every weighted coordinate is extended.
            for node in range(1, count + 1):
                weights = {
                    index: matrix[node - 1, index - 1]
                    for index in range(1, count + 1)
                    if matrix[node - 1, index - 1] != 0
                }
                blocking = [f"theta{index}" for index in weights if index in periodic]
                if blocking:
                    self.unavailable[f"node{node}.phase"] = (
                        f"node {node}'s phase depends on periodic coordinate {', '.join(blocking)}"
                    )
                else:
                    native[f"node{node}.phase"] = sum(
                        weight * getattr(circuit, f"θ{index}_operator")()
                        for index, weight in weights.items()
                    )
        projection = eigenvectors.conj().T
        self.hamiltonian = np.diag(eigenvalues)
        self.operators = {
            name: np.asarray(projection @ operator @ eigenvectors)
            for name, operator in native.items()
        }
        self.leaf = _Leaf(circuit, eigenvalues, eigenvectors, native)

    def export(self, spec: SystemSpec):
        """The solved circuit as its specification declares it."""
        model, truncation = spec.model, spec.truncation
        names = {
            "EC": "charging_energy_ghz",
            "EJ": "josephson_energy_ghz",
            "EL": "inductive_energy_ghz",
        }
        converted = {
            branch.id: {"supplied": branch.model_dump(exclude_none=True)}
            for branch in model.branches
        }
        for (index, quantity), value in self.values.branches.items():
            converted[model.branches[index].id][names[quantity]] = value
        branches = {branch.id: branch for branch in model.branches}
        provenance = {
            "scqubits_version": _scqubits().__version__,
            "converted_branches": converted,
            "node_offsets": {
                node: self.values.offsets[int(node) - 1] for node in model.offset_charges
            },
            "coordinate_offsets": self.offsets.tolist(),
            "dropped_offsets": dict(self.dropped_offsets),
            "transformation": self.matrix.tolist(),
            "transformation_source": "authored"
            if model.transformation is not None
            else "scqubits default",
            "cutoffs": dict(truncation.cutoffs),
            "coordinates": dict(self.coordinates),
            **(
                {
                    "hierarchy": truncation.hierarchy,
                    "hierarchy_levels": truncation.hierarchy_levels,
                }
                if truncation.hierarchy is not None
                else {}
            ),
            **({"unavailable_operators": dict(self.unavailable)} if self.unavailable else {}),
            "oriented_loops": [
                {
                    "branch": bias.branch,
                    "nodes": list(branches[bias.branch].nodes),
                    "value": flux,
                    "unit": "Phi0",
                    **(
                        {"parameter": bias.value.parameter}
                        if isinstance(bias.value, ParameterRef)
                        else {}
                    ),
                }
                for bias, flux in zip(model.external_fluxes, self.values.fluxes, strict=True)
            ],
        }
        return (
            self.hamiltonian,
            dict(self.operators),
            (truncation.retained_levels,),
            "isolated_eigenstates",
            provenance,
            self.charge_vectors,
            self.leaf,
        )


def _constructor_values(item: SubsystemSpec, parameters: dict[str, Parameter]) -> dict[str, float]:
    """A constructor's numbers, checked without building it."""

    def energy(value):
        return _positive(_resolved(value, parameters, "GHz", item.id), item.id)

    if item.kind == "oscillator":
        return {"E_osc": energy(item.frequency)}
    values = {"EJ": energy(item.josephson_energy), "EC": energy(item.charging_energy)}
    if item.kind == "transmon":
        if item.retained_levels > 2 * item.cutoff + 1:
            raise SpecError(f"{item.id}: retained_levels exceed charge cutoff basis")
        return {**values, "ng": _offset(item.ng, parameters, f"{item.id}: ng")}
    values["EL"] = energy(item.inductive_energy)
    values["flux"] = _resolved(item.flux, parameters, "Phi0", item.id)
    if item.retained_levels > item.cutoff:
        raise SpecError(f"{item.id}: retained_levels exceed harmonic cutoff")
    return values


def _construct_named_subsystem(
    item: SubsystemSpec, values: dict[str, float]
) -> tuple[ConstructedSystem, _Leaf]:
    scq = _scqubits()

    count = item.retained_levels
    try:
        if item.kind == "oscillator":
            source = scq.Oscillator(**values, truncated_dim=count)
            lower = np.asarray(source.annihilation_operator(), dtype=np.complex128)
            native = {
                "annihilation": lower,
                "number": lower.conj().T @ lower,
                "position": lower + lower.conj().T,
            }
        else:
            if item.kind == "transmon":
                source = scq.Transmon(**values, ncut=item.cutoff, truncated_dim=count)
            else:
                source = scq.Fluxonium(**values, cutoff=item.cutoff, truncated_dim=count)
            native = {
                "charge": _shifted(source.n_operator(), values.get("ng", 0)),
                "cos_phase": source.cos_phi_operator(),
                "sin_phase": source.sin_phi_operator(),
            }
            if item.kind == "fluxonium":
                native["phase"] = source.phi_operator()
        energies, eigenvectors = source.eigensys(evals_count=count)
        projection = eigenvectors.conj().T
        operators = {
            name: projection @ operator @ eigenvectors for name, operator in native.items()
        }
    except (ValueError, RuntimeError, AttributeError, np.linalg.LinAlgError) as exc:
        raise SpecError(f"{item.id}: constructor failed: {exc}") from exc
    hamiltonian = np.diag(energies).astype(np.complex128)
    system = ConstructedSystem(
        item.id,
        hamiltonian,
        operators,
        {},
        (count,),
        "isolated_eigenstates",
        {"constructor": item.kind, "scqubits_version": scq.__version__},
        subsystem_ids=(item.id,),
        hamiltonian_terms=(TensorTerm(1, (hamiltonian,)),),
        operator_factors={name: (operator,) for name, operator in operators.items()},
    )
    return system, _Leaf(source, energies, eigenvectors, native)


def unavailable_operators(provenance: dict) -> dict[str, str]:
    """Names a circuit cannot export, with the reason, as a spec would reference them."""
    reasons = dict(provenance.get("unavailable_operators", {}))
    for subsystem, child in provenance.get("subsystems", {}).items():
        for name, reason in child.get("unavailable_operators", {}).items():
            reasons[f"{subsystem}.{name}"] = reason
    return reasons


def _composite_factors(
    names: list[str],
    operators: dict[str, tuple[np.ndarray, ...]],
    dimensions: tuple[int, ...],
    label: str,
    unavailable: dict[str, str],
) -> tuple[np.ndarray, ...]:
    factors = [np.eye(dimension, dtype=np.complex128) for dimension in dimensions]
    for name in names:
        if name in unavailable:
            raise SpecError(f"{label}: operator {name!r} is unavailable: {unavailable[name]}")
        if name not in operators:
            raise SpecError(f"{label}: unknown operator {name!r}; available: {sorted(operators)}")
        for index, factor in enumerate(operators[name]):
            factors[index] = factors[index] @ factor
    return tuple(factors)


def _referenced(file: _SystemFile) -> dict[str, _SystemFile]:
    """A composite's referenced subsystem files, by subsystem ID."""
    spec, source = file.spec, file.source
    if spec.truncation is not None:
        raise SpecError("composite uses subsystem truncations; omit top-level truncation")
    ids = [item.id for item in spec.model.subsystems]
    if len(set(ids)) != len(ids) or any("." in item_id for item_id in ids):
        raise SpecError("subsystem IDs must be unique and contain no dot")
    referenced = {}
    for item in spec.model.subsystems:
        if item.source is None:
            continue
        path = Path(item.source)
        if path.name != item.source or path.suffix != ".toml":
            raise SpecError(f"{item.id}: source must name a TOML file beside the composite")
        if (source.parent / path).resolve().parent != source.parent:
            raise SpecError(f"{item.id}: source resolves outside the composite directory")
        leaf = _read_system(source.parent / path, read=file.read)
        if isinstance(leaf.spec.model, CompositeSpec):
            raise SpecError("referenced subsystem cannot itself be a composite")
        if leaf.spec.drives or leaf.spec.dissipators:
            raise SpecError(f"{item.id}: declare leaf drives and dissipators on the composite")
        referenced[item.id] = leaf
    return referenced


def _construct_composite(file: _SystemFile, loader: SystemLoader):
    spec = file.spec
    model = spec.model
    referenced = _referenced(file)
    ids = [item.id for item in model.subsystems]
    leaves = []
    for item in model.subsystems:
        if item.id not in referenced:
            leaves.append(loader._constructor(item, spec.parameters))
            continue
        leaf, bare = _construct(referenced[item.id], loader, item.id)
        if len(leaf.dimensions) != 1:
            raise SpecError(f"{item.id}: source must be a single subsystem")
        leaves.append((leaf, bare or _declared_leaf(leaf)))
    dimensions = tuple(leaf.dimensions[0] for leaf, _ in leaves)
    identities = tuple(np.eye(dimension, dtype=np.complex128) for dimension in dimensions)
    # The leaves give GHz matrices, so scqubits' unit setting does not apply here.
    from scqubits import HilbertSpace

    space = HilbertSpace([bare.subsystem for _, bare in leaves])
    terms = []
    operators = {}
    operator_factors = {}
    native = {}
    for index, (item, (leaf, bare)) in enumerate(zip(model.subsystems, leaves)):
        local = list(identities)
        local[index] = leaf.hamiltonian_ghz
        terms.append(TensorTerm(1, tuple(local)))
        if bare.local is not None:
            space.add_interaction(g=1, op1=(bare.local, bare.subsystem), check_validity=False)
        for name, operator in leaf.operators.items():
            factors = list(identities)
            factors[index] = operator
            key = f"{item.id}.{name}"
            operator_factors[key] = tuple(factors)
            operators[key] = _tensor(tuple(factors))
            native[key] = (bare.native[name], bare.subsystem)
    provenance = {
        "subsystems": {name: leaf.provenance for name, (leaf, _) in zip(ids, leaves)},
        "subsystem_bases": {name: leaf.basis for name, (leaf, _) in zip(ids, leaves)},
    }
    unavailable = unavailable_operators(provenance)
    for index, interaction in enumerate(model.interactions):
        label = f"model.interactions.{index}"
        coefficient = _resolved(interaction.coefficient, spec.parameters, "GHz", label)
        factors = _composite_factors(
            interaction.factors, operator_factors, dimensions, label, unavailable
        )
        terms.append(TensorTerm(coefficient, factors))
        if interaction.add_hermitian_conjugate:
            terms.append(TensorTerm(coefficient, tuple(factor.conj().T for factor in factors)))
        space.add_interaction(
            g=coefficient,
            **{f"op{place}": native[name] for place, name in enumerate(interaction.factors, 1)},
            add_hc=interaction.add_hermitian_conjugate,
            check_validity=False,
        )
    # scqubits projects each native operator on the eigenvectors the export was projected on.
    bare_esys = {index: (bare.energies, bare.vectors) for index, (_, bare) in enumerate(leaves)}
    hamiltonian = space.hamiltonian(bare_esys=bare_esys).full()
    return (
        hamiltonian,
        operators,
        dimensions,
        "product",
        provenance,
        tuple(terms),
        operator_factors,
        tuple(ids),
        space,
        ProductBasis(
            "subsystem product",
            tuple(ids),
            tuple(np.asarray(bare.energies) for _, bare in leaves),
        ),
    )


@dataclass(frozen=True)
class _SystemFile:
    """A system file's bytes and validated specification, before anything is built."""

    source: Path
    content: bytes
    spec: SystemSpec
    # The bytes of a file named beside it, as a parameter override leaves them.
    read: Callable[[str], bytes]


def _reader(directory: Path, files: dict[str, bytes]) -> Callable[[str], bytes]:
    """Read files beside a system, each once, keeping their bytes in ``files``."""

    def read(name):
        if name not in files:
            files[name] = (directory / name).read_bytes()
        return files[name]

    return read


def _read_system(
    source: Path,
    content: bytes | None = None,
    parameters: dict[str, float] | None = None,
    read: Callable[[str], bytes] | None = None,
) -> _SystemFile:
    read = read or _reader(source.parent, {})
    changed = {}
    try:
        content = read(source.name) if content is None else content
        if parameters:
            # Imported here because the protocols package imports this module.
            from entanglix.protocols import override_parameters

            content, changed = override_parameters(content, parameters, read)
        spec = SystemSpec.model_validate(tomllib.loads(content.decode("utf-8")))
    except OSError as exc:
        raise SpecError(f"cannot read system file {source}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise SpecError(f"invalid TOML: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SpecError(f"system file must be UTF-8: {exc}") from exc
    except ValidationError as exc:
        issues = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()
        )
        raise SpecError(issues) from exc
    return _SystemFile(
        source, content, spec, lambda name: changed[name] if name in changed else read(name)
    )


def _rate(dissipator: Dissipator, parameters: dict[str, Parameter]) -> float:
    rate = _resolved(dissipator.rate, parameters, "1/ns", dissipator.id)
    if rate < 0:
        raise SpecError(f"dissipators.{dissipator.id}: rate must be nonnegative")
    return rate


def _check_values(file: _SystemFile) -> dict[str, float]:
    spec = file.spec
    if isinstance(spec.model, CompositeSpec):
        referenced = _referenced(file)
        for item in spec.model.subsystems:
            if item.id in referenced:
                _check_values(referenced[item.id])
            else:
                _constructor_values(item, spec.parameters)
        for index, interaction in enumerate(spec.model.interactions):
            _resolved(
                interaction.coefficient, spec.parameters, "GHz", f"model.interactions.{index}"
            )
    elif isinstance(spec.model, CircuitSpec):
        _circuit_values(spec)
    return {item.id: _rate(item, spec.parameters) for item in spec.dissipators}


def check_values(path: str | Path) -> dict[str, float]:
    """Refuse a system file's invalid declarations or values without building it.

    Returns each dissipator's rate.
    """
    return _check_values(_read_system(Path(path).resolve()))


def _construct(
    file: _SystemFile, loader: SystemLoader, key: str = ""
) -> tuple[ConstructedSystem, _Leaf | None]:
    """Build the CPU model, with a circuit's leaf for composites."""
    spec = file.spec
    charge_vectors = None
    leaf = None
    space = None
    product = None
    if isinstance(spec.model, CompositeSpec):
        (
            hamiltonian,
            operators,
            dimensions,
            basis,
            provenance,
            terms,
            operator_factors,
            subsystem_ids,
            space,
            product,
        ) = _construct_composite(file, loader)
    elif isinstance(spec.model, OperatorsSpec):
        hamiltonian, operators, dimensions, basis, provenance = _construct_operators(file)
        terms = (TensorTerm(1, (hamiltonian,)),)
        operator_factors = {name: (operator,) for name, operator in operators.items()}
        subsystem_ids = (spec.id,)
    else:
        hamiltonian, operators, dimensions, basis, provenance, charge_vectors, leaf = (
            loader._circuit(spec, key)
        )
        if spec.truncation.hierarchy is not None:
            space = leaf.subsystem.hilbert_space
            groups = range(len(spec.truncation.hierarchy))
            product = ProductBasis(
                "group product",
                tuple(f"group{index}" for index in groups),
                tuple(np.array(space["bare_evals"][index][0]) for index in groups),
                np.asarray(leaf.vectors),
            )
        terms = (TensorTerm(1, (hamiltonian,)),)
        operator_factors = {name: (operator,) for name, operator in operators.items()}
        subsystem_ids = (spec.id,)
    if not np.allclose(hamiltonian, hamiltonian.conj().T, rtol=0, atol=1e-10):
        raise SpecError("model.hamiltonian: matrix must be Hermitian")
    unavailable = unavailable_operators(provenance)
    drives = {}
    dissipators = {}
    drive_factors = {}
    dissipator_factors = {}
    for drive in spec.drives:
        if drive.id in drives or drive.id in dissipators:
            raise SpecError(f"duplicate drive or dissipator ID {drive.id!r}")
        factors = _composite_factors(
            drive.factors, operator_factors, dimensions, f"drives.{drive.id}", unavailable
        )
        operator = _tensor(factors)
        if not np.allclose(operator, operator.conj().T, rtol=0, atol=1e-10):
            raise SpecError(f"drives.{drive.id}: operator must be Hermitian")
        drives[drive.id] = operator
        drive_factors[drive.id] = factors
    for dissipator in spec.dissipators:
        if dissipator.id in dissipators or dissipator.id in drives:
            raise SpecError(f"duplicate drive or dissipator ID {dissipator.id!r}")
        factors = _composite_factors(
            dissipator.factors,
            operator_factors,
            dimensions,
            f"dissipators.{dissipator.id}",
            unavailable,
        )
        dissipators[dissipator.id] = (_tensor(factors), _rate(dissipator, spec.parameters))
        dissipator_factors[dissipator.id] = factors
    provenance["parameters"] = {
        name: parameter.model_dump(exclude_none=True) for name, parameter in spec.parameters.items()
    }
    provenance["system_sha256"] = hashlib.sha256(file.content).hexdigest()
    system = ConstructedSystem(
        spec.id,
        np.asarray(hamiltonian, dtype=np.complex128),
        operators,
        dissipators,
        dimensions,
        basis,
        provenance,
        drives,
        subsystem_ids,
        terms,
        operator_factors,
        drive_factors,
        dissipator_factors,
        charge_vectors,
        space,
        product,
    )
    return system, leaf


class SystemLoader:
    """Load system files that differ only in values, building each circuit once.

    ``varied`` names the parameters that change between files, ``subsystem.name`` for one in a
    referenced file. Every file gives the model `load_system` gives: a subsystem with unchanged
    values is reused, a circuit's varied values are set in place, and anything else is built
    again. A model's `hilbert_space()` holds until the next load.
    """

    def __init__(self, varied=()):
        self._varied = frozenset(varied)
        self._held = {}

    def load(
        self,
        path: str | Path,
        *,
        content: bytes | None = None,
        parameters: dict[str, float] | None = None,
        files: dict[str, bytes] | None = None,
    ) -> ConstructedSystem:
        """Load as `load_system` does; ``files`` collects the bytes read, by name, for freezing."""
        source = Path(path).resolve()
        read = _reader(source.parent, {} if files is None else files)
        return _construct(_read_system(source, content, parameters, read), self)[0]

    # A held subsystem is put back only once it is solved, so a failed update builds it again.

    def _circuit(self, spec: SystemSpec, key: str):
        values = _circuit_values(spec)
        held = self._held.pop(key, None)
        if isinstance(held, _Circuit) and held.accepts(spec, values):
            held.update(values)
        else:
            prefix = f"{key}." if key else ""
            names = {name.removeprefix(prefix) for name in self._varied if name.startswith(prefix)}
            held = _Circuit(spec, values, names)
        self._held[key] = held
        return held.export(spec)

    def _constructor(self, item: SubsystemSpec, parameters: dict[str, Parameter]):
        values = _constructor_values(item, parameters)
        identity = (item.kind, item.cutoff, item.retained_levels, values)
        held = self._held.pop(item.id, None)
        if not isinstance(held, tuple) or held[0] != identity:
            held = (identity, _construct_named_subsystem(item, values))
        self._held[item.id] = held
        return held[1]


def load_system(
    path: str | Path,
    *,
    content: bytes | None = None,
    parameters: dict[str, float] | None = None,
) -> ConstructedSystem:
    """Load a system file; ``content`` replaces its bytes, resolving references beside it.

    ``parameters`` sets declared parameter values as a job's ``[parameters]`` does.
    """
    return SystemLoader().load(path, content=content, parameters=parameters)
