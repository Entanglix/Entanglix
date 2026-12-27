"""Authored system specifications and the first CPU model construction path."""

from __future__ import annotations

import functools
import hashlib
import io
import itertools
import math
import tomllib
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from scipy.constants import e, h
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, expm_multiply

# Every input file carries this code: the release that last changed an input format.
FORMAT_VERSION = "0.2.0"
FormatVersion = Literal[FORMAT_VERSION]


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
    # A single-node circuit's eigenstates; a hierarchy keeps `hierarchy_levels` of each group.
    retained_levels: int | None = Field(default=None, gt=0)
    hierarchy: list[list[int]] | None = None
    hierarchy_levels: list[int] | None = None

    @model_validator(mode="after")
    def check_hierarchy(self) -> Truncation:
        if (self.hierarchy is None) != (self.hierarchy_levels is None):
            raise ValueError("hierarchy and hierarchy_levels are declared together")
        if self.hierarchy is not None and self.retained_levels is not None:
            raise ValueError(
                "a hierarchical circuit keeps hierarchy_levels of each group; omit retained_levels"
            )
        return self


class Dissipator(StrictModel):
    id: str
    factors: list[str]
    rate: Value


class Drive(StrictModel):
    id: str = Field(min_length=1)
    factors: list[str] = Field(min_length=1)


class SystemSpec(StrictModel):
    format_version: FormatVersion
    id: str = Field(min_length=1)
    units: Units
    parameters: dict[str, Parameter] = Field(default_factory=dict)
    model: ModelSpec
    truncation: Truncation | None = None
    drives: list[Drive] = Field(default_factory=list)
    dissipators: list[Dissipator] = Field(default_factory=list)


@dataclass(frozen=True)
class TensorTerm:
    coefficient_ghz: complex
    # One matrix per subsystem, or None where the term leaves the subsystem alone.
    factors: tuple[np.ndarray | None, ...]


def full_matrix(terms, dimensions: tuple[int, ...]):
    """The QuTiP operator that terms sum to, in the format QuTiP picks for its factors."""
    import qutip as qt

    def stored(factor, dimension):
        if factor is None:
            return qt.qeye(dimension)
        rows, columns = np.nonzero(factor)
        # By diagonals where they hold fewer numbers than the whole matrix.
        banded = len(np.unique(columns - rows)) < dimension
        return qt.Qobj(factor, dtype="Dia" if banded else "Dense")

    products = (
        term.coefficient_ghz * qt.tensor(*map(stored, term.factors, dimensions)) for term in terms
    )
    return functools.reduce(lambda total, product: total + product, products)


class Formed(Mapping):
    """Values by name, each formed from its source when first read."""

    def __init__(self, form: Callable, sources: Mapping):
        self._form, self._sources, self._formed = form, sources, {}

    def __getitem__(self, name):
        if name not in self._formed:
            self._formed[name] = self._form(self._sources[name])
        return self._formed[name]

    def __contains__(self, name):
        return name in self._sources

    def __iter__(self):
        return iter(self._sources)

    def __len__(self):
        return len(self._sources)


@dataclass(frozen=True)
class ConstructedSystem:
    """A model as sums of tensor terms, whose full matrices are formed when first read."""

    id: str
    dimensions: tuple[int, ...]
    basis: str
    provenance: dict[str, object]
    # In a loaded model, each subsystem's own Hamiltonian comes first, in tensor order.
    hamiltonian_terms: tuple[TensorTerm, ...]
    operator_terms: dict[str, tuple[TensorTerm, ...]] = field(default_factory=dict)
    drive_terms: dict[str, tuple[TensorTerm, ...]] = field(default_factory=dict)
    # Each with its rate in 1/ns.
    dissipator_terms: dict[str, tuple[tuple[TensorTerm, ...], float]] = field(default_factory=dict)
    subsystem_ids: tuple[str, ...] = ()
    # Retained eigenstates in the charge basis of a single periodic circuit coordinate.
    charge_basis_vectors: np.ndarray | None = None
    # Each subsystem's own energies in its state order, empty once the Hamiltonian is replaced.
    bare_energies_ghz: tuple[np.ndarray, ...] = field(default=(), repr=False, compare=False)

    @property
    def solved(self) -> bool:
        """Whether construction solved this circuit, whose model is then in its own eigenstates."""
        return "scqubits_version" in self.provenance and len(self.bare_energies_ghz) == 1

    def _full(self, terms):
        return full_matrix(terms, self.dimensions)

    @functools.cached_property
    def hamiltonian_ghz(self):
        return self._full(self.hamiltonian_terms)

    @functools.cached_property
    def operators(self) -> Mapping:
        return Formed(self._full, self.operator_terms)

    @functools.cached_property
    def drives(self) -> Mapping:
        return Formed(self._full, self.drive_terms)

    @functools.cached_property
    def dissipators(self) -> Mapping:
        """Each operator with its rate."""
        return Formed(lambda item: (self._full(item[0]), item[1]), self.dissipator_terms)


def choose_solver(system: ConstructedSystem, levels: int, engine: str = "scipy") -> str:
    """The solver of an engine for the lowest ``levels``, which the result records as its method.

    SciPy's is the sparse one for few levels of a large sparse model. A JAX engine is its own for
    few levels of a model that is not small. A circuit that construction solved needs none.
    """
    from qutip.core.data import Dense

    if system.solved:
        return "scqubits-circuit"
    dimension = math.prod(system.dimensions)
    if engine.startswith("jax-"):
        # Where a full diagonalization takes about as long on a GPU.
        few = dimension > 128 and levels < 0.05 * dimension
        return engine if few else "jax-eigh"
    if engine == "cudensitymat":
        return "cudensitymat-krylov"
    few = dimension >= 1000 and levels < 0.05 * dimension
    if few and not isinstance(system.hamiltonian_ghz.data, Dense):
        return "scipy-eigsh"
    return "scipy-eigh"


def eigensystem(
    system: ConstructedSystem,
    levels: int | None = None,
    states: bool = True,
    solver: str | None = None,
):
    """A model's lowest ``levels`` energies, or all; their states in columns; and the method.

    Without ``states``, None stands in their place. ``solver`` is `choose_solver`'s for another
    point of the same sweep; omitted, it is chosen for this model.
    """
    dimension = math.prod(system.dimensions)
    count = levels or dimension
    solver = solver or choose_solver(system, count)
    if solver == "scqubits-circuit":
        vectors = np.eye(dimension, count, dtype=complex) if states else None
        return system.bare_energies_ghz[0][:count], vectors, solver
    if solver == "cudensitymat-krylov":
        from entanglix.engines.cudensitymat import lowest_states

        return *lowest_states(system, count, states), solver
    if solver not in ("scipy-eigh", "scipy-eigsh"):
        raise ValueError(f"eigensystem has no solver {solver}")
    matrix = system.hamiltonian_ghz
    if solver == "scipy-eigh":
        full, lowest = matrix.full(), [0, count - 1]
        if is_real(full):
            full = full.real
        if states:
            energies, vectors = eigh(full, subset_by_index=lowest)
            return energies, vectors.astype(complex, copy=False), "scipy-eigh"
        return eigh(full, subset_by_index=lowest, eigvals_only=True), None, "scipy-eigh"
    matrix = matrix.to("CSR").data.as_scipy()
    if is_real(matrix.data):
        matrix = matrix.real
    energies, vectors = eigsh(matrix, k=count, which="SA")
    order = np.argsort(energies)
    # The states it finds of a degenerate level need not be orthogonal.
    vectors = np.linalg.qr(vectors[:, order])[0].astype(complex, copy=False) if states else None
    return energies[order], vectors, "scipy-eigsh"


def is_real(entries: np.ndarray) -> bool:
    """Whether a Hamiltonian's imaginary part is only rounding.

    SciPy chooses its algorithm by type, and the real ones are faster. Dropping a part this
    small changes the energies by no more than the solver's own rounding.
    """
    return abs(entries.imag).max() <= np.finfo(float).eps * abs(entries).max()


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


def cutoff_problem(coordinates: dict[str, str], cutoffs: dict[str, int], levels: int) -> str:
    """Why these coordinates' harmonic cutoffs cannot give so many levels, or an empty string."""
    # scqubits' truncated harmonic construction of N states adds a spurious one. In a bare
    # oscillator it lies halfway up, on level N/2 - 1 for an even N and above that for an odd one.
    for name, kind in coordinates.items():
        usable = (cutoffs[name] - 1) // 2
        if kind == "extended" and levels > usable:
            return (
                f"truncation: harmonic cutoff {name} = {cutoffs[name]} gives at most {usable} "
                f"usable levels; set {name} to at least {2 * levels + 1}"
            )
    return ""


def hierarchy_problem(
    coordinates: dict[str, str],
    cutoffs: dict[str, int],
    groups: list[list[int]],
    levels: list[int],
) -> str:
    """Why these hierarchy levels cannot be kept, or an empty string."""
    for group, count in zip(groups, levels, strict=True):
        held = {name: coordinates[name] for name in map("theta{}".format, group)}
        if problem := cutoff_problem(held, cutoffs, count):
            return problem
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
    return ""


def group_name(group: list[int]) -> str:
    """The subsystem ID of a hierarchical circuit's group, after its coordinates."""
    return "_".join(f"theta{index}" for index in group)


def _scqubits():
    import scqubits as scq

    if scq.get_units() != "GHz":
        raise SpecError(f"scqubits units must be GHz, currently {scq.get_units()}")
    return scq


NOT_HERMITIAN = "model.hamiltonian: matrix must be Hermitian"


def _array(value: np.ndarray, dimension: int, label: str) -> np.ndarray:
    if value.shape != (dimension, dimension):
        raise SpecError(f"{label}: expected matrix shape ({dimension}, {dimension})")
    if value.dtype.kind not in "iufc" or not np.all(np.isfinite(value)):
        raise SpecError(f"{label}: expected a finite numeric matrix")
    return np.asarray(value, dtype=np.complex128)


def _elements(vectors: np.ndarray, acted: np.ndarray) -> np.ndarray:
    """An operator between retained states, given what it makes of them.

    Rounding leaves entries where symmetry has none, which would couple distant levels.
    """
    matrix = vectors.conj().T @ acted
    matrix[abs(matrix) <= 1e-12 * abs(matrix).max()] = 0
    return matrix


def _single(name, hamiltonian, operators, basis, provenance, **fields) -> ConstructedSystem:
    """A model of one subsystem, from its matrices."""
    return ConstructedSystem(
        name,
        (len(hamiltonian),),
        basis,
        provenance,
        (TensorTerm(1, (hamiltonian,)),),
        {key: (TensorTerm(1, (matrix,)),) for key, matrix in operators.items()},
        subsystem_ids=(name,),
        bare_energies_ghz=(np.diag(hamiltonian).real,),
        **fields,
    )


def _construct_operators(file: _SystemFile) -> ConstructedSystem:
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
    if not np.allclose(hamiltonian, hamiltonian.conj().T, rtol=0, atol=1e-10):
        raise SpecError(NOT_HERMITIAN)
    if model.basis == "isolated_eigenstates" and not np.allclose(
        hamiltonian, np.diag(np.diag(hamiltonian)), rtol=0, atol=1e-10
    ):
        # Rotating frames and named transitions read this name as solved levels.
        raise SpecError(
            'model.basis: "isolated_eigenstates" is the basis of the Hamiltonian\'s own states, '
            "but the Hamiltonian is not diagonal; name the basis differently"
        )
    return _single(
        spec.id,
        hamiltonian,
        operators,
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
        raise SpecError("circuit requires truncation")
    if len(model.nodes) == 2 and spec.truncation.hierarchy is not None:
        raise SpecError("a single-coordinate circuit takes no truncation.hierarchy")
    if len(model.nodes) == 2 and spec.truncation.retained_levels is None:
        raise SpecError("a single-coordinate circuit requires truncation.retained_levels")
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
    """A scqubits circuit built once for its structure; `update` solves its current values."""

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
        self.energies = None
        with _circuit_errors():
            self._build(spec)

    def accepts(self, spec: SystemSpec, values: _CircuitValues) -> bool:
        """Whether the specification differs only in values this circuit can set in place."""
        return self.structure == _circuit_structure(spec) and (
            values == self.values
            or self.circuit is not None
            and all(
                key in self.symbols or value == self.values.branches[key]
                for key, value in values.branches.items()
            )
        )

    def __getstate__(self) -> dict:
        # scqubits circuits cannot be pickled: a copy serves its solved values only.
        return {**self.__dict__, "circuit": None, "parts": None}

    def update(self, values: _CircuitValues) -> None:
        if self.energies is None or values != self.values:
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
        circuit = scq.Circuit.from_yaml_string("\n".join(lines) + "\n", ext_basis="harmonic")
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
            raise SpecError(
                "multi-node circuits require truncation.hierarchy and truncation.hierarchy_levels; "
                f"partition to adopt: hierarchy = {singletons}, with hierarchy_levels giving "
                "the eigenstates each group keeps"
            )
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
        if groups is not None:
            if problem := hierarchy_problem(coordinates, truncation.cutoffs, groups, levels):
                raise SpecError(problem)
        else:
            if problem := cutoff_problem(
                coordinates, truncation.cutoffs, truncation.retained_levels
            ):
                raise SpecError(problem)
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
        self.groups = groups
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
        """Solve the circuit, or each of its groups, and express its operators in the kept states."""
        circuit = self.circuit
        if self.groups is None:
            solved = [circuit.eigensys(evals_count=self.retained_levels)]
            self.parts = [circuit]
        else:
            circuit.update()
            bare = circuit.hilbert_space
            self.parts = circuit.subsystems
            solved = [
                (np.array(bare["bare_evals"][part][0]), np.array(bare["bare_evecs"][part][0]))
                for part in range(len(self.parts))
            ]
        self.energies, self.vectors = zip(*solved)
        self.hamiltonian = tuple(
            self._term({part: np.diag(energies).astype(np.complex128)})
            for part, energies in enumerate(self.energies)
        )
        periodic = self.categories["periodic"]
        coordinates = range(1, len(self.matrix) + 1)
        extended = self.categories["extended"]
        projected = {f"n{index}": self._projected("n", index) for index in periodic}
        for index in extended:
            projected |= {f"{name}{index}": self._projected(name, index) for name in "Qθ"}
        charges = {
            index: projected[f"n{index}"]
            - self.offsets[index - 1] * np.eye(len(self.energies[self._part(index)]))
            if index in periodic
            else projected[f"Q{index}"]
            for index in coordinates
        }
        phases = {index: projected[f"θ{index}"] for index in extended}
        self.unavailable = {}
        if self.groups is None:
            direction = float(self.matrix[0, 0])
            operators = {"charge": charges[1] / direction}
            if not periodic:
                operators["phase"] = direction * phases[1]
            if periodic or self.has_junction:
                operators["cos_phase"] = self._projected("cosθ", 1)
                operators["sin_phase"] = direction * self._projected("sinθ", 1)
            self.operators = {
                name: (self._term({0: matrix}),) for name, matrix in operators.items()
            }
            return
        self.hamiltonian += tuple(self._couplings(projected))
        inverse = np.linalg.inv(self.matrix.T)
        # The inversion can leave a rounding error where the entry is zero.
        inverse[abs(inverse) <= 1e-12 * abs(inverse).max(axis=1, keepdims=True)] = 0
        self.operators = {
            f"node{node}.charge": self._summed(inverse[node - 1], charges) for node in coordinates
        }
        # φ_K = Σⱼ M_Kj θⱼ is single-valued only when every weighted coordinate is extended.
        for node in coordinates:
            weights = self.matrix[node - 1]
            blocking = [f"theta{index}" for index in periodic if weights[index - 1] != 0]
            if blocking:
                self.unavailable[f"node{node}.phase"] = (
                    f"node {node}'s phase depends on periodic coordinate {', '.join(blocking)}"
                )
            else:
                self.operators[f"node{node}.phase"] = self._summed(weights, phases)

    def _part(self, index: int) -> int:
        """Which group holds a coordinate."""
        groups = self.groups or [[1]]
        return next(part for part, group in enumerate(groups) if index in group)

    def _native(self, name: str, index: int):
        """A coordinate's operator in the basis its group is solved in."""
        return getattr(self.parts[self._part(index)], f"{name}{index}_operator")()

    def _projected(self, name: str, index: int) -> np.ndarray:
        vectors = self.vectors[self._part(index)]
        return _elements(vectors, self._native(name, index) @ vectors)

    def _term(self, factors: dict[int, np.ndarray], coefficient: complex = 1) -> TensorTerm:
        return TensorTerm(coefficient, tuple(factors.get(part) for part in range(len(self.parts))))

    def _summed(self, weights, matrices: dict[int, np.ndarray]) -> tuple[TensorTerm, ...]:
        """A weighted sum over coordinates, as one term per group."""
        sums = {}
        for index, weight in enumerate(weights, start=1):
            if weight != 0:
                part = self._part(index)
                sums[part] = sums.get(part, 0) + weight * matrices[index]
        return tuple(self._term({part: sums[part]}) for part in sorted(sums))

    def _displaced(self, index: int, weight: float, states: np.ndarray) -> np.ndarray:
        """exp(i weight θ) of one coordinate acting on its group's states."""
        if index not in self.categories["periodic"]:
            return expm_multiply(1j * weight * self._native("θ", index), states)
        # A periodic coordinate's weight is a whole number of charge steps.
        step = self._native("cosθ", index) + 1j * np.sign(weight) * self._native("sinθ", index)
        for _ in range(abs(round(weight))):
            states = step @ states
        return states

    def _couplings(self, projected: dict[str, np.ndarray]) -> list[TensorTerm]:
        """scqubits' couplings between the groups, as terms with one factor per group.

        A junction's cosine is half its exponential plus the conjugate, and the exponential of a
        sum of coordinates is a product over the groups. Any other coupling is a product of
        charges or phases of different groups, whose projections are given by name.
        """
        import sympy

        circuit = self.circuit
        values = {flux: 2 * np.pi * getattr(circuit, flux.name) for flux in circuit.external_fluxes}
        for symbol in (*circuit.offset_charges, *circuit.symbolic_params):
            values[symbol] = getattr(circuit, symbol.name)
        values[sympy.Symbol("I")] = 1
        couplings = []
        for expression in circuit.subsystem_interactions.values():
            expanded = sympy.expand(expression.subs(values))
            for product, coefficient in expanded.as_coefficients_dict().items():
                coefficient = float(coefficient)
                if coefficient == 0:
                    continue
                # Named by kind and coordinate: n1, Q1 or θ1. SymPy's own order changes between
                # processes, and with it the rounding.
                symbols = sorted(product.free_symbols, key=str)
                if not isinstance(product, sympy.cos):
                    factors = {self._part(int(s.name[1:])): projected[s.name] for s in symbols}
                    couplings.append(self._term(factors, coefficient))
                    continue
                [phase], states = product.args, {}
                for symbol in symbols:
                    index = int(symbol.name[1:])
                    part = self._part(index)
                    states[part] = self._displaced(
                        index, float(phase.coeff(symbol)), states.get(part, self.vectors[part])
                    )
                factors = {
                    part: _elements(self.vectors[part], state) for part, state in states.items()
                }
                constant = float(phase.subs(dict.fromkeys(phase.free_symbols, 0)))
                term = self._term(factors, coefficient * np.exp(1j * constant) / 2)
                couplings += [term, _conjugate(term)]
        return couplings

    def export(self, spec: SystemSpec) -> ConstructedSystem:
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
        if self.groups is None:
            basis, names = "isolated_eigenstates", (spec.id,)
        else:
            basis, names = "product", tuple(map(group_name, self.groups))
            provenance["subsystem_bases"] = dict.fromkeys(names, "isolated_eigenstates")
        return ConstructedSystem(
            spec.id,
            tuple(map(len, self.energies)),
            basis,
            provenance,
            self.hamiltonian,
            self.operators,
            subsystem_ids=names,
            charge_basis_vectors=self.vectors[0]
            if list(self.coordinates.values()) == ["periodic"]
            else None,
            bare_energies_ghz=self.energies,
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


def _construct_named_subsystem(item: SubsystemSpec, values: dict[str, float]) -> ConstructedSystem:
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
                "charge": source.n_operator(),
                "cos_phase": source.cos_phi_operator(),
                "sin_phase": source.sin_phi_operator(),
            }
            if item.kind == "fluxonium":
                native["phase"] = source.phi_operator()
        energies, eigenvectors = source.eigensys(evals_count=count)
        operators = {
            name: _elements(eigenvectors, operator @ eigenvectors)
            for name, operator in native.items()
        }
        if item.kind == "transmon":
            operators["charge"] = operators["charge"] - values["ng"] * np.eye(count)
    except (ValueError, RuntimeError, AttributeError, np.linalg.LinAlgError) as exc:
        raise SpecError(f"{item.id}: constructor failed: {exc}") from exc
    return _single(
        item.id,
        np.diag(energies).astype(np.complex128),
        operators,
        "isolated_eigenstates",
        {"constructor": item.kind, "scqubits_version": scq.__version__},
    )


def unavailable_operators(provenance: dict) -> dict[str, str]:
    """Names a circuit cannot export, with the reason, as a spec would reference them."""
    reasons = dict(provenance.get("unavailable_operators", {}))
    for subsystem, child in provenance.get("subsystems", {}).items():
        for name, reason in child.get("unavailable_operators", {}).items():
            reasons[f"{subsystem}.{name}"] = reason
    return reasons


def _product(
    names: list[str],
    operators: dict[str, tuple[TensorTerm, ...]],
    dimensions: tuple[int, ...],
    label: str,
    unavailable: dict[str, str],
) -> tuple[TensorTerm, ...]:
    """The named operators multiplied in listed order, as a sum of terms."""

    def multiplied(first, second):
        if first is None or second is None:
            return second if first is None else first
        return first @ second

    product = (TensorTerm(1, (None,) * len(dimensions)),)
    for name in names:
        if name in unavailable:
            raise SpecError(f"{label}: operator {name!r} is unavailable: {unavailable[name]}")
        if name not in operators:
            raise SpecError(f"{label}: unknown operator {name!r}; available: {sorted(operators)}")
        product = tuple(
            TensorTerm(
                left.coefficient_ghz * right.coefficient_ghz,
                tuple(map(multiplied, left.factors, right.factors)),
            )
            for left in product
            for right in operators[name]
        )
    return product


def _conjugate(term: TensorTerm) -> TensorTerm:
    return TensorTerm(
        term.coefficient_ghz.conjugate(),
        tuple(None if factor is None else factor.conj().T for factor in term.factors),
    )


def is_hermitian(terms) -> bool:
    """Whether terms sum to a Hermitian operator.

    Only those not Hermitian alone are formed, on the subsystems they act on.
    """

    def alone(term):
        return not np.imag(term.coefficient_ghz) and all(
            factor is None or np.allclose(factor, factor.conj().T, rtol=0, atol=1e-10)
            for factor in term.factors
        )

    rest = [term for term in terms if not alone(term)]
    if not rest:
        return True
    # Of the subsystems that none of them acts on, only the first is kept, with one level.
    touched = [
        factors
        for axis, factors in enumerate(zip(*(term.factors for term in rest)))
        if axis == 0 or any(factor is not None for factor in factors)
    ]
    formed = full_matrix(
        [replace(term, factors=factors) for term, factors in zip(rest, zip(*touched))],
        [next((len(f) for f in factors if f is not None), 1) for factors in touched],
    )
    return (formed - formed.dag()).norm("max") <= 1e-10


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


def _construct_composite(file: _SystemFile, loader: SystemLoader) -> ConstructedSystem:
    spec = file.spec
    model = spec.model
    referenced = _referenced(file)
    leaves = {
        item.id: _construct(referenced[item.id], loader, item.id)
        if item.id in referenced
        else loader._constructor(item, spec.parameters)
        for item in model.subsystems
    }
    dimensions = tuple(size for leaf in leaves.values() for size in leaf.dimensions)

    def placed(start, terms):
        return tuple(
            replace(
                term,
                factors=(None,) * start
                + term.factors
                + (None,) * (len(dimensions) - start - len(term.factors)),
            )
            for term in terms
        )

    terms, couplings, operators, bases = [], [], {}, {}
    for name, leaf in leaves.items():
        start, count = len(bases), len(leaf.dimensions)
        own = placed(start, leaf.hamiltonian_terms)
        terms += own[:count]
        couplings += own[count:]
        operators |= {
            f"{name}.{key}": placed(start, value) for key, value in leaf.operator_terms.items()
        }
        # A hierarchical circuit joins as its groups.
        if count == 1:
            bases[name] = leaf.basis
        else:
            bases |= {
                f"{name}.{group}": basis
                for group, basis in leaf.provenance["subsystem_bases"].items()
            }
    terms += couplings
    provenance = {
        "subsystems": {name: leaf.provenance for name, leaf in leaves.items()},
        "subsystem_bases": bases,
    }
    unavailable = unavailable_operators(provenance)
    # Interactions declared without their conjugates, which must be Hermitian together.
    unpaired = []
    for index, interaction in enumerate(model.interactions):
        label = f"model.interactions.{index}"
        coefficient = _resolved(interaction.coefficient, spec.parameters, "GHz", label)
        added = [
            replace(term, coefficient_ghz=coefficient * term.coefficient_ghz)
            for term in _product(interaction.factors, operators, dimensions, label, unavailable)
        ]
        terms += added
        if interaction.add_hermitian_conjugate:
            terms += [_conjugate(term) for term in added]
        else:
            unpaired += added
    if not is_hermitian(unpaired):
        raise SpecError(NOT_HERMITIAN)
    return ConstructedSystem(
        spec.id,
        dimensions,
        "product",
        provenance,
        tuple(terms),
        operators,
        subsystem_ids=tuple(bases),
        bare_energies_ghz=tuple(
            energies for leaf in leaves.values() for energies in leaf.bare_energies_ghz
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
    changed: dict[str, bytes] | None = None,
) -> _SystemFile:
    read = read or _reader(source.parent, {})
    overridden = {}
    try:
        content = read(source.name) if content is None else content
        if parameters:
            # Imported here because the protocols package imports this module.
            from entanglix.protocols import override_parameters

            content, overridden = override_parameters(content, parameters, read)
            if changed is not None:
                changed.update(overridden, **{"system.toml": content})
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
    return _SystemFile(source, content, spec, lambda name: overridden.get(name) or read(name))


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


def _construct(file: _SystemFile, loader: SystemLoader, key: str = "") -> ConstructedSystem:
    """Build the CPU model."""
    spec = file.spec
    if isinstance(spec.model, CompositeSpec):
        system = _construct_composite(file, loader)
    elif isinstance(spec.model, OperatorsSpec):
        system = _construct_operators(file)
    else:
        system = loader._circuit(spec, key)
    unavailable = unavailable_operators(system.provenance)
    drives, dissipators = {}, {}

    def terms_of(item, group):
        if item.id in drives or item.id in dissipators:
            raise SpecError(f"duplicate drive or dissipator ID {item.id!r}")
        return _product(
            item.factors,
            system.operator_terms,
            system.dimensions,
            f"{group}.{item.id}",
            unavailable,
        )

    for drive in spec.drives:
        terms = terms_of(drive, "drives")
        if not is_hermitian(terms):
            raise SpecError(f"drives.{drive.id}: operator must be Hermitian")
        drives[drive.id] = terms
    for dissipator in spec.dissipators:
        terms = terms_of(dissipator, "dissipators")
        dissipators[dissipator.id] = (terms, _rate(dissipator, spec.parameters))
    provenance = {
        **system.provenance,
        "parameters": {
            name: parameter.model_dump(exclude_none=True)
            for name, parameter in spec.parameters.items()
        },
        "system_sha256": hashlib.sha256(file.content).hexdigest(),
    }
    return replace(system, provenance=provenance, drive_terms=drives, dissipator_terms=dissipators)


class SystemLoader:
    """Load system files that differ only in values, building each circuit once.

    ``varied`` names the parameters that change between files, ``subsystem.name`` for one in a
    referenced file. Every file gives the model `load_system` gives: a subsystem with unchanged
    values is reused, a circuit's varied values are set in place, and anything else is built
    again. A pickled loader keeps its solved subsystems without their scqubits circuits.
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
        changed: dict[str, bytes] | None = None,
    ) -> ConstructedSystem:
        """Load as `load_system` does, collecting bytes by name for freezing.

        ``files`` collects those read, and ``changed`` those ``parameters`` rewrote, the system
        file as ``system.toml``.
        """
        source = Path(path).resolve()
        read = _reader(source.parent, {} if files is None else files)
        return _construct(_read_system(source, content, parameters, read, changed), self)

    # A held subsystem is put back only once it is solved, so a failed update builds it again.

    def _circuit(self, spec: SystemSpec, key: str):
        values = _circuit_values(spec)
        held = self._held.pop(key, None)
        if not (isinstance(held, _Circuit) and held.accepts(spec, values)):
            prefix = f"{key}." if key else ""
            names = {name.removeprefix(prefix) for name in self._varied if name.startswith(prefix)}
            held = _Circuit(spec, values, names)
        held.update(values)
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


def load_circuit(path: str | Path, *, parameters: dict[str, float] | None = None):
    """The scqubits circuit a circuit's system file builds, to read in the session."""
    spec = _read_system(Path(path).resolve(), parameters=parameters).spec
    if not isinstance(spec.model, CircuitSpec):
        raise SpecError(f"{spec.id}: only a circuit has a scqubits circuit")
    return _Circuit(spec, _circuit_values(spec), set()).circuit
