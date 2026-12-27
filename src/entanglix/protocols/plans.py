"""Validated CPU computation plans with numeric inputs kept in adjacent NPZ files."""

import hashlib
import io
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from entanglix.engines.frames import prepare_dynamics
from entanglix.evolution import Carrier, EvolutionInput, RotatingFrame, normalize_input
from entanglix.models import ConstructedSystem, FormatVersion, StrictModel, load_system
from entanglix.quantities import (
    Labels,
    Observable,
    PythonQuantity,
    Quantity,
    check_labels,
    check_quantities,
    observable_terms,
)


class Refinement(StrictModel):
    # Either this or, for a hierarchical circuit, one step per group.
    retained_levels_step: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda step: step is None
    )
    cutoff_steps: dict[str, Annotated[int, Field(strict=True, gt=0)]] = Field(default_factory=dict)
    # Omitted when empty.
    hierarchy_levels_steps: list[Annotated[int, Field(strict=True, gt=0)]] = Field(
        default_factory=list, exclude_if=lambda steps: not steps
    )


class CarrierSpec(StrictModel):
    frequency_ghz: float = Field(gt=0, allow_inf_nan=False)
    phase_rad: float = Field(default=0.0, allow_inf_nan=False)


class FrameSpec(StrictModel):
    frequencies_ghz: dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]]
    rwa: Literal[True]
    excitation_numbers: dict[str, list[int]] = Field(default_factory=dict)


class EvolutionSpec(StrictModel):
    array_file: str
    initial_state: str
    times_ns: list[float]
    observables: dict[str, str | Observable] = Field(default_factory=dict)
    drive_amplitudes_ghz: dict[str, float | list[float]] = Field(default_factory=dict)
    rtol: float = 1e-10
    atol: float = 1e-12
    max_steps: int = Field(strict=True, gt=0, default=100_000)
    carriers: dict[str, CarrierSpec] = Field(default_factory=dict)
    frame: FrameSpec | None = None


QuantityName = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]


# The engines for a spectrum on each device. The first is a single one's default, the last a
# sweep's.
SPECTRUM_ENGINES = {"cpu": ("scipy",), "cuda": ("cudensitymat", "jax-davidson", "jax-filter")}


class ExecutionPlan(StrictModel):
    format_version: FormatVersion
    kind: Literal["lindblad", "schrodinger", "spectrum"]
    # Any built-in or plugin name; availability and capabilities are resolved at admission.
    engine: str = Field(default="qutip-cpu", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    device: Literal["cpu", "cuda"] = "cpu"
    levels: int | None = Field(default=None, strict=True, gt=0)
    evolution: EvolutionSpec | None = None
    refinement: dict[str, Refinement] = Field(default_factory=dict)
    quantities: dict[QuantityName, Quantity] = Field(default_factory=dict)
    # Omitted, DE.
    labels: Labels | None = None
    # The segments check's trace distance; omitted, the policy's.
    segment_tolerance: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_kind(self):
        if (self.kind == "spectrum") != (self.evolution is None):
            raise ValueError(
                "lindblad and schrodinger require evolution; spectrum must not contain evolution"
            )
        if self.kind == "spectrum" and self.levels is None:
            raise ValueError("spectrum requires levels")
        if self.kind != "spectrum" and self.levels is not None:
            raise ValueError(f"{self.kind} must not contain levels")
        if self.kind == "spectrum" and self.engine not in SPECTRUM_ENGINES[self.device]:
            engines = " or ".join(SPECTRUM_ENGINES[self.device])
            raise ValueError(
                f"spectrum requires engine {engines} on device {self.device}, not {self.engine}"
            )
        if self.engine == "cudensitymat" and self.device != "cuda":
            raise ValueError("cudensitymat requires device cuda")
        if self.engine == "qutip-cpu" and self.device != "cpu":
            raise ValueError("qutip-cpu requires device cpu")
        if self.kind == "spectrum":
            if self.segment_tolerance is not None:
                raise ValueError("segment_tolerance requires evolution")
        else:
            if self.labels is not None:
                raise ValueError("labels requires spectrum")
            for name, item in self.quantities.items():
                if not isinstance(item, PythonQuantity):
                    raise ValueError(f"quantity {name}: {item.kind} requires spectrum")
            if shared := sorted(self.quantities.keys() & self.evolution.observables.keys()):
                raise ValueError(f"quantities and observables share names: {shared}")
        return self


@dataclass(frozen=True)
class LoadedPlan:
    definition: ExecutionPlan
    system: ConstructedSystem
    request: EvolutionInput | None
    digest: str
    inputs: dict[str, Path]
    input_digests: dict[str, str]
    # The quantity files, by name, from the bytes the digests cover.
    functions: dict[str, bytes]


@dataclass(frozen=True)
class FrozenPlan:
    """A plan with its inputs and identity, as read without its model."""

    definition: ExecutionPlan
    digest: str
    inputs: dict[str, Path]
    input_digests: dict[str, str]
    # The evolution's array file and the quantity files, from the bytes the digests cover.
    arrays: bytes | None
    functions: dict[str, bytes]


def read_plan(
    system_path: Path, plan_path: Path, system: ConstructedSystem | None = None
) -> FrozenPlan:
    from entanglix.runner import _system_inputs

    content = plan_path.read_bytes()
    plan = ExecutionPlan.model_validate(tomllib.loads(content.decode("utf-8")))
    paths, hashes = _system_inputs(system_path.resolve(), system, reserved={"plan.toml"})
    paths["plan.toml"] = plan_path.resolve()
    hashes["plan.toml"] = hashlib.sha256(content).hexdigest()

    def beside(label, name):
        if name in paths:
            raise ValueError(f"{label} conflicts with a system or reserved input")
        path = plan_path.parent / name
        if path.resolve().parent != plan_path.resolve().parent:
            raise ValueError(f"{label} must stay beside the plan")
        # Hash the same bytes that are used, so gate/freezing detects input changes.
        data = path.read_bytes()
        paths[name] = path.resolve()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    arrays = None
    if plan.evolution is not None:
        name = plan.evolution.array_file
        if Path(name).name != name or Path(name).suffix != ".npz":
            raise ValueError("evolution.array_file must name an NPZ file beside the plan")
        arrays = beside("evolution.array_file", name)
    functions = {}
    for item in plan.quantities.values():
        if isinstance(item, PythonQuantity) and item.file not in functions:
            functions[item.file] = beside(f"quantity file {item.file}", item.file)
    identity = {
        "definition": plan.model_dump(exclude_none=True),
        "inputs": {name: value for name, value in hashes.items() if name != "plan.toml"},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return FrozenPlan(plan, digest, paths, hashes, arrays, functions)


def load_plan(
    system_path: Path, plan_path: Path, *, system: ConstructedSystem | None = None
) -> LoadedPlan:
    """Load a plan with its model; ``system`` is that model where it is already built."""
    system = load_system(system_path) if system is None else system
    frozen = read_plan(system_path, plan_path, system)
    plan = frozen.definition
    if plan.levels is not None:
        dimension = math.prod(system.dimensions)
        if plan.levels > dimension:
            raise ValueError("spectrum levels exceed the model dimension")
        # cuDensityMat's eigensolver needs room for twice the vectors, at least 5 for every level.
        most = (dimension - 1) // 10
        if plan.engine == "cudensitymat" and plan.levels > most and not system.solved:
            raise ValueError(
                f"engine cudensitymat gives at most {most} levels of a model of dimension "
                f"{dimension}; reduce levels, or use a JAX engine or device cpu"
            )
    check_quantities(system, plan.quantities)
    check_labels(system, plan.labels, plan.levels)
    request = None
    if plan.evolution is not None:
        spec = plan.evolution
        with np.load(io.BytesIO(frozen.arrays), allow_pickle=False) as archive:
            state = np.array(archive[spec.initial_state])
        if state.dtype.kind not in "iufc":
            raise ValueError("initial_state must be a numeric array")
        operators = {
            name: observable_terms(system, value) for name, value in spec.observables.items()
        }
        request = EvolutionInput(
            state,
            np.asarray(spec.times_ns),
            operators,
            {name: np.asarray(value) for name, value in spec.drive_amplitudes_ghz.items()},
            spec.rtol,
            spec.atol,
            spec.max_steps,
            {name: Carrier(**value.model_dump()) for name, value in spec.carriers.items()},
            RotatingFrame(**spec.frame.model_dump()) if spec.frame is not None else None,
            kets=plan.kind == "schrodinger",
        )
        prepare_dynamics(system, normalize_input(system, request))
    return LoadedPlan(
        plan,
        system,
        request,
        frozen.digest,
        frozen.inputs,
        frozen.input_digests,
        frozen.functions,
    )


def load_computation(root):
    if (root / "sweep-manifest.toml").exists():
        from entanglix.protocols.sweep import load_sweep

        return load_sweep(root)
    return load_plan(root / "system.toml", root / "plan.toml")
