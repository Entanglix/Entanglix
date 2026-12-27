"""Explicit grids, frozen point plans, partial results and linked replay."""

import copy
import hashlib
import itertools
import json
import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import tomli_w
from pydantic import Field, model_validator

from entanglix.engines.selection import EngineSelectionError, evolves_open_systems
from entanglix.evolution import refuse_dissipation
from entanglix.models import FORMAT_VERSION, FormatVersion, StrictModel, SystemLoader, check_values
from entanglix.protocols import hand_over, override_parameters, target_fields
from entanglix.protocols.plans import LoadedPlan, load_plan, read_plan
from entanglix.protocols.simulate import (
    _adjacent,
    _launch_protocol,
    compile_base,
)
from entanglix.runner import _digest, _load_record


class Axis(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    target: str
    values: list[float] = Field(min_length=1)
    linked_values: dict[str, list[float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_values(self):
        if any(not math.isfinite(v) for v in self.values) or len(set(self.values)) != len(
            self.values
        ):
            raise ValueError("axis values must be finite and unique")
        if any(
            len(v) != len(self.values) or not all(math.isfinite(x) for x in v)
            for v in self.linked_values.values()
        ):
            raise ValueError("linked_values must be finite with one value per axis entry")
        return self


# What each point keeps; the default comes first. Quantities and expectations are always kept.
STORES = {
    "spectrum": ("energies", "quantities", "eigenvectors"),
    "lindblad": ("final", "all"),
    "schrodinger": ("final", "all"),
}


class SweepSpec(StrictModel):
    format_version: FormatVersion
    base: str
    axes: list[Axis] = Field(min_length=1)
    store: Literal["quantities", "energies", "eigenvectors", "final", "all"] | None = None
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Processes that compute points on a CPU; omitted, one.
    workers: int | None = Field(default=None, strict=True, gt=0)
    # Points that a GPU solves in one call, or "auto"; omitted, they run one at a time.
    batch: Annotated[int, Field(strict=True, gt=0)] | Literal["auto"] | None = None

    @property
    def varied(self) -> frozenset[str]:
        """The system parameters the axes set."""
        return frozenset(
            target.removeprefix("parameters.")
            for axis in self.axes
            for target in [axis.target, *axis.linked_values]
            if target.startswith("parameters.")
        )

    @model_validator(mode="after")
    def unique_axes(self):
        if len({axis.id for axis in self.axes}) != len(self.axes):
            raise ValueError("axis IDs must be unique")
        targets = [target for axis in self.axes for target in [axis.target, *axis.linked_values]]
        if len(set(targets)) != len(targets):
            raise ValueError("each sweep target belongs to exactly one axis")
        return self

    @model_validator(mode="after")
    def workers_or_batch(self):
        if self.workers and self.batch:
            raise ValueError("workers applies to device cpu and batch to device cuda; declare one")
        return self


def _set_target(document, target, value):
    fields = target_fields(target)
    allowed = (
        len(fields) == 2
        and fields[0] == "parameters"
        and fields[1].count(".") <= 1
        or len(fields) == 3
        and fields[:2] == ["evolution", "drive_amplitudes_ghz"]
        or len(fields) == 4
        and fields[:2] == ["evolution", "carriers"]
        and fields[-1] == "frequency_ghz"
        or len(fields) == 4
        and fields[:3] == ["evolution", "frame", "frequencies_ghz"]
    )
    if not allowed:
        raise ValueError(f"unsupported sweep target: {target}")
    cursor = document
    for field in fields[:-1]:
        if field not in cursor or not isinstance(cursor[field], dict):
            raise ValueError(f"sweep target must name a declared scalar: {target}")
        cursor = cursor[field]
    if fields[-1] not in cursor or not isinstance(cursor[fields[-1]], (int, float)):
        raise ValueError(f"sweep target must name a declared scalar: {target}")
    cursor[fields[-1]] = value


class Points(Sequence):
    """A sweep's points, each built when it is asked for and not kept."""

    def __init__(self, root: Path, entries: list[dict], loader: SystemLoader):
        self._root, self._entries, self._loader = root, entries, loader

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        directory = self._root / "points" / f"{index:06d}"
        system = self._loader.load(directory / "system.toml")
        point = load_plan(directory / "system.toml", directory / "plan.toml", system=system)
        if point.digest != self._entries[index]["plan_sha256"]:
            raise ValueError(f"frozen point {index} plan digest changed")
        return point


@dataclass(frozen=True)
class LoadedSweep:
    root: Path
    definition: SweepSpec
    manifest: dict
    base: LoadedPlan
    points: Points
    digest: str
    inputs: dict
    input_digests: dict

    @property
    def system(self):
        return self.base.system

    @property
    def workers(self):
        return min(self.definition.workers or 1, len(self.points))

    @property
    def batch(self):
        batch = self.definition.batch
        return min(batch, len(self.points)) if isinstance(batch, int) else batch

    @property
    def store(self):
        return self.definition.store


def load_sweep(root, *, base=None, loader=None):
    """Check every frozen point's identity; points are built one at a time.

    The base is built here unless it is given, with ``loader`` where one holds its subsystems.
    """
    root = Path(root).resolve()
    definition = SweepSpec.model_validate(tomllib.loads((root / "sweep.toml").read_text()))
    manifest = tomllib.loads((root / "sweep-manifest.toml").read_text())
    loader = loader or SystemLoader(definition.varied)
    inputs = {name: root / name for name in manifest["base_inputs"]}
    inputs.update({name: root / name for name in ("sweep.toml", "sweep-manifest.toml")})
    for index, entry in enumerate(manifest["points"]):
        directory = root / "points" / f"{index:06d}"
        point = read_plan(directory / "system.toml", directory / "plan.toml")
        if point.digest != entry["plan_sha256"]:
            raise ValueError(f"frozen point {index} plan digest changed")
        inputs.update({str(path.relative_to(root)): path for path in point.inputs.values()})
    identity = {"spec": definition.model_dump(exclude_none=True), "manifest": manifest}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if base is None:
        system = loader.load(root / "system.toml")
        base = load_plan(root / "system.toml", root / "plan.toml", system=system)
    return LoadedSweep(
        root,
        definition,
        manifest,
        base,
        Points(root, manifest["points"], loader),
        digest,
        inputs,
        {name: _digest(path.read_bytes()) for name, path in inputs.items()},
    )


def compile_sweep(
    protocol,
    directory,
    extras,
    repository,
    *,
    retain_base=False,
    runs_root=Path("research_runs"),
    replay_source=None,
):
    """Build the base once, then freeze every point after checking its declarations and values."""
    content = protocol.read_bytes()
    spec = SweepSpec.model_validate(tomllib.loads(content.decode()))
    loader = SystemLoader(spec.varied)
    gate, loaded_base = compile_base(
        _adjacent(protocol.parent, spec.base),
        directory,
        extras,
        repository,
        retain_base=retain_base,
        runs_root=runs_root,
        replay_source=replay_source,
        loader=loader,
        sweep=True,
        batched=spec.batch is not None,
    )
    if (spec.workers or 1) > 1 and gate["device"] == "cuda":
        raise ValueError(
            "more than one worker requires device cpu; CUDA points run one at a time, or together "
            "with batch"
        )
    base = _load_record(directory / "simulate.toml")
    stores = STORES[gate["kind"]]
    if spec.store not in {None, *stores}:
        raise ValueError(f"a {gate['kind']} sweep stores one of {list(stores)}, not {spec.store}")
    if spec.store == "quantities" and not loaded_base.definition.quantities:
        raise ValueError('store = "quantities" needs at least one quantity in the base')
    # A parameter axis must be declared in both the system and the base overrides.
    for axis in spec.axes:
        for target in [axis.target, *axis.linked_values]:
            _set_target(copy.deepcopy(base), target, axis.values[0])
    plan = _load_record(directory / "plan.toml")
    paths = read_plan(directory / "system.toml", directory / "plan.toml").inputs
    frozen = {name: path.read_bytes() for name, path in paths.items() if name != "plan.toml"}
    open_systems = gate["kind"] == "spectrum" or evolves_open_systems(gate["engine"])
    shape = [len(axis.values) for axis in spec.axes]
    points = []
    scope_values = []
    for index, coordinate in enumerate(itertools.product(*(range(n) for n in shape))):
        varied = {}
        for axis, offset in zip(spec.axes, coordinate):
            varied[axis.target] = axis.values[offset]
            varied.update({name: values[offset] for name, values in axis.linked_values.items()})
        scope_values.append(varied)
        point = copy.deepcopy({"parameters": base["parameters"], **plan})
        for name, value in varied.items():
            _set_target(point, name, value)
        system, files = override_parameters(
            frozen["system.toml"], point.pop("parameters"), frozen.__getitem__
        )
        target = directory / "points" / f"{index:06d}"
        target.mkdir(parents=True)
        files = {
            **frozen,
            **files,
            "system.toml": system,
            "plan.toml": tomli_w.dumps(point).encode(),
        }
        for name, data in files.items():
            (target / name).write_bytes(data)
        rates = check_values(target / "system.toml")
        if gate["kind"] == "schrodinger":
            refuse_dissipation(rates, f"point {index}: ")
        if not open_systems and any(rate > 0 for rate in rates.values()):
            raise EngineSelectionError(
                f"point {index}: engine {gate['engine']} does not support open-system evolution; "
                "no other engine replaces it"
            )
        digest = read_plan(target / "system.toml", target / "plan.toml").digest
        points.append({"index": index, "coordinate": list(coordinate), "plan_sha256": digest})
    canonical = spec.model_dump(exclude_none=True)
    canonical.update(base="simulate.toml", store=spec.store or stores[0])
    (directory / "sweep.toml").write_text(tomli_w.dumps(canonical))
    (directory / "sweep-manifest.toml").write_text(
        tomli_w.dumps(
            {
                "format_version": FORMAT_VERSION,
                "kind": gate["kind"],
                "shape": shape,
                "base_inputs": list(gate["inputs"]),
                "points": points,
            }
        )
    )
    base_paths = {}
    if retain_base:
        replay = spec.model_dump(exclude_none=True)
        replay["base"] = "simulate.toml"
        (directory / "base/sweep.toml").write_text(tomli_w.dumps(replay))
        base_paths["base/sweep.toml"] = directory / "base/sweep.toml"
    loaded = load_sweep(directory, base=loaded_base)
    from entanglix.corrector.sweeps import sweep_listing

    gate.update(
        inputs={name: str(path) for name, path in {**loaded.inputs, **base_paths}.items()},
        spec_sha256={
            **loaded.input_digests,
            **{name: _digest(path.read_bytes()) for name, path in base_paths.items()},
        },
        scope_values=scope_values,
        plan_sha256=loaded.digest,
        protocol_sha256=_digest(content),
        timeout_seconds=spec.timeout_seconds,
        preview=sweep_listing(loaded),
        subsystems=hand_over(loader, directory),
    )
    return gate


def sweep(
    protocol,
    *,
    runs_root=Path("research_runs"),
    repository=None,
    parent_run_ids=(),
    dry_run=False,
    investigation_id=None,
    base=None,
):
    return _launch_protocol(
        protocol,
        runs_root=runs_root,
        repository=repository,
        parent_run_ids=parent_run_ids,
        dry_run=dry_run,
        operation="sweep",
        investigation_id=investigation_id,
        base=base,
    )


def failed_points(run):
    failed = []
    for path in sorted((run / "artifacts/points").glob("*/failure.toml")):
        try:
            failed.append(tomllib.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            failed.append({"index": int(path.parent.name), "error": str(exc)})
    return failed


def partial_results(run):
    points = []
    for path in sorted((run / "artifacts/points").glob("*/result.toml")):
        try:
            item = tomllib.loads(path.read_text())
            output = path.parent / "output.npz"
            if _digest(output.read_bytes()) != item["output_sha256"]:
                raise ValueError("point output digest mismatch")
            points.append(item)
        except (OSError, ValueError, KeyError) as exc:
            points.append({"index": int(path.parent.name), "error": str(exc)})
    failed = failed_points(run)
    return {
        "completed_points": points,
        "completed_count": sum("error" not in item for item in points),
        "failed_points": failed,
        "failed_count": len(failed),
    }
