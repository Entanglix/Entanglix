"""One public simulation, compiled to a frozen plan with checks available on request."""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from contextlib import nullcontext
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import tomli_w
from pydantic import Field

from entanglix.corrector.dynamics import check_listing
from entanglix.engines.selection import EngineSelectionError, select_engine
from entanglix.installation import environment_lease, missing_hint
from entanglix.models import FORMAT_VERSION, FormatVersion, StrictModel, SystemLoader
from entanglix.protocols import (
    SystemSource,
    base_files,
    hand_over,
    read_inputs,
    write_frozen,
)
from entanglix.protocols.plans import (
    SPECTRUM_ENGINES,
    EvolutionSpec,
    QuantityName,
    Refinement,
    load_plan,
    read_plan,
)
from entanglix.quantities import Labels, PythonQuantity, Quantity, check_function
from entanglix.runner import (
    _cpu_job_context,
    _digest,
    _execute_job,
    _load_record,
    _read_attempt,
    _system_inputs,
    acquire_gpu,
    capture_code,
    capture_environment,
    check_frozen,
    check_gpu_environment,
    create_run,
    engine_defaults,
    process_failure,
    record_finish,
    select_gpu,
)


class Needs(StrictModel):
    gradients: bool = Field(strict=True, default=False)
    device: Literal["cpu", "cuda"] = "cpu"


class OutputGrid(StrictModel):
    start: float = Field(allow_inf_nan=False)
    stop: float = Field(allow_inf_nan=False)
    count: int = Field(strict=True, ge=2)


class SimulationEvolution(EvolutionSpec):
    array_file: str | None = None
    initial_state: str | list[Annotated[int, Field(strict=True, ge=0)]]
    times_ns: list[float] | OutputGrid


class SimulationSpec(SystemSource):
    format_version: FormatVersion
    parameters: dict[str, float] = Field(default_factory=dict)
    kind: Literal["lindblad", "schrodinger", "spectrum"] = "lindblad"
    engine: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    needs: Needs = Field(default_factory=Needs)
    levels: int | None = None
    evolution: SimulationEvolution | None = None
    refinement: dict[str, Refinement] = Field(default_factory=dict)
    quantities: dict[QuantityName, Quantity] = Field(default_factory=dict)
    labels: Labels | None = None
    segment_tolerance: float | None = None
    timeout_seconds: float | None = None

    @property
    def quantity_files(self) -> list[str]:
        files = [q.file for q in self.quantities.values() if isinstance(q, PythonQuantity)]
        return list(dict.fromkeys(files))


def _adjacent(root, name):
    path = root / name
    if Path(name).name != name or path.resolve().parent != root.resolve():
        raise ValueError("protocol input files must stay beside the protocol spec")
    return path


def compile_simulation(protocol: Path, directory: Path, *arguments, **options):
    """Compile and check in the synchronized job environment, before admission."""
    loader = SystemLoader()
    gate, _ = compile_base(protocol, directory, *arguments, loader=loader, **options)
    return {**gate, "subsystems": hand_over(loader, directory)}


def compile_base(
    protocol: Path,
    directory: Path,
    extras: list[str],
    repository: Path,
    *,
    values=None,
    retain_base=False,
    runs_root=Path("research_runs"),
    replay_source=None,
    loader: SystemLoader,
    sweep=False,
    batched=False,
):
    """The launch record of a simulation and its loaded plan, which a sweep's points vary.

    ``sweep`` tells that points will vary it, and ``batched`` that several share one call.
    """
    content = protocol.read_bytes()
    raw = tomllib.loads(content.decode())
    if values:
        from entanglix.protocols.sweep import _set_target

        for target, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"varied value must be finite: {target}")
            _set_target(raw, target, value)
    spec = SimulationSpec.model_validate(raw)
    if spec.timeout_seconds is not None and (
        not math.isfinite(spec.timeout_seconds) or spec.timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be finite and positive")
    source, catalog = spec.resolve_system(protocol.resolve(), runs_root, replay_source)
    source = source.resolve()
    # Built once, overrides included; freezing checks the authored bytes it was built from.
    files, changed = {}, {}
    system = loader.load(source, parameters=spec.parameters, files=files, changed=changed)
    reserved = {"plan.toml", "simulate.toml"}
    paths, hashes = _system_inputs(source, None, reserved=reserved, files=files)
    inputs = read_inputs(paths, hashes, "system")
    adjacent = list(spec.quantity_files)
    if spec.evolution is not None and spec.evolution.array_file is not None:
        if spec.evolution.array_file in {*inputs, *reserved}:
            raise ValueError("an array initial_state requires a distinct adjacent array_file")
        adjacent.append(spec.evolution.array_file)
    inputs |= {name: _adjacent(protocol.parent, name).read_bytes() for name in adjacent}
    base_inputs, base = {}, {}
    if retain_base:
        authored = {**inputs, "simulate.toml": content}
        base_inputs = {name: _digest(data) for name, data in authored.items()}
        base = base_files(authored, spec.system, "simulation")
    inputs.update(changed)
    write_frozen(directory, {**inputs, **base})
    definition = {
        "format_version": FORMAT_VERSION,
        "kind": spec.kind,
        "engine": "qutip-cpu",
        "refinement": {name: step.model_dump() for name, step in spec.refinement.items()},
        "quantities": {name: item.model_dump() for name, item in spec.quantities.items()},
    }
    if spec.segment_tolerance is not None:
        definition["segment_tolerance"] = spec.segment_tolerance
    # A replay keeps its source run's engine, whatever the current default.
    pinned_engine = None
    if replay_source is not None:
        pinned_engine = _load_record(replay_source / "run.toml")["engine"]
    if spec.kind == "spectrum":
        device = spec.needs.device
        engines = SPECTRUM_ENGINES[device]
        default = pinned_engine if pinned_engine in engines else engines[-1 if sweep else 0]
        definition.update(engine=spec.engine or default, device=device)
    if spec.levels is not None:
        definition["levels"] = spec.levels
    if spec.labels is not None:
        definition["labels"] = spec.labels.model_dump(exclude_none=True)
    for item in spec.quantities.values():
        if isinstance(item, PythonQuantity):
            check_function(inputs[item.file], item.file, item.function)
    if spec.evolution is not None:
        evolution = spec.evolution.model_dump(exclude_none=True)
        if isinstance(spec.evolution.times_ns, OutputGrid):
            grid = spec.evolution.times_ns
            if grid.stop <= grid.start:
                raise ValueError("output grid stop must exceed start")
            evolution["times_ns"] = np.linspace(grid.start, grid.stop, grid.count).tolist()
        initial = spec.evolution.initial_state
        if isinstance(initial, list):
            if spec.evolution.array_file is not None:
                raise ValueError("a basis initial_state must not declare array_file")
            if len(initial) != len(system.dimensions) or any(
                type(index) is not int or not 0 <= index < size
                for index, size in zip(initial, system.dimensions)
            ):
                raise ValueError("initial_state must contain one valid level per subsystem")
            name = "initial-state.npz"
            if name in inputs:
                raise ValueError("initial-state.npz is reserved for a generated basis state")
            state = np.zeros(math.prod(system.dimensions), dtype=complex)
            state[np.ravel_multi_index(tuple(initial), system.dimensions)] = 1
            np.savez(directory / name, initial_state=state)
            evolution.update(array_file=name, initial_state="initial_state")
        elif spec.evolution.array_file is None:
            raise ValueError("an array initial_state requires a distinct adjacent array_file")
        definition["evolution"] = evolution
    plan = directory / "plan.toml"
    plan.write_text(tomli_w.dumps(definition))
    loaded = load_plan(directory / "system.toml", plan, system=system)
    if spec.kind == "spectrum":
        if spec.needs.gradients:
            raise ValueError("a spectrum has no gradients")
        if batched and spec.needs.device != "cuda":
            raise EngineSelectionError("a spectral sweep does not support batching on a CPU")
        engine = loaded.definition.engine
        needed = SPECTRUM_ENGINES[spec.needs.device][-1]
        if sweep and engine != needed:
            raise EngineSelectionError(
                f"engine {engine} solves single spectra; a new sweep would use {needed}"
            )
        if spec.needs.device == "cuda":
            package, needed, component = {
                "jax": ("jax-cuda13-plugin", "JAX's CUDA plugin", "dynamiqs-cuda"),
                "cudensitymat": ("qutip-cuquantum", "cuDensityMat", "cudensitymat"),
            }[engine]
            try:
                version(package)
            except PackageNotFoundError as exc:
                raise EngineSelectionError(
                    f"a spectrum with engine {engine} needs {needed}" + missing_hint(component)
                ) from exc
        selection = None
    else:
        available = {"qutip-cpu"}
        for engine, package in (("dynamiqs", "dynamiqs"), ("cudensitymat", "qutip-cuquantum")):
            try:
                version(package)
                available.add(engine)
            except PackageNotFoundError:
                pass
        selection = select_engine(
            loaded.system,
            loaded.request,
            available_engines=available,
            needs_gradients=spec.needs.gradients,
            device=spec.needs.device,
            batched=batched,
            engine=spec.engine,
            pinned=pinned_engine,
            defaults=engine_defaults(),
        )
        if selection.engine == "dynamiqs" and spec.needs.device == "cuda":
            try:
                version("jax-cuda13-plugin")
            except PackageNotFoundError as exc:
                raise EngineSelectionError(
                    f"engine dynamiqs ({selection.source}) needs JAX's CUDA plugin for device cuda"
                    + missing_hint("dynamiqs-cuda")
                ) from exc
        definition.update(engine=selection.engine, device=spec.needs.device)
        plan.write_text(tomli_w.dumps(definition))
        # The engine changes the plan's identity, not the request already checked.
        final = read_plan(directory / "system.toml", plan, system)
        loaded = replace(
            loaded,
            definition=final.definition,
            digest=final.digest,
            input_digests=final.input_digests,
        )
    canonical = spec.model_dump(exclude_none=True)
    canonical.pop("system_entry", None)
    canonical["system"] = "system.toml"
    (directory / "simulate.toml").write_text(tomli_w.dumps(canonical))
    gpu_check = None
    if spec.needs.device == "cuda":
        descriptor = os.environ.get("ENTANGLIX_GPU_LOCK_FD")
        if descriptor is None:
            raise ValueError("GPU launch check requires the inherited device lock")
        os.fstat(int(descriptor))
        gpu_check = check_gpu_environment(
            os.environ["CUDA_VISIBLE_DEVICES"], engine=loaded.definition.engine
        )
    paths = {
        **loaded.inputs,
        "simulate.toml": directory / "simulate.toml",
        **{name: directory / name for name in base},
    }
    selection_details = (
        {key: value for key, value in selection.__dict__.items() if value is not None}
        if selection
        else {}
    )
    gate = {
        **catalog,
        "base_inputs": base_inputs,
        "scope_values": [values or {}],
        "preview": check_listing(
            loaded,
            timeout_seconds=spec.timeout_seconds,
            selection=selection_details,
        ),
        "system_id": loaded.system.id,
        "inputs": {name: str(path) for name, path in paths.items()},
        "spec_sha256": {name: _digest(path.read_bytes()) for name, path in paths.items()},
        "engine": loaded.definition.engine,
        "device": spec.needs.device,
        "needs": canonical["needs"],
        "kind": loaded.definition.kind,
        "plan_sha256": loaded.digest,
        "selection": selection_details,
        "gpu_check": gpu_check,
        "timeout_seconds": spec.timeout_seconds,
        "protocol_sha256": _digest(content),
        "environment": capture_environment(
            repository / "uv.lock",
            extras=tuple(extras),
            gpu=gpu_check["gpu"] if gpu_check else None,
        ),
    }
    return gate, loaded


def simulate(
    protocol: Path,
    *,
    runs_root: Path = Path("research_runs"),
    repository: Path | None = None,
    parent_run_ids: tuple[str, ...] = (),
    dry_run: bool = False,
    investigation_id: str | None = None,
    base: str | None = None,
    values: dict[str, float] | None = None,
) -> dict:
    """Launch one simulation without unrequested scientific checks."""
    return _launch_protocol(
        protocol,
        runs_root=runs_root,
        repository=repository,
        parent_run_ids=parent_run_ids,
        dry_run=dry_run,
        operation="simulate",
        investigation_id=investigation_id,
        base=base,
        values=values,
    )


def _launch_protocol(protocol, *, repository, **arguments):
    repository = (repository or Path(__file__).resolve().parents[3]).resolve()
    # The lease covers resolving the extras set, the launch gate and the job's whole life.
    with environment_lease(repository) as lease:
        return _launch_leased(protocol, repository=repository, lease=lease, **arguments)


def _launch_leased(
    protocol,
    *,
    runs_root,
    repository,
    lease,
    parent_run_ids,
    dry_run,
    operation,
    investigation_id=None,
    base=None,
    values=None,
    replay_source=None,
):
    if investigation_id is None and (base is not None or values is not None):
        raise ValueError("base and varied values require an investigation")
    if investigation_id is not None and base is None:
        raise ValueError("an investigation launch requires its base name")
    command, environment, extras = _cpu_job_context(
        repository, f"entanglix.protocols._{operation}_job"
    )
    try:
        source = protocol
        if operation == "sweep":
            from entanglix.protocols.sweep import SweepSpec

            spec = SweepSpec.model_validate(_load_record(protocol))
            source = _adjacent(protocol.parent, spec.base)
        document = _load_record(source)
        if operation == "calibrate":
            device = "cpu"
        elif operation == "control":
            from entanglix.protocols.control import ControlSpec

            device = ControlSpec.model_validate(document).needs.device
        else:
            device = SimulationSpec.model_validate(document).needs.device
    except (OSError, ValueError) as exc:
        raise ValueError(f"{operation} rejected: {exc}") from exc
    with acquire_gpu(select_gpu()) if device == "cuda" else nullcontext() as gpu:
        # The gate loads plugins, so it sees the job's CUDA settings.
        if gpu is not None:
            environment.update(
                CUDA_VISIBLE_DEVICES=gpu.device,
                JAX_PLATFORMS="cuda,cpu",
                XLA_PYTHON_CLIENT_PREALLOCATE="false",
                ENTANGLIX_GPU_LOCK_FD=str(gpu.fileno()),
            )
        with tempfile.TemporaryDirectory(prefix=f"entanglix-{operation}-") as scratch:
            check = subprocess.run(
                [*command, "check"],
                input=json.dumps(
                    {
                        "protocol": str(protocol.resolve()),
                        "directory": scratch,
                        "repository": str(repository),
                        "extras": extras,
                        "runs_root": str(runs_root.resolve()),
                        "replay_source": str(replay_source) if replay_source else None,
                        "retain_base": investigation_id is not None,
                        **({"values": values} if operation in {"simulate", "control"} else {}),
                    }
                ),
                env=environment,
                text=True,
                capture_output=True,
                pass_fds=(lease.fileno(), *((gpu.fileno(),) if gpu is not None else ())),
            )
            if check.returncode:
                raise ValueError(process_failure(check, f"{operation} launch rejected"))
            gate = json.loads(check.stdout)
            if gate["device"] != device:
                raise ValueError("device request changed during launch validation")
            if dry_run and investigation_id is not None:
                from entanglix.investigations import admit, investigation_path
                from entanglix.runner import _scope_defaults

                path = investigation_path(runs_root, investigation_id)
                with admit(
                    path,
                    operation=operation,
                    base_name=base,
                    hashes=gate["base_inputs"],
                    points=gate["scope_values"],
                    defaults=_scope_defaults(
                        {name: Path(path) for name, path in gate["inputs"].items()}, operation
                    ),
                    timeout_seconds=gate["timeout_seconds"],
                ):
                    pass
            if dry_run:
                return {"exit_code": 0, "preview": gate["preview"]}
            print(json.dumps({"preview": gate["preview"]}, indent=2), file=sys.stderr, flush=True)
            digest = {"control": "problem_sha256", "calibrate": "calibration_sha256"}
            launch = {
                key: gate[key]
                for key in (
                    "kind",
                    "selection",
                    "protocol_sha256",
                    digest.get(operation, "plan_sha256"),
                )
            }
            if operation == "control":
                launch["control_model"] = {
                    key: gate["preview"][key]
                    for key in (
                        "omitted_dissipators",
                        "channel_order",
                        "frame",
                        "energy_origin_ghz",
                    )
                }
                if "starting_pulse" in gate:
                    launch["starting_pulse"] = gate["starting_pulse"]
            if investigation_id is not None:
                launch["varied_values"] = values or {}
            if gate["timeout_seconds"] is not None:
                launch["timeout_seconds"] = gate["timeout_seconds"]
            with create_run(
                system_id=gate["system_id"],
                protocol=operation,
                investigation_id=investigation_id,
                base=base,
                base_inputs=gate["base_inputs"] if investigation_id is not None else None,
                values=gate["scope_values"] if investigation_id is not None else None,
                inputs={name: Path(path) for name, path in gate["inputs"].items()},
                environment=gate["environment"],
                code=capture_code(repository),
                engine=gate["engine"],
                device=gate["device"],
                needs=gate["needs"],
                runs_root=runs_root.resolve(),
                parent_run_ids=tuple(
                    dict.fromkeys((*parent_run_ids, *gate.get("parent_run_ids", [])))
                ),
                source_entry_ids=tuple(gate.get("source_entry_ids", [])),
                launch=launch,
                gpu=gpu,
            ) as owner:
                run = owner.path
                try:
                    if _load_record(run / "run.toml")["spec_sha256"] != gate["spec_sha256"]:
                        raise ValueError(f"inputs changed after {operation} validation")
                    environment.update(ENTANGLIX_RUN_DIR=str(run))
                    if "subsystems" in gate:
                        environment.update(ENTANGLIX_SUBSYSTEMS=gate["subsystems"])
                    result = _execute_job(
                        owner,
                        command,
                        environment,
                        timeout_seconds=gate["timeout_seconds"],
                        gpu=gpu,
                        environment_lock=lease.fileno(),
                        job_input={
                            "sweep": "sweep-manifest.toml",
                            "simulate": "plan.toml",
                            "control": "problem.toml",
                            "calibrate": "calibrate.toml",
                        }[operation],
                    )
                    if operation == "sweep":
                        from entanglix.protocols.sweep import failed_points

                        result["failed_count"] = len(failed_points(run))
                except (Exception, KeyboardInterrupt) as exc:
                    status, exit_code = (
                        ("aborted", 130) if isinstance(exc, KeyboardInterrupt) else ("failed", 64)
                    )
                    if not (run / "FINISHED").exists():
                        (run / "run.log").write_text(f"{operation} launch failed: {exc}\n")
                        record_finish(
                            owner,
                            status=status,
                            exit_code=exit_code,
                            wall_seconds=0,
                            gpu_seconds=time.monotonic() - gpu.allocated_at if gpu else 0,
                        )
                    result = {"path": str(run), "exit_code": exit_code, "status": status}
    return result


def _rerun_protocol(run, *, operation, repository=None, runs_root=None):
    record = _read_attempt(run)
    if record["manifest"]["protocol"] != operation or record["status"] in {"active", "unknown"}:
        raise ValueError(f"rerun requires an inactive {operation} attempt")
    run = Path(record["path"])
    repository = (repository or Path(__file__).resolve().parents[3]).resolve()
    check_frozen(run, record["manifest"]["spec_sha256"])
    manifest = record["manifest"]
    investigation_id = manifest.get("investigation_id")
    if investigation_id and runs_root is not None and runs_root.resolve() != run.parent.parent:
        raise ValueError("investigation reruns must retain their runs root")
    protocol = run / "spec" / f"{operation}.toml"
    if investigation_id:
        protocol = run / "spec/base" / f"{operation}.toml"
    result = _launch_protocol(
        protocol,
        operation=operation,
        dry_run=False,
        repository=repository,
        runs_root=runs_root or run.parent.parent,
        parent_run_ids=(run.name,),
        investigation_id=investigation_id,
        base=manifest.get("investigation_base"),
        values=manifest.get("launch", {}).get("varied_values")
        if operation in {"simulate", "control"} and investigation_id
        else None,
        replay_source=run,
    )
    replay = _read_attempt(Path(result["path"]))["manifest"]
    result["replay"] = {
        "code_matches": replay["code"] == record["manifest"]["code"],
        "environment_matches": replay["env_hash"] == record["manifest"]["env_hash"],
    }
    return result
