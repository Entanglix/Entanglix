"""Shared source declaration, system overrides, input freezing and the gate's handover."""

import hashlib
import math
import os
import pickle
import tomllib
from collections.abc import Callable
from pathlib import Path

import tomli_w
from pydantic import Field, model_validator

from entanglix.models import StrictModel, SystemLoader


class SystemSource(StrictModel):
    system: str | None = Field(default=None, min_length=1)
    system_entry: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def one_system_source(self):
        if (self.system is None) == (self.system_entry is None):
            raise ValueError("declare exactly one of system or system_entry")
        return self

    def resolve_system(self, protocol: Path, runs_root: Path, replay_source: Path | None = None):
        from entanglix.catalog import device_source
        from entanglix.runner import _load_record

        if self.system_entry is not None and replay_source is None:
            return device_source(self.system_entry, runs_root)
        name = "system.toml" if self.system_entry is not None else self.system
        source = protocol.parent / name
        if Path(name).name != name or source.resolve().parent != protocol.parent:
            raise ValueError("system must name a file beside the protocol spec")
        inherited = (
            _load_record(replay_source / "run.toml").get("source_entry_ids", [])
            if replay_source
            else []
        )
        return source, {"source_entry_ids": inherited, "parent_run_ids": []}

    def frozen_document(self) -> dict:
        """The spec as frozen: the runner's canonical system filename and no catalog entry."""
        document = self.model_dump(exclude_none=True)
        document.pop("system_entry", None)
        document["system"] = "system.toml"
        return document


def target_fields(target: str) -> list[str]:
    """A target's keys in its document; `subsystem.name` and `circuit.group` are one key each."""
    for table in ("parameters.", "evolution.frame.frequencies_ghz."):
        if target.startswith(table):
            return [*table.split(".")[:-1], target.removeprefix(table)]
    return target.split(".")


def check_finite(target: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"varied value must be finite: {target}")


def set_target(document: dict, target: str, value: float) -> None:
    """Set a scalar that a sweep, simulation or control input declares."""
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


def override_system(content: bytes, changes: dict[str, float], *, owner: str = "") -> bytes:
    """Set declared parameters and circuit offset charges, named by evaluation target."""
    if not changes:
        return content
    document = tomllib.loads(content.decode("utf-8"))
    for target, value in changes.items():
        if target.startswith("parameters."):
            name = target.removeprefix("parameters.")
            if name not in document.get("parameters", {}) or not math.isfinite(value):
                raise ValueError(
                    f"parameter override must name a finite declared parameter: {owner}{name}"
                )
            document["parameters"][name]["value"] = value
        else:
            node = target.removeprefix("model.offset_charges.")
            charges = document["model"].get("offset_charges", {})
            if node not in charges or not math.isfinite(value):
                raise ValueError(
                    f"offset charge override must name a finite declared circuit node: {node}"
                )
            if isinstance(charges[node], dict):
                raise ValueError(
                    f"offset charge {node} references a parameter; override that parameter"
                )
            charges[node] = value
    return tomli_w.dumps(document).encode("utf-8")


def with_parameters(content: bytes, parameters: dict[str, float], *, owner: str = "") -> bytes:
    """Override declared system parameters; the result is the frozen system."""
    return override_system(
        content, {f"parameters.{name}": value for name, value in parameters.items()}, owner=owner
    )


def override_parameters(
    content: bytes, parameters: dict[str, float], read: Callable[[str], bytes]
) -> tuple[bytes, dict[str, bytes]]:
    """The system file with parameters set, and the referenced subsystem files that change.

    ``subsystem.name`` sets a parameter in the file that subsystem references, which ``read``
    supplies. A file that several subsystems reference is copied for the one that changes.
    """
    declared = tomllib.loads(content.decode("utf-8")).get("parameters", {})
    nested: dict[str, dict[str, float]] = {}
    for name, value in parameters.items():
        owner, _, inner = name.rpartition(".")
        if owner and name not in declared:
            nested.setdefault(owner, {})[inner] = value
    content = with_parameters(
        content,
        {name: value for name, value in parameters.items() if name in declared or "." not in name},
    )
    if not nested:
        return content, {}
    document = tomllib.loads(content.decode("utf-8"))
    subsystems = document["model"].get("subsystems", [])
    sources = [item.get("source") for item in subsystems]
    files = {}
    renamed = False
    for index, (item, source) in enumerate(zip(subsystems, sources)):
        if source is None or item["id"] not in nested:
            continue
        data = with_parameters(read(source), nested.pop(item["id"]), owner=f"{item['id']}.")
        name = source
        if sources.count(source) > 1:
            name = f"subsystem-{index}.toml"
            while name in sources:
                name = "copied-" + name
            item["source"], renamed = name, True
        files[name] = data
    if nested:
        unknown = sorted(f"{owner}.{name}" for owner, names in nested.items() for name in names)
        raise ValueError(
            f"parameter override must name a finite declared parameter: {', '.join(unknown)}"
        )
    return tomli_w.dumps(document).encode("utf-8") if renamed else content, files


def read_inputs(inputs: dict[str, Path], digests: dict[str, str], kind: str) -> dict[str, bytes]:
    """Read each loaded input once, refusing one that changed since it was loaded."""
    frozen = {}
    for name, source in inputs.items():
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != digests[name]:
            raise ValueError(f"{kind} input changed during compilation: {name}")
        frozen[name] = data
    return frozen


def base_files(authored: dict[str, bytes], system: str | None, kind: str) -> dict[str, bytes]:
    """Authored inputs under base/, with the system file also under its authored name."""
    # Admission and reruns use the authored bytes, before canonicalization.
    files = {f"base/{name}": data for name, data in authored.items()}
    if system is not None and system != "system.toml":
        alias = f"base/{system}"
        if alias in files:
            raise ValueError(
                f"the system file {system!r} would replace the {kind} input of that name "
                "in the investigation base; rename the system file"
            )
        files[alias] = authored["system.toml"]
    return files


def write_frozen(directory: Path, files: dict[str, bytes]) -> None:
    """Write each frozen input once, read-only."""
    for name, data in files.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        with (directory / name).open("xb") as target:
            target.write(data)
        (directory / name).chmod(0o444)


def hand_over(loader: SystemLoader, directory: Path) -> str:
    """Write the subsystems a launch gate solved for its job; the result names the file."""
    content = pickle.dumps(loader)
    path = directory / "subsystems.pickle"
    path.write_bytes(content)
    return f"{hashlib.sha256(content).hexdigest()}:{path}"


def handed_over() -> SystemLoader | None:
    """The loader holding the subsystems this job's gate solved, or None without one."""
    if "ENTANGLIX_SUBSYSTEMS" not in os.environ:
        return None
    digest, _, path = os.environ["ENTANGLIX_SUBSYSTEMS"].partition(":")
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("solved subsystems changed after launch validation")
    return pickle.loads(content)
