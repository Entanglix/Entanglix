"""Research project setup from fixed templates, the shipped conduct and links to shared files."""

import hashlib
import json
import os
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import tomli_w

from entanglix import installation

RUNTIMES = ("claude", "codex", "cursor", "other")
PRIVILEGES = ("none", "on-request")
# Every project on an installation shares these folders of it through links. Codex and Cursor
# find skills under .agents, as does any runtime that follows the convention.
SHARED = {
    ".agents/skills": "skills",
    "reference/operations": "docs/operations",
    "reference/examples": "examples",
}
DECISION_COMMANDS = ("investigation-decision", "apply-device-update", "promote")
PROJECT_RECORD = Path(".entanglix/project.toml")
# The CLI's default runs root, so operator commands run from the project find the server's records.
RUNS = Path("research_runs")
MAX_WAIT = 3600


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def server_entry(root: Path, directory: Path, device: str) -> tuple[str, list[str]]:
    """The installation's absolute server command; the extras set is resolved per launch."""
    arguments = ["-m", "entanglix.mcp", "--runs-root", str(directory / RUNS), "--device", device]
    if "XDG_STATE_HOME" in os.environ:
        arguments += ["--state-directory", str(Path(os.environ["XDG_STATE_HOME"]).resolve())]
    arguments += ["--max-wait", str(MAX_WAIT)]
    return str(root / ".venv/bin/python"), arguments


def _files(root: Path, directory: Path, runtimes, device, privilege) -> tuple[dict, dict]:
    """Every file and link setup owns, by project-relative path."""
    conduct = (root / "docs/research-agent.md").read_bytes()
    files = {}
    links = {name: str(root / source) for name, source in SHARED.items()}
    if "claude" in runtimes:
        files["CLAUDE.md"] = conduct
    if set(runtimes) - {"claude"}:
        files["AGENTS.md"] = conduct
    command, arguments = server_entry(root, directory, device)
    blocked = [f"Bash(entanglix {name}:*)" for name in DECISION_COMMANDS]
    permission = "deny" if privilege == "none" else "ask"
    justification = (
        "Human action: the operator runs this in their own terminal."
        if privilege == "none"
        else "Human action: run only the exact command the user asked for."
    )
    if "claude" in runtimes:
        entry = {"command": command, "args": arguments, "timeout": (MAX_WAIT + 60) * 1000}
        files[".mcp.json"] = (
            json.dumps({"mcpServers": {"entanglix": entry}}, indent=2) + "\n"
        ).encode()
        # Claude Code and Codex pre-approve the research tools; the conduct gates
        # launching a job. Claude Code asks before it reads outside the project, links included.
        settings = {
            "permissions": {
                "allow": ["mcp__entanglix__*"],
                permission: blocked,
                "additionalDirectories": list(links.values()),
            },
            "env": {"CUDA_VISIBLE_DEVICES": ""},
        }
        files[".claude/settings.json"] = (json.dumps(settings, indent=2) + "\n").encode()
    if "codex" in runtimes:
        config = {
            "shell_environment_policy": {"set": {"CUDA_VISIBLE_DEVICES": ""}},
            "mcp_servers": {
                "entanglix": {
                    "command": command,
                    "args": arguments,
                    "startup_timeout_sec": 60,
                    "tool_timeout_sec": MAX_WAIT + 60,
                    "default_tools_approval_mode": "approve",
                }
            },
        }
        files[".codex/config.toml"] = tomli_w.dumps(config).encode()
        decision = "forbidden" if privilege == "none" else "prompt"
        files[".codex/rules/operator.rules"] = (
            "prefix_rule(\n"
            f'    pattern=["entanglix", {json.dumps(list(DECISION_COMMANDS))}],\n'
            f'    decision="{decision}",\n'
            f'    justification="{justification}",\n'
            ")\n"
        ).encode()
    if "cursor" in runtimes:
        entry = {"type": "stdio", "command": command, "args": arguments}
        files[".cursor/mcp.json"] = (
            json.dumps({"mcpServers": {"entanglix": entry}}, indent=2) + "\n"
        ).encode()
        # A hook on shell commands answers for the decision commands. Cursor keeps tool
        # approval and the session's environment in the user's own settings.
        answer = json.dumps(
            {
                "permission": permission,
                "user_message": justification,
                "agent_message": justification,
            }
        )
        hook = {
            "command": f"cat >/dev/null; echo '{answer}'",
            "matcher": f"entanglix +({'|'.join(DECISION_COMMANDS)})",
            "failClosed": True,
        }
        files[".cursor/hooks.json"] = (
            json.dumps({"version": 1, "hooks": {"beforeShellExecution": [hook]}}, indent=2) + "\n"
        ).encode()
    return files, links


def _resolve_device(root: Path, device: str) -> str:
    """auto computes on a GPU only with the GPU component and exactly one device."""
    if device == "cpu":
        return ""
    if device != "auto":
        return device
    if "gpu" not in installation.components(root)["components"]:
        return ""
    devices = installation.gpus()
    if len(devices) > 1:
        listed = ", ".join(f"{gpu['uuid']} ({gpu['name']})" for gpu in devices)
        raise ValueError(f"several GPUs found; choose one with --device UUID: {listed}")
    return devices[0]["uuid"] if devices else ""


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _current(path: Path):
    if path.is_symlink():
        return ("link", os.readlink(path))
    if path.is_file():
        return ("file", _digest(path.read_bytes()))
    return None if not path.exists() else ("other", None)


def setup_project(
    directory: Path,
    *,
    runtimes: tuple[str, ...] | None = None,
    device: str | None = None,
    privilege: str | None = None,
    refresh: bool = False,
    root: Path = installation.ROOT,
) -> dict:
    """Write a project's conduct, links and runtime configuration, all or nothing."""
    installed = installation.record(root)
    if installed is None:
        raise ValueError(
            "setup-project prepares projects for an installed Entanglix; a development "
            "checkout follows the manual workspace steps in docs/operations/mcp.md"
        )
    directory = directory.expanduser().resolve()
    record_path = directory / PROJECT_RECORD
    previous = None
    if record_path.exists():
        if not refresh:
            raise ValueError(f"{directory} is already set up; refresh it with --refresh")
        with record_path.open("rb") as stream:
            previous = tomllib.load(stream)
        runtimes = runtimes or tuple(previous["runtimes"])
        privilege = privilege or previous["agent_command_privilege"]
        device = device if device is not None else previous["device"]
    elif refresh:
        raise ValueError(f"{directory} has no Entanglix project setup to refresh")
    if not runtimes:
        raise ValueError("--runtime names at least one of claude, codex, cursor and other")
    unknown = set(runtimes) - set(RUNTIMES)
    if unknown:
        raise ValueError(f"unknown runtimes: {sorted(unknown)}; choose from {list(RUNTIMES)}")
    privilege = privilege or "none"
    if privilege not in PRIVILEGES:
        raise ValueError(f"--agent-command-privilege is one of {list(PRIVILEGES)}")
    runtimes = tuple(sorted(set(runtimes)))
    device = _resolve_device(root, "auto" if device is None else device)
    files, links = _files(root, directory, runtimes, device, privilege)
    owned = {**(previous or {}).get("files", {}), **(previous or {}).get("links", {})}
    recorded_links = (previous or {}).get("links", {})
    conflicts = []
    for name in sorted({*files, *links, *owned}):
        state = _current(directory / name)
        if state is None:
            continue
        if name in links and state[0] == "other":
            # A folder that holds only files setup wrote gives way to the link.
            inside = [path for path in (directory / name).rglob("*") if not path.is_dir()]
            if inside and {str(path.relative_to(directory)) for path in inside} <= owned.keys():
                continue
        if name not in owned:
            conflicts.append(f"{name} exists and was not written by setup")
        elif (name in recorded_links and state != ("link", recorded_links[name])) or (
            name not in recorded_links and state != ("file", owned[name])
        ):
            conflicts.append(f"{name} was edited since setup wrote it")
    # The directories setup writes into are checked before any write too.
    required = {str(RUNS)}
    for name in [*files, *links, *owned, str(PROJECT_RECORD)]:
        required.update(str(parent) for parent in Path(name).parents if parent != Path("."))
    for name in sorted(required):
        path = directory / name
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            conflicts.append(f"{name} exists and is not a directory")
    if conflicts:
        lines = [f"setup-project changed nothing in {directory}:", *conflicts]
        command, arguments = server_entry(root, directory, device)
        lines.append(
            "Restore or move those files and run it again, or add the entries by hand; "
            f"the MCP server entry is: {json.dumps({'command': command, 'args': arguments})}"
        )
        raise ValueError("\n".join(lines))
    for name in sorted(owned.keys() - files.keys() - links.keys()):
        (directory / name).unlink(missing_ok=True)
        for parent in list(Path(name).parents)[:-1]:
            if not (directory / parent).is_dir() or any((directory / parent).iterdir()):
                break
            (directory / parent).rmdir()
    for name, content in files.items():
        _write(directory / name, content)
    for name, target in links.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        path.symlink_to(target)
    (directory / RUNS).mkdir(exist_ok=True)
    project = {
        "record_version": 1,
        "installation_version": installed["version"],
        "runtimes": list(runtimes),
        "device": device,
        "agent_command_privilege": privilege,
        "written_at": datetime.now(UTC),
        "files": {name: _digest(content) for name, content in files.items()},
        "links": links,
    }
    _write(record_path, tomli_w.dumps(project).encode())
    return {
        "directory": str(directory),
        "installation_version": installed["version"],
        "runtimes": list(runtimes),
        "device": device or "cpu",
        "agent_command_privilege": privilege,
        "next": next_steps(root, directory, runtimes, device, privilege),
    }


def next_steps(root: Path, directory: Path, runtimes, device: str, privilege: str) -> list[str]:
    """How to start the session that loads these files; setup starts no runtime."""
    lines = [
        "Start a fresh research session in this directory. A session already open here has "
        "not loaded these files and can still see CUDA: close it first."
    ]
    commands = ", ".join(f"entanglix {name}" for name in DECISION_COMMANDS)
    lines.append(
        f"Run the decision commands yourself: {commands}."
        if privilege == "none"
        else "The agent may run a decision command when you request it and approve that "
        f"exact command in the runtime prompt: {commands}."
    )
    for runtime in runtimes:
        if runtime == "other":
            command, arguments = server_entry(root, directory, device)
            blocked = ", ".join(f"entanglix {name}" for name in DECISION_COMMANDS)
            lines += [
                f'Other runtime: start it in {directory} with CUDA_VISIBLE_DEVICES="", supply '
                "AGENTS.md as its instructions, and add this MCP server entry to its "
                "configuration, or have its agent add it: "
                + json.dumps({"command": command, "args": arguments}),
                f"Configure it to {'block' if privilege == 'none' else 'ask before'} {blocked}, "
                "and keep its tool timeout above "
                f"{MAX_WAIT} seconds.",
            ]
        elif runtime == "cursor":
            lines += [
                f"Cursor: open {directory} as its folder and start a new agent chat. Trust the "
                "workspace, and enable the entanglix MCP server if Cursor shows it disabled, "
                "so it loads the server entry and the command hook.",
                "Cursor keeps tool approval in your own settings: allow the entanglix server's "
                "tools there, or approve each call. Setup does not hide CUDA from its session "
                "commands; by its conduct the agent sends GPU work through the runner.",
            ]
        else:
            lines.append(f"cd {directory} && {runtime}")
    if "claude" in runtimes or "codex" in runtimes:
        lines.append(
            "Accept the runtime's project trust prompt so it loads these settings. "
            "They hide CUDA from session commands; Entanglix jobs use the configured device."
        )
    if "claude" in runtimes:
        lines.append(
            "If Claude Code asks about the Entanglix MCP server, choose 'Use this MCP server'."
        )
    return lines
