"""Project setup: the conduct, shared links, fixed runtime templates, conflicts, and refresh."""

import hashlib
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import tomli_w

from entanglix import installation
from entanglix.project_setup import setup_project

REPOSITORY = Path(__file__).resolve().parents[1]
BLOCKED = [
    "Bash(entanglix investigation-decision:*)",
    "Bash(entanglix apply-device-update:*)",
    "Bash(entanglix promote:*)",
]


def shared(root: Path) -> dict:
    """The links every project on an installation has."""
    return {
        ".agents/skills": str(root / "skills"),
        "reference/operations": str(root / "docs/operations"),
        "reference/examples": str(root / "examples"),
    }


def installed(root: Path, version="0.1.0", components=("base",)) -> Path:
    """An installed version with the shipped guidance and its records."""
    for name in ("skills", "docs/operations", "examples/two-level"):
        shutil.copytree(REPOSITORY / name, root / name)
    shutil.copyfile(REPOSITORY / "docs/research-agent.md", root / "docs/research-agent.md")
    (root / ".installation").mkdir()
    record = {"version": version, "uv": "/uv", "cache_dir": "/cache"}
    (root / ".installation/installation.toml").write_text(tomli_w.dumps(record))
    state = {"components": list(components), "runner_extras": ["differentiable"]}
    (root / ".installation/components.toml").write_text(tomli_w.dumps(state))
    return root


def project_record(directory: Path) -> dict:
    return tomllib.loads((directory / ".entanglix/project.toml").read_text())


@pytest.fixture(autouse=True)
def _no_state_override(monkeypatch):
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setattr(installation, "gpus", lambda: [])


def test_claude_and_codex_receive_the_conduct_links_and_their_configuration(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    result = setup_project(directory, runtimes=("codex", "claude"), root=root)
    conduct = (root / "docs/research-agent.md").read_bytes()
    assert (directory / "CLAUDE.md").read_bytes() == conduct
    assert (directory / "AGENTS.md").read_bytes() == conduct
    # The conduct names these paths; the files stay in the installation.
    for name, target in shared(root).items():
        assert (directory / name).readlink() == Path(target)
    for name in re.findall(r"`((?:\.agents|reference)/[^`]+\.md)`", conduct.decode()):
        assert (directory / name).is_file(), name
    arguments = [
        "-m",
        "entanglix.mcp",
        "--runs-root",
        str(directory / "research_runs"),
        "--device",
        "",
        "--max-wait",
        "3600",
    ]
    claude = json.loads((directory / ".mcp.json").read_text())["mcpServers"]["entanglix"]
    assert claude == {
        "command": str(root / ".venv/bin/python"),
        "args": arguments,
        "timeout": 3660000,
    }
    settings = json.loads((directory / ".claude/settings.json").read_text())
    assert settings == {
        "permissions": {
            "allow": ["mcp__entanglix__*"],
            "deny": BLOCKED,
            "additionalDirectories": list(shared(root).values()),
        },
        "env": {"CUDA_VISIBLE_DEVICES": ""},
    }
    config = tomllib.loads((directory / ".codex/config.toml").read_text())
    assert config["shell_environment_policy"]["set"] == {"CUDA_VISIBLE_DEVICES": ""}
    codex = config["mcp_servers"]
    assert codex["entanglix"]["args"] == arguments
    assert codex["entanglix"]["tool_timeout_sec"] == 3660
    # Both runtimes pre-approve the research tools.
    assert codex["entanglix"]["default_tools_approval_mode"] == "approve"
    rules = (directory / ".codex/rules/operator.rules").read_text()
    assert 'decision="forbidden"' in rules and '"apply-device-update"' in rules
    assert (directory / "research_runs").is_dir()
    record = project_record(directory)
    assert record["installation_version"] == "0.1.0"
    assert record["runtimes"] == ["claude", "codex"] and record["device"] == ""
    assert record["links"] == shared(root)
    assert f"cd {directory} && claude" in result["next"]
    assert f"cd {directory} && codex" in result["next"]
    assert (
        "Run the decision commands yourself: entanglix investigation-decision, "
        "entanglix apply-device-update, entanglix promote."
    ) in result["next"]
    assert any("close it first" in line for line in result["next"])
    assert any("choose 'Use this MCP server'" in line for line in result["next"])


def test_on_request_lets_the_runtime_ask_before_each_decision_command(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    result = setup_project(
        directory, runtimes=("claude", "codex"), privilege="on-request", root=root
    )
    settings = json.loads((directory / ".claude/settings.json").read_text())
    assert settings["permissions"]["ask"] == BLOCKED and "deny" not in settings["permissions"]
    assert settings["env"] == {"CUDA_VISIBLE_DEVICES": ""}
    assert 'decision="prompt"' in (directory / ".codex/rules/operator.rules").read_text()
    assert "approve that exact command in the runtime prompt" in "\n".join(result["next"])


@pytest.mark.parametrize("privilege, action", [("none", "block"), ("on-request", "ask before")])
def test_another_runtime_receives_the_shared_files_and_printed_entries(tmp_path, privilege, action):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    result = setup_project(directory, runtimes=("other",), privilege=privilege, root=root)
    assert (directory / "AGENTS.md").is_file()
    assert project_record(directory)["links"] == shared(root)
    for name in (".mcp.json", ".claude", ".codex", ".cursor"):
        assert not (directory / name).exists()
    printed = "\n".join(result["next"])
    assert str(root / ".venv/bin/python") in printed and "entanglix promote" in printed
    assert 'CUDA_VISIBLE_DEVICES=""' in printed and "or have its agent add it" in printed
    assert f"Configure it to {action}" in printed
    if privilege == "none":
        assert "Run the decision commands yourself: entanglix investigation-decision" in printed


@pytest.mark.parametrize("privilege, permission", [("none", "deny"), ("on-request", "ask")])
def test_cursor_receives_its_server_entry_and_a_command_hook(tmp_path, privilege, permission):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    result = setup_project(directory, runtimes=("cursor",), privilege=privilege, root=root)
    assert (directory / "AGENTS.md").read_bytes() == (root / "docs/research-agent.md").read_bytes()
    assert project_record(directory)["links"] == shared(root)
    entry = json.loads((directory / ".cursor/mcp.json").read_text())["mcpServers"]["entanglix"]
    assert entry["type"] == "stdio" and entry["command"] == str(root / ".venv/bin/python")
    assert entry["args"][:3] == ["-m", "entanglix.mcp", "--runs-root"]
    hooks = json.loads((directory / ".cursor/hooks.json").read_text())
    [hook] = hooks["hooks"]["beforeShellExecution"]
    assert hooks["version"] == 1 and hook["failClosed"] is True
    for command in (
        "entanglix investigation-decision start research_runs/i1",
        "cd project && entanglix  apply-device-update p1",
        "~/.local/bin/entanglix promote s1",
    ):
        assert re.search(hook["matcher"], command)
    assert not re.search(hook["matcher"], "entanglix simulate system.toml protocol.toml")
    # The hook's command prints its answer as JSON, after shell quoting.
    answered = subprocess.run(
        ["sh", "-c", hook["command"]], input="{}", capture_output=True, text=True, check=True
    )
    answer = json.loads(answered.stdout)
    assert answer["permission"] == permission and "Human action" in answer["agent_message"]
    for name in (".mcp.json", ".claude", ".codex"):
        assert not (directory / name).exists()
    printed = "\n".join(result["next"])
    assert f"Cursor: open {directory} as its folder" in printed
    assert "Cursor keeps tool approval in your own settings" in printed
    assert "Setup does not hide CUDA from its session commands" in printed


def test_a_file_setup_did_not_write_stops_it_before_any_write(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    directory.mkdir()
    (directory / ".mcp.json").write_text('{"mcpServers": {}}\n')
    with pytest.raises(
        ValueError, match=r"\.mcp\.json exists and was not written by setup"
    ) as raised:
        setup_project(directory, runtimes=("claude",), root=root)
    assert "the MCP server entry is" in str(raised.value)
    assert sorted(path.name for path in directory.iterdir()) == [".mcp.json"]


@pytest.mark.parametrize("name", [".codex", "research_runs", ".entanglix", "reference", ".agents"])
def test_a_file_where_setup_needs_a_directory_stops_it_before_any_write(tmp_path, name):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    directory.mkdir()
    (directory / name).write_text("mine\n")
    with pytest.raises(ValueError, match=rf"{re.escape(name)} exists and is not a directory"):
        setup_project(directory, runtimes=("claude", "codex"), root=root)
    assert [path.name for path in directory.iterdir()] == [name]
    # Once the file is moved, the first setup succeeds: nothing is left to conflict.
    (directory / name).unlink()
    setup_project(directory, runtimes=("claude", "codex"), root=root)


def test_a_folder_where_setup_needs_a_link_stops_it_before_any_write(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    (directory / "reference/examples").mkdir(parents=True)
    with pytest.raises(ValueError, match="reference/examples exists and was not written by setup"):
        setup_project(directory, runtimes=("claude",), root=root)
    assert [path.name for path in directory.rglob("*")] == ["reference", "examples"]


def test_a_second_setup_needs_refresh(tmp_path):
    root = installed(tmp_path / "0.1.0")
    setup_project(tmp_path / "project", runtimes=("claude",), root=root)
    with pytest.raises(ValueError, match="already set up; refresh it with --refresh"):
        setup_project(tmp_path / "project", runtimes=("claude",), root=root)


def test_refresh_refuses_an_edited_file_and_changes_nothing(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    setup_project(directory, runtimes=("claude",), root=root)
    (directory / "CLAUDE.md").write_text("my own notes\n")
    before = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    newer = installed(tmp_path / "0.2.0", version="0.2.0")
    with pytest.raises(ValueError, match="CLAUDE.md was edited since setup wrote it"):
        setup_project(directory, refresh=True, root=newer)
    after = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    assert after == before and project_record(directory)["installation_version"] == "0.1.0"


def test_refresh_moves_the_project_to_the_newer_installation(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    setup_project(directory, runtimes=("claude", "codex"), root=root)
    # Emulate an unchanged 0.1.0 project, which held copies and whose templates lacked settings.
    previous = project_record(directory)
    for name in previous["links"]:
        (directory / name).unlink()
    (directory / ".agents/skills").symlink_to("../skills")
    previous["links"] = {".agents/skills": "../skills"}
    for source, name in (("skills", "skills"), ("docs/operations", "reference/operations")):
        shutil.copytree(root / source, directory / name)
        for path in (directory / name).rglob("*.md"):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            previous["files"][str(path.relative_to(directory))] = digest
    for name in (".claude/settings.json", ".codex/config.toml"):
        path = directory / name
        if name.endswith(".json"):
            content = json.loads(path.read_text())
            del content["env"]
            del content["permissions"]["allow"]
            path.write_text(json.dumps(content) + "\n")
        else:
            content = tomllib.loads(path.read_text())
            del content["shell_environment_policy"]
            path.write_text(tomli_w.dumps(content))
        previous["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (directory / ".entanglix/project.toml").write_text(tomli_w.dumps(previous))
    (directory / "notes.md").write_text("mine\n")
    newer = installed(tmp_path / "0.2.0", version="0.2.0")
    # The user's own folder or link among the copies stops the refresh before any change.
    mine = directory / "reference/operations/mine"
    for add, remove in ((mine.mkdir, mine.rmdir), (lambda: mine.symlink_to(root), mine.unlink)):
        add()
        before = sorted(directory.rglob("*"))
        with pytest.raises(ValueError, match="reference/operations exists"):
            setup_project(directory, refresh=True, root=newer)
        assert sorted(directory.rglob("*")) == before
        remove()
    (directory / ".mcp.json").unlink()  # A missing file is restored, not a conflict.
    setup_project(directory, refresh=True, root=newer)
    record = project_record(directory)
    assert record["installation_version"] == "0.2.0" and record["runtimes"] == ["claude", "codex"]
    assert record["links"] == shared(newer) and not (directory / "skills").exists()
    for name, target in shared(newer).items():
        assert (directory / name).readlink() == Path(target)
    # Only the project's copies are removed, never the installation's files.
    assert (root / "skills/simulate/SKILL.md").is_file()
    entry = json.loads((directory / ".mcp.json").read_text())["mcpServers"]["entanglix"]
    assert entry["command"] == str(newer / ".venv/bin/python")
    settings = json.loads((directory / ".claude/settings.json").read_text())
    assert settings["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert settings["permissions"]["allow"] == ["mcp__entanglix__*"]
    config = tomllib.loads((directory / ".codex/config.toml").read_text())
    assert config["shell_environment_policy"]["set"]["CUDA_VISIBLE_DEVICES"] == ""
    assert (directory / "notes.md").read_text() == "mine\n"


def test_refresh_can_change_the_runtimes(tmp_path):
    root = installed(tmp_path / "0.1.0")
    directory = tmp_path / "project"
    setup_project(directory, runtimes=("claude", "codex"), root=root)
    setup_project(directory, runtimes=("claude",), refresh=True, root=root)
    record = project_record(directory)
    assert record["runtimes"] == ["claude"] and record["links"] == shared(root)
    for name in (
        "AGENTS.md",
        ".codex/config.toml",
        ".codex/rules/operator.rules",
    ):
        assert not (directory / name).exists()
    assert (directory / "CLAUDE.md").is_file() and (directory / ".mcp.json").is_file()
    setup_project(directory, runtimes=("codex", "claude"), refresh=True, root=root)
    assert project_record(directory)["runtimes"] == ["claude", "codex"]


def test_auto_device_computes_on_a_gpu_only_with_the_gpu_component(tmp_path, monkeypatch):
    one = [{"uuid": "GPU-aaaa", "name": "Display"}]
    monkeypatch.setattr(installation, "gpus", lambda: one)
    base = installed(tmp_path / "base")
    setup_project(tmp_path / "base-project", runtimes=("claude",), root=base)
    assert project_record(tmp_path / "base-project")["device"] == ""
    gpu = installed(tmp_path / "gpu", components=("base", "gpu"))
    setup_project(tmp_path / "gpu-project", runtimes=("claude",), root=gpu)
    assert project_record(tmp_path / "gpu-project")["device"] == "GPU-aaaa"
    setup_project(tmp_path / "cpu-project", runtimes=("claude",), device="cpu", root=gpu)
    assert project_record(tmp_path / "cpu-project")["device"] == ""
    monkeypatch.setattr(installation, "gpus", lambda: [*one, {"uuid": "GPU-bbbb", "name": "B"}])
    with pytest.raises(ValueError, match="several GPUs found; choose one with --device UUID"):
        setup_project(tmp_path / "two-project", runtimes=("claude",), root=gpu)
    assert not (tmp_path / "two-project").exists()


def test_a_custom_state_directory_reaches_the_server_entry(tmp_path, monkeypatch):
    root = installed(tmp_path / "0.1.0")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    setup_project(tmp_path / "project", runtimes=("claude",), root=root)
    entry = json.loads((tmp_path / "project/.mcp.json").read_text())["mcpServers"]["entanglix"]
    position = entry["args"].index("--state-directory")
    assert entry["args"][position + 1] == str(tmp_path / "state")


def test_setup_requires_an_installation_and_a_runtime(tmp_path):
    with pytest.raises(ValueError, match="prepares projects for an installed Entanglix"):
        setup_project(tmp_path / "project", runtimes=("claude",), root=tmp_path)
    root = installed(tmp_path / "0.1.0")
    with pytest.raises(ValueError, match="--runtime names at least one"):
        setup_project(tmp_path / "project", root=root)
    with pytest.raises(ValueError, match="unknown runtimes"):
        setup_project(tmp_path / "project", runtimes=("gemini",), root=root)
