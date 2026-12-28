"""Installed versions: recorded tools and extras, environment locks, components and removal."""

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
import zipfile
from pathlib import Path

import pytest
import tomli_w

from entanglix import installation
from entanglix.cli import main
from entanglix.engines.selection import EngineSelectionError, select_engine
from entanglix.runner import _cpu_job_context, acquire_gpu, list_capabilities
from entanglix.solvers import piccolo

REPOSITORY = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())["project"]["version"]
GPU = [{"uuid": "GPU-1", "name": "Test", "driver": "595.112.07", "capability": "12.0"}]
HOSTILE = {
    "UV": "/elsewhere/uv",
    "UV_NO_SYNC": "1",
    "UV_FROZEN": "1",
    "UV_PROJECT_ENVIRONMENT": "/elsewhere/env",
    "UV_CACHE_DIR": "/elsewhere/cache",
    "UV_PYTHON": "/elsewhere/python",
    "VIRTUAL_ENV": "/elsewhere/venv",
    "PYTHONPATH": "/elsewhere/lib",
    "PYTHONHOME": "/elsewhere",
}


def fake_installation(root: Path, version="0.1.0", components=("base",), cache=None) -> Path:
    """An installed version's records, without its environments."""
    (root / ".installation").mkdir(parents=True)
    for name in ("pyproject.toml", ".python-version"):
        (root / name).write_bytes((REPOSITORY / name).read_bytes())
    extras = sorted({extra for name in components for extra in installation.COMPONENT_EXTRAS[name]})
    record = {
        "record_version": 1,
        "version": version,
        "uv": str(root / ".installation/bin/uv"),
        "cache_dir": str(cache or root.parent / "uv-cache"),
    }
    (root / ".installation/installation.toml").write_text(tomli_w.dumps(record))
    state = {"components": sorted(components), "runner_extras": extras}
    (root / ".installation/components.toml").write_text(tomli_w.dumps(state))
    return root


def holder(path: Path, mode="shared"):
    """A child process holding a lock, as an idle server or a surviving job does."""
    flag = "fcntl.LOCK_SH" if mode == "shared" else "fcntl.LOCK_EX"
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import fcntl, os, sys, time; d = os.open({str(path)!r}, os.O_CREAT | os.O_RDWR); "
            f"fcntl.flock(d, {flag}); print('held', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout.readline().strip() == "held"
    return child


def test_uv_environment_removes_redirecting_variables_and_keeps_network(tmp_path):
    root = fake_installation(tmp_path / "0.1.0")
    environment = installation.uv_environment(
        {**HOSTILE, "UV_NATIVE_TLS": "1", "HTTPS_PROXY": "http://proxy", "HOME": "/home/u"},
        root,
    )
    assert not HOSTILE.keys() - {"UV_CACHE_DIR"} & environment.keys()
    assert environment["UV_CACHE_DIR"] == str(tmp_path / "uv-cache")
    assert environment["UV_PYTHON_INSTALL_DIR"] == str(root / ".installation/python")
    assert environment["UV_NATIVE_TLS"] == "1" and environment["HTTPS_PROXY"] == "http://proxy"


def test_installation_jobs_use_recorded_uv_extras_and_options(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.delenv("ENTANGLIX_RUNNER_EXTRAS", raising=False)
    for name, value in HOSTILE.items():
        monkeypatch.setenv(name, value)
    command, environment, extras = _cpu_job_context(root, "entanglix._script_job")
    assert command[0] == str(root / ".installation/bin/uv")
    assert {"--no-config", "--no-dev", "--managed-python"} <= set(command)
    pin = (REPOSITORY / ".python-version").read_text().strip()
    assert command[command.index("--python") + 1] == pin
    assert extras == ["differentiable"] and command[command.index("--extra") + 1] == extras[0]
    assert environment["UV_PROJECT_ENVIRONMENT"] == str(root / ".venv-runner")
    assert environment["UV_CACHE_DIR"] == str(tmp_path / "uv-cache")
    for name in ("UV", "UV_NO_SYNC", "UV_FROZEN", "UV_PYTHON", "VIRTUAL_ENV", "PYTHONPATH"):
        assert name not in environment
    profile = tomllib.loads((root / ".venv-runner-extras.toml").read_text())
    assert profile["extras"] == ["differentiable"]


def test_an_explicit_extras_setting_overrides_the_recorded_set(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.setenv("ENTANGLIX_RUNNER_EXTRAS", "")
    assert _cpu_job_context(root, "entanglix._script_job")[2] == []


def test_a_checkout_keeps_its_own_uv_and_options(runner_repository):
    command, environment, _ = _cpu_job_context(runner_repository, "entanglix._script_job")
    assert "--no-config" not in command and "--managed-python" not in command
    assert environment["UV_PROJECT_ENVIRONMENT"] == str(runner_repository / ".venv-runner")


def test_launches_and_component_changes_exclude_each_other(tmp_path):
    root = fake_installation(tmp_path / "0.1.0")
    with installation.environment_lease(root):
        with installation.environment_lease(root):
            pass  # Launches share the environment.
        with pytest.raises(ValueError, match="a launch or job is using the job environment"):
            installation.environment_lease(root, exclusive=True)
    with installation.environment_lease(root, exclusive=True):
        with pytest.raises(ValueError, match="components or plugins are being changed"):
            installation.environment_lease(root)


def test_an_inherited_lease_outlives_its_runner(tmp_path):
    root = fake_installation(tmp_path / "0.1.0")
    lease = installation.environment_lease(root)
    job = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], pass_fds=(lease.fileno(),)
    )
    lease.close()
    try:
        with pytest.raises(ValueError, match="a launch or job is using"):
            installation.environment_lease(root, exclusive=True)
    finally:
        job.kill()
        job.wait()
    installation.environment_lease(root, exclusive=True).close()


def test_a_component_change_is_refused_during_a_launch(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.setattr(installation, "gpus", lambda: GPU)
    with installation.environment_lease(root):
        for name in ("gpu", "piccolo"):
            with pytest.raises(ValueError, match="a launch or job is using"):
                installation.add_component(name, root)
    assert not (root / ".installation/incomplete.toml").exists()
    assert installation.components(root)["components"] == ["base"]


def test_a_failed_change_leaves_a_mark_that_refuses_launches(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.setattr(installation, "gpus", lambda: GPU)

    def fail(*_):
        raise ValueError("synchronizing the job environment failed")

    monkeypatch.setattr(installation, "_sync_runner", fail)
    with pytest.raises(ValueError, match="synchronizing"):
        installation.add_component("gpu", root)
    assert installation.components(root)["components"] == ["base"]
    with pytest.raises(ValueError, match="rerun `entanglix components add gpu`"):
        installation.environment_lease(root)
    synced = []
    monkeypatch.setattr(installation, "_sync_runner", lambda _, extras, *__: synced.append(extras))
    monkeypatch.setattr(installation, "_gpu_check", lambda *_: [])
    assert installation.add_component("gpu", root)["status"] == "added"
    expected = ["cuquantum", "differentiable", "differentiable-cuda"]
    assert synced == [expected]
    assert installation.components(root) == {
        "components": ["base", "gpu"],
        "runner_extras": expected,
    }
    assert tomllib.loads((root / ".venv-runner-extras.toml").read_text())["extras"] == expected
    installation.environment_lease(root).close()
    assert installation.add_component("gpu", root)["status"] == "already added"


def test_only_rerunning_a_failed_change_clears_its_mark(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0", components=("base", "gpu"))
    monkeypatch.setattr(installation, "gpus", lambda: GPU)
    synced = []
    monkeypatch.setattr(installation, "_sync_runner", lambda _, extras, *__: synced.append(extras))
    monkeypatch.setattr(installation, "_gpu_check", lambda *_: [])
    monkeypatch.setattr(installation, "_install_julia", lambda *_: "/julia")
    # The change failed after recording the component, before clearing its mark.
    mark = root / ".installation/incomplete.toml"
    mark.write_text(tomli_w.dumps({"component": "gpu"}))
    with pytest.raises(
        ValueError, match="failed change to gpu; rerun `entanglix components add gpu`"
    ):
        installation.add_component("piccolo", root)
    assert mark.exists() and "julia" not in installation.components(root)
    assert installation.add_component("gpu", root)["status"] == "added"
    assert synced and not mark.exists()
    installation.environment_lease(root).close()


def test_a_change_reads_the_components_under_its_lock(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.setattr(installation, "gpus", lambda: GPU)
    monkeypatch.setattr(installation, "_sync_runner", lambda *_: None)
    monkeypatch.setattr(installation, "_gpu_check", lambda *_: [])
    monkeypatch.setattr(installation, "_install_julia", lambda *_: "/julia")
    lease = installation.environment_lease
    finished = []

    def another_change_finishes_first(root, *, exclusive=False):
        if exclusive and not finished:
            finished.append("gpu")
            assert installation.add_component("gpu", root)["status"] == "added"
        return lease(root, exclusive=exclusive)

    monkeypatch.setattr(installation, "environment_lease", another_change_finishes_first)
    installation.add_component("piccolo", root)
    assert finished == ["gpu"]
    state = installation.components(root)
    assert state["components"] == ["base", "gpu", "piccolo"] and state["julia"] == "/julia"
    assert state["runner_extras"] == ["cuquantum", "differentiable", "differentiable-cuda"]


def test_the_gpu_check_holds_the_environment_and_each_free_device(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    devices = [{**GPU[0], "uuid": "GPU-free"}, {**GPU[0], "uuid": "GPU-busy"}]
    monkeypatch.setattr(installation, "gpus", lambda: devices)
    monkeypatch.setattr(installation, "_sync_runner", lambda *_: None)
    monkeypatch.setattr(installation.slurm, "refuse_queued_jobs", lambda: None)
    checked = []

    def check(command, **options):
        device = command[-1]
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == device and len(options["pass_fds"]) == 2
        with pytest.raises(ValueError, match="components or plugins are being changed"):
            installation.environment_lease(root)
        with pytest.raises(ValueError, match="still owned"):
            acquire_gpu(device)
        checked.append(device)
        return subprocess.CompletedProcess(command, 0, "", "")

    owner = tmp_path / "state/entanglix/gpu/GPU-busy.lock"
    owner.parent.mkdir(parents=True)
    busy = holder(owner, mode="exclusive")
    try:
        monkeypatch.setattr(installation.subprocess, "run", check)
        result = installation.add_component("gpu", root)
    finally:
        busy.kill()
        busy.wait()
    assert checked == ["GPU-free"]
    free, unchecked = result["gpu_check"]
    assert free == {"device": "GPU-free", "status": "passed"}
    assert unchecked["status"] == "not checked" and "still owned" in unchecked["detail"]


def test_the_gpu_component_needs_a_supported_driver_and_gpu(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    query = tmp_path / "bin/nvidia-smi"
    query.parent.mkdir()
    monkeypatch.setenv("PATH", str(query.parent))
    with pytest.raises(ValueError, match="needs NVIDIA driver 580 or newer .none found"):
        installation.add_component("gpu", root)
    query.write_text("#!/bin/sh\necho 'GPU-1, 575.57.08, 12.0, Test'\n")
    query.chmod(0o755)
    with pytest.raises(ValueError, match="needs NVIDIA driver 580 or newer .found 575.57.08"):
        installation.add_component("gpu", root)
    assert "580 or newer" in installation.status(root)["can_add"]["gpu"]
    query.write_text("#!/bin/sh\necho 'GPU-1, 580.95.05, 7.0, Volta'\n")
    with pytest.raises(ValueError, match="needs a Turing or newer GPU .found Volta"):
        installation.add_component("gpu", root)
    # One supported GPU is enough.
    assert installation.gpu_obstacle([*installation.gpus(), *GPU]) == ""
    assert installation.components(root)["components"] == ["base"]


def test_refusal_hints_name_the_fix(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    assert installation.missing_hint("cudensitymat", tmp_path) == (
        "; install the cuquantum runner extra"
    )
    monkeypatch.setattr(installation, "gpus", lambda: [])
    assert "needs NVIDIA driver 580 or newer (none found)" in installation.missing_hint(
        "cudensitymat", root
    )
    monkeypatch.setattr(installation, "gpus", lambda: GPU)
    assert "`entanglix components add gpu`" in installation.missing_hint("dynamiqs-cuda", root)
    assert "`entanglix components add piccolo`" in installation.missing_hint("piccolo", root)
    assert installation.missing_hint("dynamiqs", root) == ""
    assert installation.missing_hint("qutip-cpu", root) == ""


def test_a_missing_built_in_engine_is_refused_with_its_remedy():
    from entanglix.models import load_system

    system = load_system(REPOSITORY / "examples/two-level/system.toml")
    with pytest.raises(EngineSelectionError, match="not installed; install the cuquantum"):
        select_engine(system, available_engines={"qutip-cpu"}, device="cuda")


def test_piccolo_resolves_julia_once_for_validation_and_the_solve(tmp_path, monkeypatch):
    calls = tmp_path / "calls"
    first, second = tmp_path / "julia-first", tmp_path / "julia-second"
    for script in (first, second):
        script.write_text(
            "#!/bin/sh\n"
            f'echo "$0 $*" >> {calls}\n'
            '[ "$2" = --version ] && echo "julia version 1.13.0" && exit 0\n'
            "exit 3\n"
        )
        script.chmod(0o755)
    monkeypatch.setattr(piccolo, "validate_problem", lambda *_: None)
    monkeypatch.setattr(installation, "julia", lambda: (str(first), dict(os.environ)))
    backend = piccolo.PiccoloBackend()
    runtime = backend.validate({}, {})
    assert runtime["julia_executable"] == str(first)
    assert runtime["julia_version"] == "julia version 1.13.0"
    # A later lookup would find another Julia; the solve keeps the validated one.
    monkeypatch.setattr(installation, "julia", lambda: (str(second), dict(os.environ)))
    run = tmp_path / "run"
    (run / "spec").mkdir(parents=True)
    (run / "artifacts").mkdir()
    with pytest.raises(ValueError, match="Piccolo exited with code 3"):
        backend.solve(run / "spec/problem.toml", {})
    assert [line.split()[0] for line in calls.read_text().splitlines()] == [str(first)] * 2


def test_julia_belongs_to_the_installation(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    with pytest.raises(ValueError, match="Piccolo is not added; add it with `entanglix"):
        installation.julia(root)
    executable = root / ".installation/julia-1.13.0/bin/julia"
    state = installation.components(root) | {"julia": str(executable)}
    (root / ".installation/components.toml").write_text(tomli_w.dumps(state))
    monkeypatch.setenv("JULIA_PROJECT", "/elsewhere")
    monkeypatch.setenv("JULIA_DEPOT_PATH", "/elsewhere/depot")
    monkeypatch.setenv("JULIA_PKG_SERVER", "https://pkg.example")
    found, environment = installation.julia(root)
    assert found == str(executable)
    assert "JULIA_PROJECT" not in environment
    assert environment["JULIA_PKG_SERVER"] == "https://pkg.example"
    depots = environment["JULIA_DEPOT_PATH"].split(os.pathsep)
    assert depots[0] == str(root / ".installation/julia-depot")
    assert all(depot.startswith(str(root)) for depot in depots)


def test_piccolo_julia_is_refused_where_none_is_pinned(tmp_path, monkeypatch):
    assert ("Darwin", "aarch64") in installation.JULIA
    monkeypatch.setattr(installation.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(installation.platform, "machine", lambda: "x86_64")
    with pytest.raises(ValueError, match="macOS on Apple Silicon, not Darwin on x86_64"):
        installation._install_julia(tmp_path, None)


def test_capabilities_report_solvers_and_the_installation(tmp_path):
    root = fake_installation(tmp_path / "0.1.0")
    capabilities = list_capabilities(root)
    assert capabilities["installation"] == {"version": "0.1.0", "components": ["base"]}
    assert capabilities["solvers"]["grape"]["available"] is False
    piccolo_state = capabilities["solvers"]["piccolo"]
    assert piccolo_state["available"] is False
    assert "components add piccolo" in piccolo_state["reason"]


def test_removal_waits_for_servers_processes_launches_and_jobs(tmp_path):
    older = fake_installation(tmp_path / "0.1.0")
    current = fake_installation(tmp_path / "0.2.0", version="0.2.0")
    server = holder(older / ".installation/use.lock")
    try:
        with pytest.raises(ValueError, match="in use by an MCP server"):
            installation.remove_version("0.1.0", current)
        # An idle server does not block a component change.
        installation.environment_lease(older, exclusive=True).close()
    finally:
        server.kill()
        server.wait()
    job = holder(older / ".installation/environment.lock")
    try:
        with pytest.raises(ValueError, match="in use"):
            installation.remove_version("0.1.0", current)
    finally:
        job.kill()
        job.wait()
    assert installation.remove_version("0.1.0", current)["removed"] == "0.1.0"
    # The data lock stays while versions remain.
    assert sorted(path.name for path in tmp_path.iterdir()) == [".lock", "0.2.0"]
    for version in ("0.1.0", "../0.2.0", ".hidden"):
        with pytest.raises(ValueError, match="not an installed version|is not installed"):
            installation.remove_version(version, current)


def test_the_use_lock_refuses_a_version_being_removed(tmp_path):
    root = fake_installation(tmp_path / "0.1.0")
    remover = holder(root / ".installation/use.lock", mode="exclusive")
    try:
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; from entanglix import installation; "
                "installation.hold_use_lock(Path(sys.argv[1]))",
                str(root),
            ],
            capture_output=True,
            text=True,
        )
    finally:
        remover.kill()
        remover.wait()
    assert "Entanglix 0.1.0 is being removed" in check.stderr


def test_installs_and_removals_run_one_at_a_time(tmp_path):
    data = tmp_path / "data/entanglix"
    current = fake_installation(data / "0.1.0", cache=data / "cache")
    other = holder(data / ".lock", mode="exclusive")
    try:
        with pytest.raises(ValueError, match="an Entanglix install or removal is running"):
            installation.remove_version("0.1.0", current)
        environment = {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path / "home"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "ENTANGLIX_INSTALL_REPOSITORY": str(tmp_path / "absent"),
        }
        installing = subprocess.run(
            ["bash", str(REPOSITORY / "install.sh")],
            env=environment,
            capture_output=True,
            text=True,
        )
    finally:
        other.kill()
        other.wait()
    assert installing.returncode == 1
    assert "another Entanglix install or removal is running" in installing.stderr
    assert current.exists() and sorted(path.name for path in data.iterdir()) == [".lock", "0.1.0"]


def test_only_the_last_removal_deletes_the_cache_and_launcher(tmp_path):
    data = tmp_path / "data"
    cache = data / "cache"
    fake_installation(data / "0.1.0", cache=cache)
    current = fake_installation(data / "0.2.0", version="0.2.0", cache=cache)
    (cache / "archive-v0").mkdir(parents=True)
    # A failed install leaves an incomplete version or an interrupted clone.
    (data / "0.3.0/.git").mkdir(parents=True)
    (data / "0.4.0.partial").mkdir()
    bin_directory = tmp_path / "bin"
    launcher = installation.write_launcher(bin_directory, data)
    kept = installation.remove_version("0.1.0", current, bin_directory)
    assert (
        kept["note"]
        == f"Entanglix's uv cache {cache} stays; {data} still holds 0.2.0, 0.3.0, 0.4.0.partial"
    )
    for name in ("0.3.0/.git", "0.3.0", "0.4.0.partial"):
        (data / name).rmdir()
    assert installation.remove_version("0.2.0", current, bin_directory) == {
        "removed": "0.2.0",
        "note": f"the last version is removed; deleted {cache} and {launcher}",
    }
    # The data lock stays; an installer may hold it open.
    assert sorted(path.name for path in data.iterdir()) == [".lock"] and not launcher.exists()


def test_the_last_removal_keeps_paths_entanglix_does_not_own(tmp_path):
    data = tmp_path / "data"
    users_cache = tmp_path / "home/.cache/uv"
    (users_cache / "archive-v0").mkdir(parents=True)
    current = fake_installation(data / "0.1.0", cache=users_cache)
    (data / "cache").mkdir()
    for name, written in (("bin", "#!/bin/sh\necho mine\n"), ("other", None)):
        if written is None:
            installation.write_launcher(tmp_path / name, tmp_path / "elsewhere")
        else:
            (tmp_path / name).mkdir()
            (tmp_path / name / "entanglix").write_text(written)
    note = installation.remove_version("0.1.0", current, tmp_path / "bin")["note"]
    assert note == (
        "the last version is removed; its packages stay in "
        f"{users_cache}, which Entanglix does not own"
    )
    # The empty cache directory stays too: only the cache the record names is deleted.
    assert users_cache.exists() and (data / "cache").exists()
    assert (tmp_path / "bin/entanglix").read_text() == "#!/bin/sh\necho mine\n"
    current = fake_installation(data / "0.1.0", cache=data / "cache")
    installation.remove_version("0.1.0", current, tmp_path / "other")
    assert (tmp_path / "other/entanglix").exists()


def plugin_project(directory: Path, name="My_Plugin", engines=True) -> Path:
    project = {"name": name, "version": "0.1.0"}
    if engines:
        project["entry-points"] = {"entanglix.integrators": {"my-engine": "my_plugin:Engine"}}
    directory.mkdir(parents=True)
    (directory / "pyproject.toml").write_text(tomli_w.dumps({"project": project}))
    return directory


def plugin_wheel(path: Path, requires=()) -> Path:
    with zipfile.ZipFile(path, "w") as wheel:
        info = "my_plugin-0.2.0.dist-info"
        wheel.writestr(
            f"{info}/METADATA",
            "Metadata-Version: 2.1\nName: My_Plugin\nVersion: 0.2.0\n"
            + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires),
        )
        wheel.writestr(
            f"{info}/entry_points.txt", "[entanglix.solvers]\nmine = my_plugin:Backend\n"
        )
    return path


def test_plugins_install_by_name_with_the_installation_uv(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    for name, value in HOSTILE.items():
        monkeypatch.setenv(name, value)
    calls = []
    monkeypatch.setattr(installation, "_run", lambda command, env, *_: calls.append((command, env)))
    project = plugin_project(tmp_path / "plugin")
    wheel = plugin_wheel(tmp_path / "my_plugin-0.2.0-py3-none-any.whl")
    for source in (project, wheel):
        assert installation.add_plugin(source, root) == {
            "plugin": "my-plugin",
            "status": "installed",
        }
    python = str(root / ".venv-runner/bin/python")
    for (command, environment), source in zip(calls, (project, wheel), strict=True):
        assert command == [
            str(root / ".installation/bin/uv"),
            "pip",
            "install",
            "--quiet",
            "--no-config",
            "--python",
            python,
            "--reinstall-package",
            "my-plugin",
            str(source),
        ]
        assert environment["UV_CACHE_DIR"] == str(tmp_path / "uv-cache")
        assert "UV_PROJECT_ENVIRONMENT" not in environment and "VIRTUAL_ENV" not in environment


def test_plugins_add_reinstalls_the_dependencies_declared_as_local_folders(tmp_path, monkeypatch):
    root = fake_installation(tmp_path / "0.1.0")
    calls = []
    monkeypatch.setattr(installation, "_run", lambda command, *_: calls.append(command))
    for folder in ("by-url", "By_Source", "by marker", "by-list", "transitive"):
        (tmp_path / folder).mkdir()
    (tmp_path / "library.whl").touch()
    requires = [
        f"by-url @ file://{tmp_path / 'by-url'}",
        # uv applies the marker; an inapplicable one leaves the option without effect.
        f"By.Marker[extra] @ {(tmp_path / 'by marker').as_uri()} ; python_version < '3'",
        f"a-wheel @ file://{tmp_path / 'library.whl'}",
        f"absent @ file://{tmp_path / 'absent'}",
        "remote @ https://example.invalid/remote-1.0-py3-none-any.whl",
        "numpy>=2",
    ]
    project = plugin_project(tmp_path / "plugin")
    document = tomllib.loads((project / "pyproject.toml").read_text())
    document["project"]["dependencies"] = [
        *requires,
        "by-source",
        "by-list>=1",
        "absent-source",
        "from-git",
    ]
    document["tool"] = {
        "uv": {
            "sources": {
                "By_Source": {"path": "../By_Source"},
                "by-list": [
                    {"git": "https://example.invalid/by-list", "marker": "sys_platform == 'win32'"},
                    {"path": "../by-list", "marker": "sys_platform != 'win32'"},
                ],
                # Not a direct requirement: a dependency of a dependency is left alone.
                "transitive": {"path": "../transitive"},
                "absent-source": {"path": "../absent"},
                "from-git": {"git": "https://example.invalid/from-git"},
            }
        }
    }
    (project / "pyproject.toml").write_text(tomli_w.dumps(document))
    wheel = plugin_wheel(tmp_path / "my_plugin-0.2.0-py3-none-any.whl", requires)
    for source, folders in (
        (project, ["by-list", "by-marker", "by-source", "by-url"]),
        (wheel, ["by-marker", "by-url"]),
    ):
        installation.add_plugin(source, root)
        command = calls.pop()
        reinstalled = [
            command[index + 1]
            for index, part in enumerate(command)
            if part == "--reinstall-package"
        ]
        assert reinstalled == ["my-plugin", *folders]
        assert command[-1] == str(source)


def test_plugin_changes_are_refused_while_the_environment_is_used_or_incomplete(
    tmp_path, monkeypatch
):
    root = fake_installation(tmp_path / "0.1.0")
    monkeypatch.setattr(installation, "_run", lambda *_: pytest.fail("uv ran"))
    project = plugin_project(tmp_path / "plugin")
    with installation.environment_lease(root):
        with pytest.raises(ValueError, match="a launch or job is using the job environment"):
            installation.add_plugin(project, root)
        with pytest.raises(ValueError, match="a launch or job is using the job environment"):
            installation.remove_plugin("my-plugin", root)
    (root / ".installation/incomplete.toml").write_text('component = "gpu"\n')
    with pytest.raises(ValueError, match="rerun `entanglix components add gpu`"):
        installation.add_plugin(project, root)
    (root / ".installation/incomplete.toml").unlink()
    (tmp_path / "broken.whl").write_bytes(b"not a zip")
    for source, message in (
        (tmp_path, "needs a pyproject.toml"),
        (plugin_project(tmp_path / "self", name="entanglix"), "Entanglix itself is not a plugin"),
        (plugin_project(tmp_path / "library", engines=False), "registers no entanglix"),
        (tmp_path / "broken.whl", "is not a wheel"),
        (tmp_path / "plugin.tar.gz", "is neither"),
    ):
        with pytest.raises(ValueError, match=message):
            installation.add_plugin(source, root)
    with pytest.raises(ValueError, match="numpy is not an installed plugin; installed: none"):
        installation.remove_plugin("numpy", root)


@pytest.mark.parametrize("change", ["add", "remove"])
def test_a_plugin_change_keeps_launches_out_after_its_command_dies(tmp_path, change):
    root = fake_installation(tmp_path / "0.1.0")
    info = root / ".venv-runner/lib/python3.13/site-packages/my_plugin-0.1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: my-plugin\nVersion: 0.1.0\n")
    (info / "entry_points.txt").write_text("[entanglix.integrators]\nmine = my_plugin:Engine\n")
    # A uv that reports its process and keeps working.
    started = tmp_path / "uv.pid"
    uv = root / ".installation/bin/uv"
    uv.parent.mkdir()
    uv.write_text(
        f"#!/bin/sh\necho $$ > {started}.new && mv {started}.new {started}\nexec sleep 60\n"
    )
    uv.chmod(0o755)
    call = (
        f"installation.add_plugin(Path({str(plugin_project(tmp_path / 'plugin'))!r}), root)"
        if change == "add"
        else "installation.remove_plugin('my-plugin', root)"
    )
    command = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"from pathlib import Path; from entanglix import installation; "
            f"root = Path({str(root)!r}); {call}",
        ]
    )
    deadline = time.monotonic() + 30
    while not started.exists():
        assert command.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    command.kill()
    command.wait()
    uv_process = int(started.read_text())
    try:
        with pytest.raises(ValueError, match="components or plugins are being changed"):
            installation.environment_lease(root)
    finally:
        os.kill(uv_process, signal.SIGKILL)
    # Its lease ends with the orphaned step.
    while True:
        try:
            installation.environment_lease(root).close()
            break
        except ValueError:
            assert time.monotonic() < deadline
            time.sleep(0.05)


def test_a_checkout_installs_plugins_with_uv(capsys):
    assert main(["plugins", "add", "."]) == 64
    assert "installs plugins with uv pip install" in capsys.readouterr().err


def launcher_world(tmp_path):
    data = tmp_path / "data"
    for version, complete in (("0.1.0", True), ("0.2.0", True), ("0.10.0", False)):
        root = data / version
        (root / ".venv/bin").mkdir(parents=True)
        program = root / ".venv/bin/entanglix"
        program.write_text(f'#!/bin/sh\necho "{version} $*"\n')
        program.chmod(0o755)
        if complete:
            fake_installation(root, version=version)
    launcher = installation.write_launcher(tmp_path / "bin", data)
    return data, launcher


def project(directory: Path, version: str) -> Path:
    (directory / ".entanglix").mkdir(parents=True)
    (directory / ".entanglix/project.toml").write_text(
        tomli_w.dumps({"installation_version": version})
    )
    return directory


def launch(launcher, *arguments, cwd):
    return subprocess.run(
        [str(launcher), *arguments], cwd=cwd, capture_output=True, text=True, check=False
    )


def test_the_launcher_runs_the_projects_version_else_the_newest(tmp_path):
    _, launcher = launcher_world(tmp_path)
    older = project(tmp_path / "older", "0.1.0")
    (older / "inputs").mkdir()
    assert launch(launcher, "read-run", "x", cwd=tmp_path).stdout == "0.2.0 read-run x\n"
    assert launch(launcher, "promote", "x", cwd=older / "inputs").stdout == "0.1.0 promote x\n"
    # Project setup always runs on the newest version, so a refresh can move the project.
    refreshed = launch(launcher, "setup-project", ".", "--refresh", cwd=older)
    assert refreshed.stdout == "0.2.0 setup-project . --refresh\n"


def test_the_launcher_refuses_a_project_whose_version_was_removed(tmp_path):
    _, launcher = launcher_world(tmp_path)
    removed = project(tmp_path / "removed", "0.0.9")
    refused = launch(launcher, "list-runs", cwd=removed)
    assert refused.returncode == 64
    assert f"run: entanglix setup-project {removed} --refresh" in refused.stderr
    refreshed = launch(launcher, "setup-project", str(removed), "--refresh", cwd=removed)
    assert refreshed.stdout.startswith("0.2.0 setup-project")


def test_commands_refuse_records_of_a_project_on_another_version(tmp_path):
    root = fake_installation(tmp_path / "0.2.0", version="0.2.0")
    older = project(tmp_path / "older", "0.1.0")
    current = project(tmp_path / "current", "0.2.0")
    with pytest.raises(ValueError, match=re.escape(f"{older} uses Entanglix 0.1.0, not 0.2.0")):
        installation.check_project_paths([older / "runs/system/r1"], root)
    installation.check_project_paths([current / "runs/system/r1", tmp_path / "loose"], root)
    installation.check_project_paths([older / "runs"], tmp_path)  # A checkout checks nothing.


@pytest.mark.parametrize(
    ("arguments", "records"),
    [
        (["simulate", "IN/simulate.toml", "--runs-root", "R", "--dry-run"], ["R"]),
        (["run-script", "IN/job.py", "--system", "IN/system.toml", "--runs-root", "R"], ["R"]),
        (["check", "R/r1", "--refinement", "IN/r.toml", "--holdout", "IN/h.toml"], ["R/r1"]),
        (["rerun", "R/r1"], ["R/r1"]),
        (
            ["apply-device-update", "R/r1/proposals/p.toml", "IN/system.toml"],
            ["R/r1/proposals/p.toml"],
        ),
        (["record-finding", "R/i", "IN/finding.toml"], ["R/i"]),
        (["report-investigation", "R/i", "--output", "IN/report.md"], ["R/i"]),
    ],
)
def test_commands_check_record_paths_but_not_authored_inputs(arguments, records, monkeypatch):
    monkeypatch.setattr(installation, "hold_use_lock", lambda: None)
    checked = []

    def check(paths):
        checked.extend(paths)
        raise ValueError("checked")

    monkeypatch.setattr(installation, "check_project_paths", check)
    assert main(arguments) == 64
    assert checked == [Path(record) for record in records]


def test_a_checkout_has_no_components_to_manage(capsys):
    assert main(["components"]) == 64
    assert "manages an installed Entanglix" in capsys.readouterr().err


@pytest.mark.parametrize("terminal", [True, False])
@pytest.mark.parametrize(
    "arguments,handler,result,expected",
    [
        (
            ["components"],
            "status",
            {
                "version": "0.1.0",
                "path": "/installed",
                "components": ["base"],
                "gpus": [{"name": "Test", "uuid": "GPU-1"}],
                "can_add": {"gpu": "entanglix components add gpu (about 6 GB installed)"},
            },
            "Installed components: base",
        ),
        (
            ["components", "add", "gpu"],
            "add_component",
            {
                "component": "gpu",
                "status": "added",
                "gpu_check": [
                    {"device": "GPU-1", "status": "passed"},
                    {"device": "GPU-2", "status": "not checked", "detail": "device is busy"},
                    {"device": "GPU-3", "status": "failed", "detail": "driver mismatch"},
                ],
            },
            "GPU check on GPU-2: not checked.\ndevice is busy",
        ),
        (
            ["components", "add", "piccolo"],
            "add_component",
            {"component": "piccolo", "status": "already added"},
            "Piccolo solver already added.",
        ),
        (
            ["plugins"],
            "plugins",
            {"my-plugin": {"version": "0.2.0", "engines": ["mine"], "solvers": []}},
            "my-plugin 0.2.0 (engines: mine)",
        ),
        (["plugins"], "plugins", {}, "No user-installed engine or solver plugins."),
        (
            ["plugins", "add", "/plugin"],
            "add_plugin",
            {
                "plugin": "my-plugin",
                "status": "installed",
                "version": "0.2.0",
                "engines": ["mine"],
                "solvers": ["my-solver"],
            },
            "my-plugin 0.2.0 installed (engines: mine; solvers: my-solver)",
        ),
        (
            ["plugins", "remove", "my-plugin"],
            "remove_plugin",
            {"plugin": "my-plugin", "status": "removed"},
            "Plugin my-plugin removed.",
        ),
        (
            ["remove", "0.1.0"],
            "remove_version",
            {"removed": "0.1.0", "note": "deleted cache and launcher"},
            "Removed Entanglix 0.1.0.\ndeleted cache and launcher",
        ),
    ],
)
def test_installation_cli_output(
    arguments, handler, result, expected, terminal, monkeypatch, capsys
):
    monkeypatch.setattr(installation, handler, lambda *args: result)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal)
    assert main(arguments) == 0
    output = capsys.readouterr().out
    if not terminal:
        assert json.loads(output) == result
    else:
        assert expected in output
        if handler == "add_component" and result.get("gpu_check"):
            assert "GPU check on GPU-1: passed." in output
            assert "GPU check on GPU-3: failed.\ndriver mismatch" in output


@pytest.mark.parametrize("exit_code", [0, 1])
def test_dependency_output_is_quiet_on_success_and_available_on_failure(exit_code, capsys):
    command = [
        sys.executable,
        "-c",
        "import sys; print('dependency output'); "
        f"sys.stderr.buffer.write(b'error detail: \\xff\\n'); sys.exit({exit_code})",
    ]
    if exit_code:
        with pytest.raises(ValueError, match="setup failed"):
            installation._run(command, dict(os.environ), "setup failed")
    else:
        installation._run(command, dict(os.environ), "setup failed")
    output = capsys.readouterr()
    assert not output.out
    assert ("dependency output" in output.err) == bool(exit_code)
    assert ("error detail" in output.err) == bool(exit_code)
    if exit_code:
        assert "error detail: \ufffd" in output.err


def test_install_script_fetches_annotated_tags_without_warnings(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(f'version = "{VERSION}"\n')
    (source / ".python-version").write_text("3.13.12\n")
    # Finish the shell bootstrap without downloads or dependency installation.
    uv = source / ".installation/bin/uv"
    uv.parent.mkdir(parents=True)
    uv.write_text(
        '#!/bin/sh\nwhile [ "$1" != --project ]; do shift; done\ncd "$2"\n'
        "mkdir -p .venv/bin\n"
        "cp .installation/bin/finished .venv/bin/python\n"
    )
    uv.with_name("finished").write_text('#!/bin/sh\necho "installation finished"\n')
    for path in (uv, uv.with_name("finished")):
        path.chmod(0o755)
    git = ["git", "-C", str(source), "-c", "user.name=Test", "-c", "user.email=test@invalid"]
    for arguments in (
        ["init", "-q"],
        ["add", "."],
        ["commit", "-qm", "fixture"],
        ["tag", "-a", f"v{VERSION}", "-m", "release"],
    ):
        subprocess.run([*git, *arguments], check=True, capture_output=True)
    environment = {
        **os.environ,
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "ENTANGLIX_INSTALL_REPOSITORY": source.as_uri(),
        "ENTANGLIX_INSTALL_REF": f"v{VERSION}",
    }
    target = tmp_path / f"data/entanglix/{VERSION}"
    done = subprocess.run(
        ["bash", str(REPOSITORY / "install.sh")],
        env=environment,
        cwd=source,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "warning:" not in done.stderr and "detached HEAD" not in done.stderr
    revision = subprocess.check_output(
        [*git, "rev-parse", f"v{VERSION}^{{commit}}"], text=True
    ).strip()
    assert (
        subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
        == revision
    )
    assert (
        subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "--is-shallow-repository"], text=True
        ).strip()
        == "true"
    )
    refused = subprocess.run(
        ["bash", str(REPOSITORY / "install.sh")],
        env={
            **environment,
            "XDG_DATA_HOME": str(tmp_path / "refused"),
            "ENTANGLIX_INSTALL_REF": "missing",
        },
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0 and "missing" in refused.stderr


def as_macos(tmp_path, machine="arm64") -> Path:
    """A directory to put first on PATH, whose uname reports macOS on any host."""
    tools = tmp_path / "macos-tools"
    tools.mkdir()
    (tools / "uname").write_text(f'#!/bin/sh\n[ "$1" = -s ] && echo Darwin || echo {machine}\n')
    (tools / "uname").chmod(0o755)
    return tools


def test_the_install_script_refuses_an_unsupported_platform(tmp_path):
    tools = as_macos(tmp_path, machine="x86_64")
    refused = subprocess.run(
        ["bash", str(REPOSITORY / "install.sh")],
        env={"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "HOME": str(tmp_path / "home")},
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 1
    assert "macOS on Apple Silicon, not Darwin on x86_64" in refused.stderr
    assert not (tmp_path / "home").exists()


def test_the_install_script_locks_and_checks_its_download_on_macos(tmp_path):
    tools = as_macos(tmp_path)
    data = tmp_path / "data/entanglix"
    target = data / VERSION
    # A clone is present, so the step after the lock is the uv download.
    (target / ".git").mkdir(parents=True)
    (target / "pyproject.toml").write_text(f'version = "{VERSION}"\n')
    (tools / "curl").write_text(
        '#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\necho other > "$2"\n'
    )
    (tools / "curl").chmod(0o755)
    command = dict(
        args=["bash", str(REPOSITORY / "install.sh")],
        env={
            "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(tmp_path / "home"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
        },
        capture_output=True,
        text=True,
    )
    other = holder(data / ".lock", mode="exclusive")
    try:
        busy = subprocess.run(**command)
    finally:
        other.kill()
        other.wait()
    assert busy.returncode == 1
    assert "another Entanglix install or removal is running" in busy.stderr
    wrong = subprocess.run(**command)
    assert wrong.returncode == 1
    assert "the uv download does not match its checksum" in wrong.stderr
    assert not (target / ".installation/bin/uv").exists()


def test_installing_finishes_once_and_a_reinstall_changes_nothing(tmp_path, monkeypatch):
    root = tmp_path / "data/0.1.0"
    root.mkdir(parents=True)
    synced = []
    monkeypatch.setattr(installation, "_sync_runner", lambda _, extras, *__: synced.append(extras))
    monkeypatch.setattr(installation, "gpus", lambda: [])
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    arguments = dict(uv="/data/uv", cache=str(tmp_path / "cache"), bin_directory=tmp_path / "bin")
    lines = installation.install(**arguments, root=root)
    assert synced == [["differentiable"]]
    record = (root / ".installation/installation.toml").read_bytes()
    assert tomllib.loads(record.decode())["uv"] == "/data/uv"
    assert installation.components(root)["components"] == ["base"]
    assert any("is not on PATH" in line for line in lines)
    assert any("GPU engines need NVIDIA driver 580" in line for line in lines)
    assert (tmp_path / "bin/entanglix").stat().st_mode & 0o111
    installation.install(**arguments, root=root)
    assert synced == [["differentiable"]]
    assert (root / ".installation/installation.toml").read_bytes() == record


def test_the_install_script_names_this_release():
    script = (REPOSITORY / "install.sh").read_text()
    project_version = tomllib.loads((REPOSITORY / "pyproject.toml").read_text())["project"]
    assert re.search(rf"^  version={re.escape(project_version['version'])}$", script, re.M)
    uv_version = re.search(r"^  uv_version=(\S+)$", script, re.M).group(1)
    major, minor, _ = (int(part) for part in uv_version.split("."))
    assert (major, minor) == (0, 12)  # pyproject.toml requires uv >=0.12,<0.13
    assert script.rstrip().endswith('main "$@"')
    manifest = tomllib.loads((REPOSITORY / "src/entanglix/solvers/julia/Manifest.toml").read_text())
    assert manifest["julia_version"] == installation.JULIA_VERSION
    subprocess.run(["bash", "-n", str(REPOSITORY / "install.sh")], check=True)


def test_a_lease_file_is_ignored_by_git(tmp_path):
    ignored = subprocess.run(
        ["git", "-C", str(REPOSITORY), "check-ignore", "-q", ".installation/environment.lock"]
    )
    assert ignored.returncode == 0


@pytest.fixture(autouse=True)
def _no_process_use_lock(monkeypatch):
    # The test process itself never holds a use lock between tests.
    monkeypatch.setattr(installation, "_use_lock", None)
    yield
    if installation._use_lock is not None:
        fcntl.flock(installation._use_lock, fcntl.LOCK_UN)
        os.close(installation._use_lock)
