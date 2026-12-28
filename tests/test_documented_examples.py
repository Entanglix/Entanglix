"""The operations pages' complete files work as written, and the documents' links resolve."""

import hashlib
import re
import runpy
import shutil
import tomllib
from pathlib import Path

import pytest

from entanglix.investigations import create_investigation, record_finding, record_user_decision
from entanglix.measurements import DatasetSpec
from entanglix.models import load_system
from entanglix.protocols.control import load_control
from entanglix.protocols.simulate import compile_simulation, simulate
from entanglix.protocols.sweep import compile_sweep, sweep

ROOT = Path(__file__).resolve().parents[1]
# A block that starts with its file name, such as ``# transmon.toml``, is a complete file.
FILE = re.compile(r"^```(?:toml|python)\n# (\S+\.(?:toml|py))\n(.*?)^```$", re.S | re.M)


@pytest.fixture
def written(tmp_path, monkeypatch):
    """Writes a page's files into one folder and runs the scripts that make arrays."""

    def write(page):
        files = FILE.findall((ROOT / "docs/operations" / page).read_text())
        monkeypatch.chdir(tmp_path)
        for name, content in files:
            Path(name).write_text(content)
        for name, content in files:
            if "np.savez" in content:
                runpy.run_path(name)
        return [Path(name) for name, _ in files if name.endswith(".toml")]

    return write


def test_system_files_load(written):
    files = written("system-spec.md")
    assert len(files) == 5
    for path in files:
        assert load_system(path).operators, path


def test_simulations_and_sweeps_compile(written, tmp_path):
    written("system-spec.md")
    files = written("protocols.md")
    assert {path.name for path in files} == {
        "spectrum.toml",
        "drive.toml",
        "shift.toml",
        "sweep.toml",
    }
    # The page also shows an initial state from a file, and a frame for explicit matrices.
    superposition = Path("superposition.toml")
    superposition.write_text(
        Path("drive.toml")
        .read_text()
        .replace("initial_state = [0, 0]", 'initial_state = "psi"\narray_file = "state.npz"')
    )
    matrices = Path("matrices.toml")
    matrices.write_text(
        'format_version = "0.2.0"\nsystem = "two-level.toml"\nkind = "lindblad"\n'
        "[evolution]\ninitial_state = [0]\ntimes_ns = [0.0, 1.0]\n"
        "drive_amplitudes_ghz = { x_drive = 0.01 }\n"
        "carriers = { x_drive = { frequency_ghz = 5.0 } }\n[evolution.frame]\nrwa = true\n"
        "frequencies_ghz = { two_level = 5.0 }\nexcitation_numbers = { two_level = [0, 1] }\n"
    )
    for path in [*files, superposition, matrices]:
        compiled = tmp_path / path.stem
        compiled.mkdir()
        compile = compile_sweep if path.name == "sweep.toml" else compile_simulation
        assert compile(path.resolve(), compiled, [], ROOT)["engine"], path


def test_gate_compiles(written):
    written("system-spec.md")
    page = (ROOT / "docs/operations/control.md").read_text()
    snippets = re.findall(r"^```toml\n(\[.*?)^```$", page, re.S | re.M)
    drive = next(text for text in snippets if text.startswith("[[drives]]"))
    evaluation = next(text for text in snippets if text.startswith("[evaluation]"))
    system = Path("transmon.toml")
    system.write_text(system.read_text() + drive)
    (gate,) = written("control.md")
    gate.write_text(gate.read_text() + evaluation)
    assert load_control(gate).listing["interval_count"] == 24


def test_calibration_is_the_example(written):
    files = {path.name: tomllib.loads(path.read_text()) for path in written("calibration.md")}
    DatasetSpec.model_validate(files["two-tone.toml"])
    example = ROOT / "examples/transmon-calibration/calibrate.toml"
    assert files["calibrate.toml"] == tomllib.loads(example.read_text())


def test_investigation_admits_its_launches(written, runner_repository):
    written("investigations.md")
    for name in ("system.toml", "readout.toml", "readout-state.npz", "quantities.py"):
        shutil.copyfile(ROOT / "examples/readout" / name, name)
    base = Path("readout.toml")
    base.write_text(base.read_text().replace('device = "cuda"', 'device = "cpu"'))
    terms = tomllib.loads(Path("investigation.toml").read_text())
    inputs = terms["scope"]["bases"][0]["inputs"]
    for name in inputs:
        source = base if name == "simulate.toml" else Path(name)
        inputs[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    study = Path(create_investigation(terms, runs_root=Path("runs"))["path"])
    record_user_decision(study, "start", revision=1)
    launch = {"runs_root": Path("runs"), "repository": runner_repository, "dry_run": True}
    launch |= {"investigation_id": study.name, "base": "rwa"}
    simulate(base, values={"evolution.drive_amplitudes_ghz.readout": 0.001}, **launch)
    preview = sweep(Path("amplitudes.toml"), **launch)["preview"]
    available = {check["name"] for check in preview["checks"] if check["available"]}
    assert available >= set(terms["evidence_requirements"]["checks"]["rwa"])
    record_finding(study, Path("finding.toml"))


def test_python_scripts_run(written, monkeypatch, tmp_path):
    written("system-spec.md")
    written("python.md")
    assert runpy.run_path("evolve.py")["population"] == pytest.approx(0.3678794, abs=1e-6)
    pytest.importorskip("dynamiqs")  # Jobs have it; a session's Python does not.
    monkeypatch.setenv("ENTANGLIX_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("ENTANGLIX_SYSTEM_SPEC", "two-level.toml")
    from entanglix.engines import EvolutionInput, QuTiPIntegrator

    script = runpy.run_path("gradient.py")
    system, request = script["system"], script["request"]
    populations = []
    for amplitude in (0.1001, 0.0999):
        fields = (request.initial_state, request.times_ns, request.observables)
        driven = EvolutionInput(*fields, {"x_drive": amplitude})
        states = QuTiPIntegrator().evolve(system, driven)
        populations.append(states.expectations["excited"][-1].real)
    difference = (populations[0] - populations[1]) / 2e-4
    metrics = tomllib.loads(Path("result.toml").read_text())["metrics"]
    assert metrics["derivative_per_ghz"] == pytest.approx(difference, rel=1e-4)


def test_authored_script_publishes_its_result(written, monkeypatch, tmp_path):
    written("system-spec.md")
    written("runs.md")
    monkeypatch.setenv("ENTANGLIX_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("ENTANGLIX_SYSTEM_SPEC", "transmon.toml")
    runpy.run_path("fit.py")
    result = tomllib.loads(Path("result.toml").read_text())
    assert result["engine"] and result["metrics"]["f01_ghz"] == pytest.approx(5.2, abs=0.1)


def anchors(path):
    """A page's section names, as GitHub forms them from its headings."""
    text = re.sub(r"^```.*?^```$", "", path.read_text(), flags=re.S | re.M)
    headings = re.findall(r"^#+ (.+)$", text, flags=re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


def test_links_resolve():
    pages = [ROOT / "README.md", ROOT / "HARNESS_CONTRACT.md", ROOT / "docs/README.md"]
    for folder in ("docs/operations", "docs/adr", "examples", "skills"):
        pages += (ROOT / folder).rglob("*.md")
    broken = []
    for page in pages:
        for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
            name, _, section = link.partition("#")
            target = (page.parent / name).resolve() if name else page
            if "://" in link:
                continue
            if not target.exists() or (section and section not in anchors(target)):
                broken.append(f"{page.relative_to(ROOT)}: {link}")
    assert not broken, "\n".join(broken)
