"""Requested quantities, what a sweep stores, and which checks that leaves."""

import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from test_simulate import protocol_files
from test_sweep import check_report, sweep_files

from entanglix.models import SystemLoader, load_system
from entanglix.protocols._plan_job import compute
from entanglix.protocols.plans import load_plan
from entanglix.protocols.simulate import compile_simulation, simulate
from entanglix.protocols.sweep import compile_sweep, sweep
from entanglix.quantities import (
    CrossKerr,
    DispersiveShift,
    DressedLabels,
    LambShift,
    PythonQuantity,
    SelfKerr,
    evaluate,
    solve_spectrum,
    trajectory,
)
from entanglix.runner import _load_record, read_run, rerun

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MODELS = ("readout", "qubit-resonator", "three-subsystem", "two-mode-circuit")
PAIRS = {
    "readout": ("q", "r"),
    "qubit-resonator": ("q", "r"),
    "two-mode-circuit": ("group0", "group1"),
}


def spectrum_of(name, definitions, levels=6):
    return solve_spectrum(load_system(EXAMPLES / name / "system.toml"), levels, definitions)


def value_of(definition, spectrum):
    arrays, unavailable = evaluate({"value": definition}, spectrum, {})
    assert unavailable == [], unavailable
    return arrays["quantity.value"], arrays["overlap.value"]


@pytest.mark.parametrize("name", MODELS)
def test_labels_follow_the_scqubits_energy_ordering(name):
    definition = DressedLabels(kind="dressed_labels")
    labels, overlap = value_of(definition, spectrum_of(name, {"labels": definition}))
    space = load_system(EXAMPLES / name / "system.toml").hilbert_space()
    space.generate_lookup()
    assigned = list(space["dressed_indices"][0])
    expected = [
        space.bare_index(index) if index in assigned else (-1,) * space.subsystem_count
        for index in range(6)
    ]
    np.testing.assert_array_equal(labels, expected)
    assert 0.5 < overlap <= 1


@pytest.mark.parametrize("name", PAIRS)
@pytest.mark.parametrize("ordering", ["DE", "LX", "BE"])
def test_quantities_are_the_labelled_energies_of_the_scqubits_lookup(name, ordering):
    first, second = PAIRS[name]
    pair = {"kind": "cross_kerr", "subsystems": [first, second], "ordering": ordering}
    kerr = CrossKerr(**pair)
    shift = DispersiveShift(
        kind="dispersive_shift", qubit=first, resonator=second, ordering=ordering
    )
    self_kerr = SelfKerr(kind="self_kerr", subsystem=first, ordering=ordering)
    lamb = LambShift(kind="lamb_shift", subsystem=first, ordering=ordering)
    spectrum = spectrum_of(name, {"a": kerr, "b": shift, "c": self_kerr, "d": lamb})
    space = load_system(EXAMPLES / name / "system.toml").hilbert_space()
    space.generate_lookup(ordering=ordering)
    energies = space["evals"][0]
    dressed = np.asarray(space["dressed_indices"][0]).reshape(space.subsystem_dims)

    def e(*label):
        return energies[int(dressed[label])]

    expected = e(1, 1) - e(1, 0) - e(0, 1) + e(0, 0)
    assert value_of(kerr, spectrum)[0] == pytest.approx(expected, abs=1e-10)
    assert value_of(shift, spectrum)[0] == pytest.approx(expected / 2, abs=1e-10)
    anharmonicity = e(2, 0) - 2 * e(1, 0) + e(0, 0)
    assert value_of(self_kerr, spectrum)[0] == pytest.approx(anharmonicity, abs=1e-10)
    bare = space["bare_evals"][0][0]
    moved = e(1, 0) - e(0, 0) - (bare[1] - bare[0])
    assert value_of(lamb, spectrum)[0] == pytest.approx(moved, abs=1e-10)
    assert 0 < value_of(kerr, spectrum)[1] <= 1


def test_other_subsystems_stay_in_their_ground_states():
    system = load_system(EXAMPLES / "three-subsystem/system.toml")
    ids = system.subsystem_ids
    definition = CrossKerr(kind="cross_kerr", subsystems=[ids[0], ids[2]])
    spectrum = solve_spectrum(system, 8, {"value": definition})

    def e(*label):
        return spectrum.energies_ghz[spectrum.dressed_index(label)]

    expected = e(1, 0, 1) - e(1, 0, 0) - e(0, 0, 1) + e(0, 0, 0)
    assert value_of(definition, spectrum)[0] == pytest.approx(expected, abs=1e-12)


def test_uncoupled_subsystems_have_no_shifts_and_their_own_bare_energies(tmp_path):
    path, _ = sweep_files(tmp_path, kind="spectrum")
    system = load_system(tmp_path / "system.toml")
    definitions = {
        "chi": CrossKerr(kind="cross_kerr", subsystems=["r", "s"]),
        "lamb": LambShift(kind="lamb_shift", subsystem="s"),
    }
    spectrum = solve_spectrum(system, 5, definitions)
    for definition in definitions.values():
        value, overlap = value_of(definition, spectrum)
        assert abs(value) < 1e-12 and overlap == pytest.approx(1)
    energies = system.product_basis.energies_ghz
    np.testing.assert_allclose(
        np.diag(system.hamiltonian_ghz).real, np.add.outer(*energies).ravel(), atol=1e-12
    )


@pytest.mark.parametrize("ordering", ["DE", "LX", "BE"])
def test_a_circuit_updated_in_place_has_a_fresh_circuits_labels(ordering):
    path = EXAMPLES / "two-mode-circuit/system.toml"
    document = tomllib.loads(path.read_text())
    document["parameters"] = {"EJ": {"value": 5.0, "unit": "GHz"}}
    branch = next(b for b in document["model"]["branches"] if b["kind"] == "JJ")
    branch["josephson_energy"] = {"parameter": "EJ"}
    content = tomli_w.dumps(document).encode()
    definitions = {
        "labels": DressedLabels(kind="dressed_labels", ordering=ordering),
        "lamb": LambShift(kind="lamb_shift", subsystem="group0"),
    }
    loader = SystemLoader({"EJ"})
    # A lookup at one point leaves nothing behind that changes the next.
    for value in (4.0, 6.5, 5.0, 4.0):
        systems = [
            loader.load(path, content=content, parameters={"EJ": value}),
            load_system(path, content=content, parameters={"EJ": value}),
        ]
        assert [item.product_basis.factors for item in systems] == [("group0", "group1")] * 2
        updated, fresh = (
            evaluate(definitions, solve_spectrum(system, 5, definitions), {}) for system in systems
        )
        assert updated[1] == fresh[1] == []
        for name, expected in fresh[0].items():
            np.testing.assert_allclose(updated[0][name], expected, atol=1e-8)


@pytest.mark.parametrize(
    ("ordering", "solves"), [(None, 1), ("DE", 1), ("LX", 1)], ids=["energies", "DE", "LX"]
)
def test_a_point_is_diagonalized_once(tmp_path, monkeypatch, ordering, solves):
    import qutip as qt

    path, spec = protocol_files(tmp_path, kind="spectrum")
    spec["levels"] = 5
    if ordering:
        spec["quantities"] = {
            "kerr": {"kind": "cross_kerr", "subsystems": ["r", "s"], "ordering": ordering},
            "lamb": {"kind": "lamb_shift", "subsystem": "r"},
            "labels": {"kind": "dressed_labels"},
        }
        path.write_text(tomli_w.dumps(spec))
    target = tmp_path / "compiled"
    target.mkdir()
    compile_simulation(path, target, [], ROOT)
    loaded = load_plan(target / "system.toml", target / "plan.toml")
    calls = []

    def count(owner, name):
        original = getattr(owner, name)

        def counted(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counted)

    count(np.linalg, "eigh")
    count(qt.Qobj, "eigenstates")
    count(qt.Qobj, "eigenenergies")
    arrays, details = compute(loaded, "eigenvectors" if ordering else "energies")
    assert len(calls) == solves and details["unavailable"] == []
    if ordering:
        assert details["basis"]["kind"] == "subsystem product"
        assert arrays["eigenvectors"].shape == (6, 5)
        assert arrays["bare_energies_ghz"].shape == (3, 2)


@pytest.mark.parametrize(
    ("model", "quantity", "message"),
    [
        ("fluxonium", {"kind": "self_kerr", "subsystem": "q"}, "only a composite or a hierarch"),
        ("readout", {"kind": "lamb_shift", "subsystem": "x"}, "unknown \\['x'\\]"),
        ("readout", {"kind": "cross_kerr", "subsystems": ["q", "q"]}, "needs two subsystems"),
        (
            "readout",
            {"kind": "dispersive_shift", "qubit": "q", "resonator": "q"},
            "are one subsystem",
        ),
        ("readout", {"kind": "cross_kerr", "subsystems": ["q"]}, "at least 2"),
        ("readout", {"kind": "purcell"}, "purcell"),
        ("readout", {"kind": "dressed_labels", "ordering": "XX"}, "ordering"),
    ],
)
def test_submission_refuses_a_quantity_the_model_cannot_have(tmp_path, model, quantity, message):
    for source in (EXAMPLES / model).glob("*.toml"):
        shutil.copyfile(source, tmp_path / source.name)
    spec = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "kind": "spectrum",
        "levels": 3,
        "quantities": {"value": quantity},
    }
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(spec))
    (tmp_path / "compiled").mkdir()
    with pytest.raises(ValueError, match=message):
        compile_simulation(tmp_path / "simulate.toml", tmp_path / "compiled", [], ROOT)


@pytest.mark.parametrize("case", ["two levels", "two orderings", "dynamics", "shared name"])
def test_other_quantity_refusals(tmp_path, case):
    path, spec = protocol_files(tmp_path, kind="spectrum" if "two" in case else "lindblad")
    if case == "two levels":
        spec["quantities"] = {"a": {"kind": "self_kerr", "subsystem": "s"}}
        message = "s keeps 2 levels, not 2"
    elif case == "two orderings":
        spec["quantities"] = {
            name: {"kind": "dressed_labels", "ordering": name} for name in ("LX", "BE")
        }
        message = "not both"
    elif case == "dynamics":
        spec["quantities"] = {"a": {"kind": "dressed_labels"}}
        message = "dressed_labels requires spectrum"
    else:
        (tmp_path / "f.py").write_text("def g(point):\n    return 0\n")
        spec["quantities"] = {"number": {"kind": "python", "file": "f.py", "function": "g"}}
        message = "share names: \\['number'\\]"
    path.write_text(tomli_w.dumps(spec))
    (tmp_path / "compiled").mkdir()
    with pytest.raises(ValueError, match=message):
        compile_simulation(path, tmp_path / "compiled", [], ROOT)


# A dressed matrix element between labelled states, with the run's model and eigenvectors.
ELEMENT = """
import numpy as np


def element(point):
    ground, excited = point.dressed_index((0, 0)), point.dressed_index((1, 0))
    operator = point.operators["q.charge"]
    return np.vdot(point.vectors[:, excited], operator @ point.vectors[:, ground])


def matrix(point):
    return abs(point.vectors[:2, :2])
"""


def python(function, file="quantities.py", **fields):
    return {"kind": "python", "file": file, "function": function, **fields}


def readout_sweep(root, quantities, content=ELEMENT, *, values=(12.0, 13.5, 15.0), **grid):
    root.mkdir(exist_ok=True)
    shutil.copyfile(EXAMPLES / "readout/system.toml", root / "system.toml")
    (root / "quantities.py").write_text(content)
    spec = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "kind": "spectrum",
        "levels": 5,
        "parameters": {"EJ": 13.5},
        "quantities": quantities,
    }
    (root / "simulate.toml").write_text(tomli_w.dumps(spec))
    document = {
        "format_version": "0.2.0",
        "base": "simulate.toml",
        "axes": [{"id": "EJ", "target": "parameters.EJ", "values": list(values)}],
        **grid,
    }
    (root / "sweep.toml").write_text(tomli_w.dumps(document))
    return root / "sweep.toml"


@pytest.mark.parametrize("workers", [None, 2])
def test_a_function_computes_a_dressed_matrix_element_at_each_point(
    tmp_path, runner_repository, workers
):
    quantities = {
        "element": python("element"),
        "matrix": python("matrix", shape=[2, 2]),
        "chi": {"kind": "dispersive_shift", "qubit": "q", "resonator": "r"},
    }
    path = readout_sweep(
        tmp_path,
        quantities,
        store="quantities",
        **({"workers": workers} if workers else {}),
    )
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    record = read_run(run)
    assert launched["status"] == "completed", record["log_tail"]
    result = record["result"]
    assert result["unavailable"] == [] and result["store"] == "quantities"
    assert result["basis"] == {
        "kind": "subsystem product",
        "factors": ["q", "r"],
        "dimensions": [5, 6],
    }
    # A complex value and an array stay in the archive; the real number is a metric.
    assert list(result["metrics"]) == ["chi"] and result["archived_only"] == ["element", "matrix"]
    assert list(result["summary"]) == ["chi"]
    assert 0.9 < result["smallest_overlaps"]["chi"] <= 1
    with np.load(run / "artifacts/output.npz") as archive:
        grids = {name: archive[name] for name in archive.files}
    assert grids["quantity.element"].shape == (3,) and grids["quantity.matrix"].shape == (3, 2, 2)
    assert grids["quantity.element"].dtype.kind == "c"
    for index, ej in enumerate((12.0, 13.5, 15.0)):
        system = load_system(tmp_path / "system.toml", parameters={"EJ": ej})
        energies, vectors = np.linalg.eigh(system.hamiltonian_ghz)
        weights = abs(vectors) ** 2
        ground, excited = weights[0].argmax(), weights[6].argmax()
        element = vectors[:, excited].conj() @ system.operators["q.charge"] @ vectors[:, ground]
        # A matrix element's phase is the eigenvectors' gauge.
        assert abs(grids["quantity.element"][index]) == pytest.approx(abs(element), abs=1e-10)
        with np.load(run / f"artifacts/points/{index:06d}/output.npz") as archive:
            assert set(archive.files) == {
                "quantity.element",
                "quantity.matrix",
                "quantity.chi",
                "overlap.chi",
            }
            np.testing.assert_array_equal(
                archive["quantity.element"], grids["quantity.element"][index]
            )
    point = _load_record(run / "artifacts/points/000000/result.toml")
    assert point["record_version"] == 2 and point["archived_only"] == ["element", "matrix"]
    # The file is frozen with the run and its points, and a replay needs nothing else.
    assert (run / "spec/points/000002/quantities.py").read_text() == ELEMENT
    for name in ("quantities.py", "simulate.toml", "sweep.toml", "system.toml"):
        (tmp_path / name).unlink()
    replay = rerun(run, repository=runner_repository)
    assert read_run(Path(replay["path"]))["result"]["metrics"] == result["metrics"]
    [refinement] = check_report(run, ("spectral_refinement",), runner_repository)
    assert refinement["outcome"] == "inapplicable" and "needs energies" in refinement["reason"]


def test_submission_checks_the_function_without_running_the_file(tmp_path):
    for content, function, message in (
        ("raise RuntimeError('ran')\n\n\ndef f(point):\n    return 1\n", "f", None),
        ("def f(point):\n    return 1\n", "g", "defines no function 'g'"),
        ("class g:\n    pass\n", "g", "defines no function 'g'"),
        ("def f(:\n", "f", "quantities.py"),
    ):
        path = readout_sweep(tmp_path, {"value": python(function)}, content)
        target = tmp_path / f"compiled-{function}-{len(content)}"
        target.mkdir()
        if message is None:
            gate = compile_sweep(path, target, [], ROOT)
            assert "points/000001/quantities.py" in gate["inputs"]
            continue
        with pytest.raises(ValueError, match=message):
            compile_sweep(path, target, [], ROOT)
    for file in ("../quantities.py", "quantities.txt"):
        path = readout_sweep(tmp_path, {"value": python("f", file)})
        with pytest.raises(ValueError, match="quantities.value"):
            compile_sweep(path, tmp_path / "refused", [], ROOT)


# Fails at one point, returns an undeclared shape, or changes what later points would reuse.
TROUBLE = """
import numpy as np


def fails(point):
    if point.parameters["EJ"] > 14:
        raise KeyError("no such branch")
    return 1.0


def ragged(point):
    return np.ones(int(point.parameters["EJ"]))


def nonfinite(point):
    return float("nan")


def writes(point):
    point.operators["q.charge"][:] = 0
    return 0.0


def empty(point):
    return []


def charge(point):
    return abs(point.operators["q.charge"]).sum()
"""


def test_an_unavailable_quantity_leaves_its_entry_empty_and_the_point_complete(
    tmp_path, runner_repository
):
    quantities = {
        name: python(name) for name in ("fails", "nonfinite", "writes", "empty", "charge")
    }
    quantities["ragged"] = python("ragged", shape=[13])
    path = readout_sweep(tmp_path, quantities, TROUBLE)
    launched = sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)
    run = Path(launched["path"])
    record = read_run(run)
    assert launched["status"] == "completed" and launched["failed_count"] == 0
    result = record["result"]
    assert result["failed_points"] == []
    missing = {}
    for item in result["unavailable"]:
        missing.setdefault(item["quantity"], []).append(item)
    assert set(missing) == {"fails", "ragged", "nonfinite", "writes", "empty"}
    [failure] = missing["fails"]
    assert failure["index"] == 2 and failure["coordinate"] == [2]
    assert failure["reason"] == "KeyError: 'no such branch'"
    assert result["metrics"]["fails"] == [1.0, 1.0, None]
    assert result["summary"]["fails"]["maximum_point"] in {0, 1}
    assert [item["index"] for item in missing["nonfinite"]] == [0, 1, 2]
    assert result["metrics"]["nonfinite"] == [None] * 3 and result["summary"]["nonfinite"] == {}
    # An output of another shape is missing at its own point, and the grid keeps its shape.
    assert [item["index"] for item in missing["ragged"]] == [0, 2]
    assert missing["ragged"][0]["reason"] == (
        "ValueError: returned shape (12,); the spec declares (13,)"
    )
    with np.load(run / "artifacts/output.npz") as archive:
        ragged = archive["quantity.ragged"]
    assert ragged.shape == (3, 13)
    np.testing.assert_array_equal(np.isnan(ragged).all(axis=1), [True, False, True])
    assert result["archived_only"] == ["ragged"]
    assert "returned shape (0,); the spec declares ()" in missing["empty"][0]["reason"]
    assert all("read-only" in item["reason"] for item in missing["writes"])
    expected = [
        abs(load_system(tmp_path / "system.toml", parameters={"EJ": ej}).operators["q.charge"])
        for ej in (12.0, 13.5, 15.0)
    ]
    np.testing.assert_allclose(result["metrics"]["charge"], [item.sum() for item in expected])
    assert "Traceback" in record["log_tail"] and "no such branch" in record["log_tail"]
    point = record["sweep_progress"]["completed_points"][2]
    assert {item["quantity"] for item in point["unavailable"]} == set(missing)


def test_a_label_without_a_match_is_unavailable_and_the_rest_is_computed(tmp_path):
    path, spec = protocol_files(tmp_path, kind="spectrum")
    document = _load_record(tmp_path / "system.toml")
    # Equal oscillators: (0, 1) and (1, 0) mix equally.
    document["model"]["subsystems"][0]["frequency"]["value"] = 0.5
    document["model"]["subsystems"][1]["retained_levels"] = 3
    document["model"]["interactions"] = [
        {
            "coefficient": {"value": 1e-4, "unit": "GHz"},
            "factors": ["r.position", "s.position"],
        }
    ]
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    spec["quantities"] = {
        "kerr": {"kind": "cross_kerr", "subsystems": ["r", "s"]},
        "labels": {"kind": "dressed_labels"},
    }
    spec["levels"] = 4
    path.write_text(tomli_w.dumps(spec))
    (tmp_path / "compiled").mkdir()
    compile_simulation(path, tmp_path / "compiled", [], ROOT)
    loaded = load_plan(tmp_path / "compiled/system.toml", tmp_path / "compiled/plan.toml")
    arrays, details = compute(loaded)
    [missing] = details["unavailable"]
    assert missing["quantity"] == "kerr" and "is not above 0.5" in missing["reason"]
    np.testing.assert_array_equal(arrays["quantity.labels"][0], [0, 0])
    # A state shared between two bare states has no label.
    assert (arrays["quantity.labels"][1:] == -1).any()
    assert "quantity.kerr" not in arrays and "overlap.kerr" not in arrays


def test_a_simulation_reports_quantities_and_final_expectations(tmp_path, runner_repository):
    path, spec = protocol_files(tmp_path, kind="spectrum")
    spec["levels"] = 5
    spec["quantities"] = {
        "kerr": {"kind": "cross_kerr", "subsystems": ["r", "s"]},
        "labels": {"kind": "dressed_labels"},
    }
    path.write_text(tomli_w.dumps(spec))
    job = simulate(path, runs_root=tmp_path / "runs", repository=runner_repository)
    result = read_run(Path(job["path"]))["result"]
    assert result["record_version"] == 2
    assert result["metrics"] == {"kerr": pytest.approx(0, abs=1e-12)}
    assert result["archived_only"] == ["labels"] and result["unavailable"] == []
    with np.load(Path(job["path"]) / "artifacts/output.npz") as archive:
        np.testing.assert_array_equal(
            archive["quantity.labels"], [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1]]
        )


@pytest.mark.parametrize("store", ["quantities", "energies", "eigenvectors"])
def test_a_spectral_sweep_stores_what_it_names(tmp_path, runner_repository, store):
    path, grid = sweep_files(tmp_path, kind="spectrum", axes=1)
    grid["store"] = store
    path.write_text(tomli_w.dumps(grid))
    run = Path(sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)["path"])
    result = read_run(run)["result"]
    assert result["store"] == store
    with np.load(run / "artifacts/points/000001/output.npz") as archive:
        arrays = {name: archive[name] for name in archive.files}
    assert ("energies_ghz" in arrays) == (store != "quantities")
    assert (
        ("eigenvectors" in arrays) == ("bare_energies_ghz" in arrays) == (store == "eigenvectors")
    )
    if store == "eigenvectors":
        system = load_system(run / "spec/points/000001/system.toml")
        vectors, energies = arrays["eigenvectors"], arrays["energies_ghz"]
        np.testing.assert_allclose(system.hamiltonian_ghz @ vectors, vectors * energies, atol=1e-10)
        assert arrays["bare_energies_ghz"].shape == (3, 2)
    [check] = check_report(run, ("spectral_refinement",), runner_repository)
    listed = read_run(run)["check_listing"]["checks"][0]
    assert listed["available"] == (store != "quantities")
    if store == "quantities":
        assert check["outcome"] == "inapplicable"
        assert check["reason"] == listed["reason"] and "needs energies" in check["reason"]
    else:
        assert check["outcome"] == "pass"


def test_a_dynamic_sweep_keeps_the_final_state_and_every_expectation(tmp_path, runner_repository):
    path, grid = sweep_files(tmp_path / "final", axes=1)
    del grid["store"]
    path.write_text(tomli_w.dumps(grid))
    whole, _ = sweep_files(tmp_path / "all", axes=1)
    runs = [
        Path(sweep(item, runs_root=tmp_path / "runs", repository=runner_repository)["path"])
        for item in (path, whole)
    ]
    assert [read_run(run)["result"]["store"] for run in runs] == ["final", "all"]
    for index in range(2):
        archives = []
        for run in runs:
            with np.load(run / f"artifacts/points/{index:06d}/output.npz") as archive:
                archives.append({name: archive[name] for name in archive.files})
        final, every = archives
        assert "states" not in final and "final_state" not in every
        np.testing.assert_array_equal(final["final_state"], every["states"][-1])
        for name in ("times_ns", "observable.number", "observable.excited"):
            np.testing.assert_array_equal(final[name], every[name])
            assert len(final[name]) == 3
    names = ("integrity", "segments", "diagnostics")
    integrity, segments, diagnostics = check_report(runs[0], names, runner_repository)
    assert integrity["outcome"] == "pass"
    assert "initial_state" not in {item["name"] for item in integrity["points"][0]["checks"]}
    assert integrity["points"][0]["scope"].startswith("the stored final state")
    assert segments["outcome"] == "inapplicable" and "needs every state" in segments["reason"]
    assert "the stored final state" in diagnostics["points"][0]["scope"]
    listed = {item["name"]: item for item in read_run(runs[0])["check_listing"]["checks"]}
    assert listed["segments"]["reason"] == segments["reason"]
    assert check_report(runs[1], ("segments",), runner_repository)[0]["outcome"] == "pass"


# Counts the saved times it is given, whatever the sweep stores.
TRAJECTORY = """
def times(point):
    return len(point.states)


def peak(point):
    return point.expectations["number"].real.max()
"""


@pytest.mark.parametrize(
    "change", ["state", "expectation", "grid", "quantity grid", "missing metric", "extra metric"]
)
def test_integrity_detects_faults_in_what_a_final_store_keeps(tmp_path, runner_repository, change):
    from entanglix.runner import _digest, publish_toml

    path, grid = sweep_files(tmp_path, axes=1)
    del grid["store"]
    path.write_text(tomli_w.dumps(grid))
    (tmp_path / "quantities.py").write_text(TRAJECTORY)
    base = _load_record(tmp_path / "simulate.toml")
    base["quantities"] = {"peak": python("peak")}
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    run = Path(sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)["path"])
    result = _load_record(run / "result.toml")
    point = change in {"state", "expectation"}
    output = run / ("artifacts/points/000001/output.npz" if point else "artifacts/output.npz")
    with np.load(output) as archive:
        arrays = {name: np.array(archive[name]) for name in archive.files}
    if change == "state":
        arrays["final_state"] = np.diag([1.1, -0.1, 0, 0, 0, 0]).astype(complex)
    elif change == "expectation":
        arrays["observable.number"][-1] += 0.01
    elif change == "grid":
        del arrays["observable.number"]
    elif change == "quantity grid":
        del arrays["quantity.peak"]
    elif change == "missing metric":
        del result["metrics"]["excited"]
    else:
        result["metrics"]["invented"] = [1.0, 1.0]
    np.savez(output, **arrays)
    result["artifacts"]["point_1_output" if point else "output"]["sha256"] = _digest(
        output.read_bytes()
    )
    publish_toml(run / "result.toml", result, replace=True)
    [check] = check_report(run, ("integrity",), runner_repository)
    assert check["outcome"] == "fail"


GRID_TROUBLE = """
def peak(point):
    return point.expectations["number"].real.max()


def never(point):
    raise ValueError("not defined here")


def pair(point):
    raise ValueError("not defined here")


def sometimes(point):
    if point.parameters["f0"] > 0.25:
        raise ValueError("not defined here")
    return 1.0
"""


@pytest.mark.parametrize(
    "change",
    [
        None,
        "nan metric",
        "nan grid",
        "filled metric",
        "filled grid",
        "filled failed point",
        "dropped empty grid",
        "dropped empty array grid",
        "dropped both copies",
        "malformed metric",
        "numeric string metric",
        "string grid",
        "object grid",
        "extra grid",
        "nan point",
        "reshaped point",
    ],
)
def test_integrity_compares_every_grid_cell_with_its_point(tmp_path, runner_repository, change):
    """Points 0 and 1 finish, point 2 fails; `sometimes` is missing at point 1, `never` at all."""
    from test_sweep import failing_sweep

    from entanglix.runner import _digest, publish_toml

    path, _ = failing_sweep(tmp_path, runner_repository, (2,))
    (tmp_path / "quantities.py").write_text(GRID_TROUBLE)
    base = _load_record(tmp_path / "simulate.toml")
    base["quantities"] = {name: python(name) for name in ("peak", "never", "sometimes")}
    base["quantities"]["pair"] = python("pair", shape=[2])
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    document = _load_record(path)
    document["axes"][0]["values"] = [0.2, 0.3, 0.25]
    path.write_text(tomli_w.dumps(document))
    run = Path(sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)["path"])
    result = _load_record(run / "result.toml")
    output = run / "artifacts/output.npz"
    with np.load(output) as archive:
        grids = {name: np.array(archive[name]) for name in archive.files}
    if change == "nan metric":
        result["metrics"]["excited"][0] = float("nan")
    elif change == "nan grid":
        grids["observable.excited"][0] = np.nan
    elif change == "filled metric":
        result["metrics"]["sometimes"][1] = 1.0
    elif change == "filled grid":
        grids["quantity.never"][0] = 1.0
    elif change == "filled failed point":
        grids["observable.excited"][2] = 0.5
    elif change == "dropped empty grid":
        del grids["quantity.never"]
    elif change == "dropped empty array grid":
        del grids["quantity.pair"]
    elif change == "dropped both copies":
        del grids["quantity.never"], result["metrics"]["never"]
    elif change == "malformed metric":
        result["metrics"]["peak"] = ["a", "b", "c"]
    elif change == "numeric string metric":
        result["metrics"]["excited"] = [str(value) for value in result["metrics"]["excited"]]
    elif change == "string grid":
        grids["observable.excited"] = grids["observable.excited"].astype(str)
    elif change == "object grid":
        grids["observable.excited"] = grids["observable.excited"].astype(object)
    elif change == "extra grid":
        grids["quantity.invented"] = np.ones(3)
    np.savez(output, **grids)
    point = run / "artifacts/points/000000/output.npz"
    if change in {"nan point", "reshaped point"}:
        with np.load(point) as archive:
            arrays = {name: np.array(archive[name]) for name in archive.files}
        if change == "nan point":
            arrays["observable.excited"][-1] = np.nan
        else:
            arrays["quantity.peak"] = np.ones(1)
        np.savez(point, **arrays)
    result["artifacts"]["output"]["sha256"] = _digest(output.read_bytes())
    result["artifacts"]["point_0_output"]["sha256"] = _digest(point.read_bytes())
    publish_toml(run / "result.toml", result, replace=True)
    [check] = check_report(run, ("integrity",), runner_repository)
    assert check["outcome"] == ("pass" if change is None else "fail")


def test_a_dynamic_function_receives_the_whole_trajectory(tmp_path, runner_repository):
    path, grid = sweep_files(tmp_path, axes=1)
    del grid["store"]
    path.write_text(tomli_w.dumps(grid))
    (tmp_path / "quantities.py").write_text(TRAJECTORY)
    base = _load_record(tmp_path / "simulate.toml")
    base["quantities"] = {"times": python("times"), "peak": python("peak")}
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(base))
    run = Path(sweep(path, runs_root=tmp_path / "runs", repository=runner_repository)["path"])
    result = read_run(run)["result"]
    assert result["metrics"]["times"] == [3.0, 3.0] and result["metrics"]["peak"] == [1.0, 1.0]
    with np.load(run / "artifacts/points/000000/output.npz") as archive:
        assert "final_state" in archive.files and "states" not in archive.files
    assert check_report(run, ("integrity",), runner_repository)[0]["outcome"] == "pass"


@pytest.mark.parametrize(
    "target",
    [
        "states",
        "times_ns",
        "expectations['n']",
        "operators['lower']",
        "parameters['EJ']",
        "operators['mine']",
    ],
)
def test_a_function_receives_read_only_data(target):
    definition = PythonQuantity(kind="python", file="f.py", function="f")
    data = trajectory(
        load_system(EXAMPLES / "two-level/system.toml"),
        np.array([0.0, 1.0]),
        np.zeros((2, 2, 2)),
        {"n": np.zeros(2)},
    )
    change = (
        f"point.{target} = 1" if target.endswith(("'EJ']", "'mine']")) else f"point.{target}[0] = 1"
    )
    content = f"def f(point):\n    {change}\n    return 0\n".encode()
    arrays, [missing] = evaluate({"value": definition}, data, {"f.py": content})
    assert arrays == {}
    assert "read-only" in missing["reason"] or "does not support item" in missing["reason"]


def test_a_function_cannot_reach_the_model_a_later_point_reuses():
    path = EXAMPLES / "readout/system.toml"
    loader = SystemLoader({"EJ"})
    data = solve_spectrum(loader.load(path, parameters={"EJ": 12.0}), 3, {})
    # Every array is a read-only view, and no model, factor, basis or HilbertSpace is given.
    assert set(vars(data)) == {
        "dimensions",
        "subsystem_ids",
        "parameters",
        "operators",
        "levels",
        "energies_ghz",
        "vectors",
        "overlaps",
        "factors",
        "bare_energies_ghz",
        "assignments",
        "method",
    }
    arrays = [data.energies_ghz, data.vectors, data.overlaps]
    arrays += [*data.operators.values(), *data.bare_energies_ghz]
    assert not any(array.flags.writeable for array in arrays)
    content = b"""
def f(point):
    for name in ("operator_factors", "hamiltonian_terms", "system", "hilbert_space"):
        assert not hasattr(point, name)
    for array in [*point.operators.values(), *point.bare_energies_ghz]:
        try:
            array[:] = 0
        except ValueError:
            continue
        raise AssertionError("written")
    return 1.0
"""
    definition = PythonQuantity(kind="python", file="f.py", function="f")
    arrays, unavailable = evaluate({"value": definition}, data, {"f.py": content})
    assert unavailable == [] and arrays["quantity.value"] == 1
    # The next point reuses the resonator, as its values are unchanged.
    later = loader.load(path, parameters={"EJ": 15.0})
    fresh = load_system(path, parameters={"EJ": 15.0})
    for name in fresh.operators:
        np.testing.assert_allclose(later.operators[name], fresh.operators[name], atol=1e-12)
    np.testing.assert_allclose(later.hamiltonian_ghz, fresh.hamiltonian_ghz, atol=1e-10)
    for first, second in zip(
        later.product_basis.energies_ghz, fresh.product_basis.energies_ghz, strict=True
    ):
        np.testing.assert_allclose(first, second, atol=1e-10)


def symmetric_circuit(tmp_path):
    """Two equal uncoupled modes, whose first excited states are degenerate."""
    document = tomllib.loads((EXAMPLES / "two-mode-circuit/system.toml").read_text())
    branches = document["model"]["branches"]
    branches[2]["josephson_energy"] = branches[0]["josephson_energy"]
    branches[3]["capacitance"] = branches[1]["capacitance"]
    document["model"]["branches"] = branches[:4]
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    return load_system(tmp_path / "system.toml")


@pytest.mark.parametrize("ordering", ["LX", "BE"])
def test_labels_and_vectors_of_a_circuit_are_one_eigensystem(tmp_path, ordering):
    system = symmetric_circuit(tmp_path)
    definitions = {
        "labels": DressedLabels(kind="dressed_labels", ordering=ordering),
        "kerr": CrossKerr(kind="cross_kerr", subsystems=["group0", "group1"], ordering=ordering),
    }
    spectrum = solve_spectrum(system, 6, definitions)
    assert spectrum.energies_ghz[1] == pytest.approx(spectrum.energies_ghz[2], abs=1e-9)
    for label in ((0, 1), (1, 0), (1, 1)):
        # The stored vector of the assigned state is that bare state, degenerate or not.
        assert spectrum.match(label, ordering)[1] == pytest.approx(1, abs=1e-9)
    arrays, unavailable = evaluate(definitions, spectrum, {})
    assert unavailable == [] and arrays["overlap.labels"] == pytest.approx(1, abs=1e-9)
    assert arrays["quantity.kerr"] == pytest.approx(0, abs=1e-9)
    # The vectors are in the basis of the operators, and the overlaps in the group basis.
    np.testing.assert_allclose(
        system.hamiltonian_ghz @ spectrum.vectors,
        spectrum.vectors * spectrum.energies_ghz,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        system.product_basis.vectors @ spectrum.vectors, spectrum.overlaps, atol=1e-9
    )


def test_a_failed_lookup_leaves_the_rest_of_the_point(monkeypatch):
    system = load_system(EXAMPLES / "readout/system.toml")

    def fail(*args, **kwargs):
        raise ValueError("no complete eigensystem")

    monkeypatch.setattr(type(system.hilbert_space()), "generate_lookup", fail)
    definitions = {
        "branch": DressedLabels(kind="dressed_labels", ordering="LX"),
        "chi": DispersiveShift(kind="dispersive_shift", qubit="q", resonator="r"),
    }
    spectrum = solve_spectrum(system, 5, definitions)
    arrays, [missing] = evaluate(definitions, spectrum, {})
    assert missing == {
        "quantity": "branch",
        "reason": "LX labels failed: no complete eigensystem",
    }
    assert arrays["quantity.chi"] == pytest.approx(-0.0005591160933464678, abs=1e-10)


def test_a_built_in_quantity_uses_only_the_runs_levels():
    system = load_system(EXAMPLES / "readout/system.toml")
    definitions = {"chi": DispersiveShift(kind="dispersive_shift", qubit="q", resonator="r")}
    assert evaluate(definitions, solve_spectrum(system, 5, definitions), {})[1] == []
    spectrum = solve_spectrum(system, 4, definitions)
    arrays, [missing] = evaluate(definitions, spectrum, {})
    assert arrays == {}
    assert missing["reason"] == "(1, 1) is dressed state 4, outside the run's 4 levels"
    # A function sees the whole spectrum.
    assert spectrum.dressed_index((1, 1)) == 4
