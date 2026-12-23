"""Systems that differ only in values: in-place updates against freshly built models."""

import functools
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w

from entanglix import models, protocols
from entanglix.models import SpecError, SystemLoader, check_values, load_system
from entanglix.protocols.control import compile_control, load_control
from entanglix.protocols.simulate import compile_simulation, simulate
from entanglix.protocols.sweep import compile_sweep, load_sweep, sweep

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def ref(name):
    return {"parameter": name}


def declared(value, unit):
    return {"value": value, "unit": unit}


def write(directory, document, **files):
    path = directory / "system.toml"
    path.write_text(tomli_w.dumps(document))
    for name, content in files.items():
        (directory / f"{name}.toml").write_text(tomli_w.dumps(content))
    return path


def transmon_pair():
    """Two capacitively coupled transmons as one hierarchical circuit, at nonzero offsets."""
    document = tomllib.loads((EXAMPLES / "two-mode-circuit/system.toml").read_text())
    document["parameters"] = {
        "EJ": declared(15.0, "GHz"),
        "C": declared(60.0, "fF"),
        "ng": declared(0.1, "dimensionless"),
    }
    branches = document["model"]["branches"]
    branches[0]["josephson_energy"] = ref("EJ")
    branches[1]["capacitance"] = ref("C")
    document["model"]["offset_charges"] = {"1": ref("ng"), "2": 0.2}
    return document


def fluxonium(identifier="fluxonium"):
    document = tomllib.loads((EXAMPLES / "fluxonium/system.toml").read_text())
    document["id"] = identifier
    document["parameters"] = {
        "EJ": declared(5.7, "GHz"),
        "EC": declared(1.2, "GHz"),
        "EL": declared(0.4, "GHz"),
        "phi": declared(0.2, "Phi0"),
    }
    junction, inductor = document["model"]["branches"]
    junction.update(josephson_energy=ref("EJ"), charging_energy=ref("EC"))
    inductor["inductive_energy"] = ref("EL")
    document["model"]["external_fluxes"] = [{"branch": "inductor", "value": ref("phi")}]
    return document


def fluxonium_pair():
    """Two extended coordinates in one hierarchy, each group with its own flux loop."""

    def branch(identifier, kind, nodes, **values):
        return {"id": identifier, "kind": kind, "nodes": nodes, **values}

    return {
        "format_version": "0.2.0",
        "id": "fluxonium_pair",
        "units": {"energy": "GHz", "time": "ns"},
        "parameters": {
            "EJ": declared(5.0, "GHz"),
            "EL": declared(0.6, "GHz"),
            "C": declared(2.0, "fF"),
            "phi": declared(0.4, "Phi0"),
        },
        "model": {
            "kind": "circuit",
            "nodes": [0, 1, 2],
            "ground": 0,
            "offset_charges": {},
            "transformation": [[1.0, 0.0], [0.0, 1.0]],
            "branches": [
                branch(
                    "j1",
                    "JJ",
                    [0, 1],
                    josephson_energy=ref("EJ"),
                    charging_energy=declared(1.0, "GHz"),
                ),
                branch("l1", "L", [0, 1], inductive_energy=ref("EL")),
                branch(
                    "j2",
                    "JJ",
                    [0, 2],
                    josephson_energy=declared(4.5, "GHz"),
                    charging_energy=declared(1.1, "GHz"),
                ),
                branch("l2", "L", [0, 2], inductive_energy=declared(0.7, "GHz")),
                branch("c", "C", [1, 2], capacitance=ref("C")),
            ],
            "external_fluxes": [
                {"branch": "l1", "value": ref("phi")},
                {"branch": "l2", "value": 0.3, "unit": "Phi0"},
            ],
        },
        "truncation": {
            "cutoffs": {"theta1": 40, "theta2": 40},
            "hierarchy": [[1], [2]],
            "hierarchy_levels": [8, 8],
        },
    }


def composite():
    """Two subsystems sharing one circuit file, a constructor, and a swept coefficient."""
    return {
        "format_version": "0.2.0",
        "id": "composite",
        "units": {"energy": "GHz", "time": "ns"},
        "parameters": {
            "g": declared(0.05, "GHz"),
            "EJt": declared(12.0, "GHz"),
            "ngt": declared(0.1, "dimensionless"),
        },
        "model": {
            "kind": "composite",
            "subsystems": [
                {"id": "a", "source": "leaf.toml"},
                {"id": "b", "source": "leaf.toml"},
                {
                    "id": "t",
                    "kind": "transmon",
                    "josephson_energy": ref("EJt"),
                    "charging_energy": declared(0.3, "GHz"),
                    "ng": ref("ngt"),
                    "cutoff": 15,
                    "retained_levels": 3,
                },
            ],
            "interactions": [
                {"coefficient": ref("g"), "factors": ["a.charge", "b.charge"]},
                {"coefficient": ref("g"), "factors": ["b.charge", "t.charge"]},
            ],
        },
    }


def vectors(held):
    """A circuit's model basis in its construction basis: the product of its groups' states."""
    return functools.reduce(np.kron, held.vectors)


def build(path, parameters=None, loader=None):
    loader = loader or SystemLoader()
    return loader.load(path, parameters=parameters), loader._held[""]


def assert_equal(updated, fresh, atol=1e-8):
    """Same energies, states and operators, up to one phase per level."""
    (model, leaf), (reference, reference_leaf) = updated, fresh
    assert model.provenance == reference.provenance
    assert model.dimensions == reference.dimensions
    overlaps = np.diag(vectors(reference_leaf).conj().T @ vectors(leaf))
    np.testing.assert_allclose(abs(overlaps), 1, atol=atol)
    phases = overlaps / abs(overlaps)
    np.testing.assert_allclose(
        model.hamiltonian_ghz.full(),
        phases.conj()[:, None] * reference.hamiltonian_ghz.full() * phases,
        atol=atol,
    )
    assert model.operators.keys() == reference.operators.keys()
    for name, operator in reference.operators.items():
        np.testing.assert_allclose(
            model.operators[name].full(),
            phases.conj()[:, None] * operator.full() * phases,
            atol=atol,
        )


CIRCUITS = {
    "transmon_pair": (
        transmon_pair,
        [{"EJ": 12.0}, {"C": 75.0, "ng": -0.3}, {"ng": 0.25}, {"EJ": 18.0, "C": 45.0}, {}],
    ),
    "fluxonium": (
        fluxonium,
        [{"phi": -0.3}, {"EL": 0.8, "EC": 1.0}, {"EJ": 4.0, "phi": 0.1}, {"EC": 1.4}, {}],
    ),
    "fluxonium_pair": (
        fluxonium_pair,
        [{"phi": 0.1}, {"EL": 0.9}, {"C": 3.5, "EJ": 6.0}, {"phi": -0.2, "EL": 0.4}, {}],
    ),
}


@pytest.mark.parametrize("name", CIRCUITS)
def test_updated_circuit_equals_a_fresh_one_in_any_order(tmp_path, name):
    document, steps = CIRCUITS[name]
    path = write(tmp_path, document())
    loader = SystemLoader({key for step in steps for key in step})
    for step in [*steps, *reversed(steps)]:
        assert_equal(build(path, step, loader), build(path, step))


def test_diagonal_charge_keeps_its_sign_under_an_offset_update(tmp_path):
    path = write(tmp_path, transmon_pair())
    loader = SystemLoader({"ng", "EJ"})
    for offset in (0.3, -0.3, 0.15):
        values = {"ng": offset, "EJ": 1.0}
        updated = loader.load(path, parameters=values)
        diagonal = np.diag(updated.operators["node1.charge"].full()).real
        reference = np.diag(
            load_system(path, parameters=values).operators["node1.charge"].full()
        ).real
        assert abs(diagonal[0]) > 1e-3 and np.sign(diagonal[0]) == -np.sign(offset)
        np.testing.assert_allclose(diagonal, reference, atol=1e-9)


def test_degenerate_levels_span_the_same_subspace(tmp_path):
    document = transmon_pair()
    branches = document["model"]["branches"]
    branches[2].update(josephson_energy=ref("EJ"))
    branches[3]["capacitance"] = ref("C")
    branches[4]["capacitance"] = declared(1e-9, "fF")
    document["model"]["offset_charges"] = {"1": ref("ng"), "2": ref("ng")}
    path = write(tmp_path, document)
    loader = SystemLoader({"EJ", "C", "ng"})
    build(path, {"EJ": 10.0, "C": 50.0}, loader)
    values = {"EJ": 14.0, "C": 65.0}
    spans = []
    for model, leaf in (build(path, values, loader), build(path, values)):
        energies, states = np.linalg.eigh(model.hamiltonian_ghz.full())
        assert energies[2] - energies[1] < 1e-8 < energies[1] - energies[0]
        spans.append(vectors(leaf) @ states[:, 1:3])
    ours, theirs = spans
    np.testing.assert_allclose(ours @ ours.conj().T, theirs @ theirs.conj().T, atol=1e-6)


COMPOSITE_STEPS = [
    {"a.EJ": 4.0},
    {"b.EJ": 7.0, "b.phi": 0.35, "g": 0.02},
    {"EJt": 9.0, "a.EC": 1.0},
    {"ngt": -0.2},
    {"g": 0.08},
    {},
]


def test_updated_composite_equals_a_fresh_one(tmp_path):
    path = write(tmp_path, composite(), leaf=fluxonium("leaf"))
    loader = SystemLoader({key for step in COMPOSITE_STEPS for key in step})
    for step in [*COMPOSITE_STEPS, *reversed(COMPOSITE_STEPS)]:
        model, fresh = loader.load(path, parameters=step), load_system(path, parameters=step)
        assert model.provenance == fresh.provenance
        np.testing.assert_allclose(
            np.linalg.eigvalsh(model.hamiltonian_ghz.full()),
            np.linalg.eigvalsh(fresh.hamiltonian_ghz.full()),
            atol=1e-9,
        )
        # One phase per subsystem level relates every operator of that subsystem.
        for axis, owner in enumerate(model.subsystem_ids):
            names = [name for name in model.operators if name.startswith(f"{owner}.")]
            charge = model.operator_terms[f"{owner}.charge"][0].factors[axis]
            reference = fresh.operator_terms[f"{owner}.charge"][0].factors[axis]
            phases = np.ones(len(charge), dtype=complex)
            for level in range(1, len(charge)):
                ratio = charge[level - 1, level] / reference[level - 1, level]
                phases[level] = phases[level - 1] * ratio / abs(ratio)
            for name in names:
                [ours], [theirs] = model.operator_terms[name], fresh.operator_terms[name]
                np.testing.assert_allclose(
                    ours.factors[axis],
                    phases.conj()[:, None] * theirs.factors[axis] * phases,
                    atol=1e-8,
                )


def counted(monkeypatch):
    """Count circuit builds and diagonalizations, constructor builds and composite assemblies."""
    counts = {"build": 0, "solve": 0, "constructor": 0, "assembly": 0}

    def wrap(owner, name, key):
        original = getattr(owner, name)

        def counting(*args, **kwargs):
            counts[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, counting)

    wrap(models._Circuit, "_build", "build")
    wrap(models._Circuit, "_solve", "solve")
    wrap(models, "_construct_named_subsystem", "constructor")
    wrap(models, "_construct_composite", "assembly")
    return counts


def test_only_a_changed_subsystem_is_diagonalized(tmp_path, monkeypatch):
    path = write(tmp_path, composite(), leaf=fluxonium("leaf"))
    counts = counted(monkeypatch)
    loader = SystemLoader({"a.EJ", "g", "EJt"})

    def change(**parameters):
        before = dict(counts)
        loader.load(path, parameters=parameters)
        return {key: counts[key] - before[key] for key in counts}

    def made(build, solve, constructor):
        return {"build": build, "solve": solve, "constructor": constructor, "assembly": 1}

    assert change() == made(2, 2, 1)
    assert change(g=0.1) == made(0, 0, 0)
    assert change(**{"a.EJ": 4.0}) == made(0, 1, 0)
    # Back to a's declared value, and a new transmon.
    assert change(EJt=10.0) == made(0, 1, 1)
    # A parameter not declared as varied is not a symbol: its circuit is built again.
    assert change(**{"EJt": 10.0, "b.EC": 1.0}) == made(1, 1, 0)


def test_a_failed_update_is_followed_by_a_fresh_build(tmp_path, monkeypatch):
    path = write(tmp_path, fluxonium_pair())
    counts = counted(monkeypatch)
    loader = SystemLoader({"EJ", "phi"})
    build(path, {"EJ": 4.0}, loader)
    solve = models._Circuit._solve

    def failing(self):
        raise np.linalg.LinAlgError("injected")

    monkeypatch.setattr(models._Circuit, "_solve", failing)
    with pytest.raises(SpecError, match="injected"):
        build(path, {"EJ": 7.0, "phi": 0.1}, loader)
    monkeypatch.setattr(models._Circuit, "_solve", solve)
    values = {"EJ": 5.5, "phi": 0.3}
    before = counts["build"]
    updated = build(path, values, loader)
    assert counts["build"] == before + 1
    assert_equal(updated, build(path, values))


def test_offset_references_need_a_dimensionless_parameter(tmp_path):
    document = transmon_pair()
    literal = load_system(write(tmp_path, document))
    document["model"]["offset_charges"] = {"1": 0.1, "2": 0.2}
    numeric = load_system(write(tmp_path, document))
    np.testing.assert_array_equal(literal.hamiltonian_ghz.full(), numeric.hamiltonian_ghz.full())
    assert literal.provenance["node_offsets"] == {"1": 0.1, "2": 0.2}
    document["model"]["offset_charges"] = {"1": ref("ng"), "2": 0.2}
    document["parameters"]["ng"]["unit"] = "GHz"
    with pytest.raises(SpecError, match="offset_charges.1: expected dimensionless"):
        load_system(write(tmp_path, document))


def test_qualified_names_reach_one_subsystem_of_a_shared_file(tmp_path):
    path = write(tmp_path, composite(), leaf=fluxonium("leaf"))
    changed = load_system(path, parameters={"a.EJ": 4.0})
    # The same model with a's values written in its own file.
    separate = tmp_path / "separate"
    separate.mkdir()
    document, leaf = composite(), fluxonium("leaf")
    leaf["parameters"]["EJ"]["value"] = 4.0
    document["model"]["subsystems"][0]["source"] = "own.toml"
    reference = load_system(write(separate, document, leaf=fluxonium("leaf"), own=leaf))
    np.testing.assert_array_equal(changed.hamiltonian_ghz.full(), reference.hamiltonian_ghz.full())
    subsystems = changed.provenance["subsystems"]
    assert subsystems["a"]["parameters"]["EJ"]["value"] == 4.0
    assert subsystems["b"]["parameters"]["EJ"]["value"] == 5.7
    for name in ("a.unknown", "c.EJ", "t.EJ"):
        with pytest.raises(ValueError, match=f"finite declared parameter: {name}"):
            load_system(path, parameters={name: 1.0})
    with pytest.raises(ValueError, match="finite declared parameter: a.EJ"):
        load_system(path, parameters={"a.EJ": float("nan")})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d, leaf: leaf["parameters"]["EJ"].update(value=-1.0), "positive finite"),
        (lambda d, leaf: leaf["parameters"]["EC"].update(unit="fF"), "expected GHz"),
        (lambda d, leaf: d["parameters"]["g"].update(unit="ns"), "expected GHz"),
        (lambda d, leaf: d["parameters"].pop("ngt"), "unknown parameter 'ngt'"),
        (lambda d, leaf: d["parameters"]["EJt"].update(value=0.0), "positive finite"),
        (
            lambda d, leaf: d.update(
                dissipators=[
                    {"id": "loss", "factors": ["t.charge"], "rate": declared(-0.1, "1/ns")}
                ]
            ),
            "rate must be nonnegative",
        ),
    ],
)
def test_values_are_checked_without_building(tmp_path, monkeypatch, change, message):
    document, leaf = composite(), fluxonium("leaf")
    check_values(write(tmp_path, document, leaf=leaf))
    change(document, leaf)
    monkeypatch.setattr(models, "_scqubits", lambda: pytest.fail("a model was built"))
    with pytest.raises(SpecError, match=message):
        check_values(write(tmp_path, document, leaf=leaf))


def sweep_files(directory):
    """A spectrum sweep over one subsystem of a shared file, which the base also overrides."""
    write(directory, composite(), leaf=fluxonium("leaf"))
    spec = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "kind": "spectrum",
        "levels": 4,
        "parameters": {"a.EJ": 5.0, "b.phi": 0.1, "g": 0.05},
    }
    (directory / "simulate.toml").write_text(tomli_w.dumps(spec))
    grid = {
        "format_version": "0.2.0",
        "base": "simulate.toml",
        "axes": [
            {"id": "ej", "target": "parameters.a.EJ", "values": [4.0, 5.0, 6.5]},
            {"id": "g", "target": "parameters.g", "values": [0.0, 0.1]},
        ],
    }
    path = directory / "sweep.toml"
    path.write_text(tomli_w.dumps(grid))
    return path


def compiled(path, target, monkeypatch=None):
    """The frozen sweep; with ``monkeypatch``, this process then reads the gate's handover."""
    target.mkdir()
    gate = compile_sweep(path, target, [], EXAMPLES.parent)
    if monkeypatch is not None:
        monkeypatch.setenv("ENTANGLIX_SUBSYSTEMS", gate["subsystems"])
    return target


def test_a_sweep_solves_its_base_once_and_builds_a_varied_circuit_once(tmp_path, monkeypatch):
    path = sweep_files(tmp_path)
    counts = counted(monkeypatch)
    frozen = compiled(path, tmp_path / "compiled", monkeypatch)
    # Submission: the base with its overrides; no point is built.
    assert counts == {"build": 2, "solve": 2, "constructor": 1, "assembly": 1}
    for key in counts:
        counts[key] = 0
    loaded = load_sweep(frozen, loader=protocols.handed_over())
    assert counts == {"build": 0, "solve": 0, "constructor": 0, "assembly": 1}
    energies = [np.linalg.eigvalsh(point.system.hamiltonian_ghz.full()) for point in loaded.points]
    # Only a's circuit varies: built at the first point, then solved at each change of its EJ.
    assert counts == {"build": 1, "solve": 3, "constructor": 0, "assembly": 7}
    assert len(loaded.points) == len(energies) == 6
    for index, (ej, g) in enumerate((ej, g) for ej in (4.0, 5.0, 6.5) for g in (0.0, 0.1)):
        fresh = load_system(tmp_path / "system.toml", parameters={"a.EJ": ej, "b.phi": 0.1, "g": g})
        np.testing.assert_allclose(
            energies[index], np.linalg.eigvalsh(fresh.hamiltonian_ghz.full()), atol=1e-9
        )


def simulated(directory, document, **parameters):
    """A frozen spectrum of a system, its overrides applied, and its gate's record."""
    write(directory, document, leaf=fluxonium("leaf"))
    spec = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "kind": "spectrum",
        "levels": 4,
        "parameters": parameters,
    }
    (directory / "simulate.toml").write_text(tomli_w.dumps(spec))
    (directory / "compiled").mkdir()
    gate = compile_simulation(
        directory / "simulate.toml", directory / "compiled", [], EXAMPLES.parent
    )
    return directory / "compiled/system.toml", gate


@pytest.mark.parametrize("name", ["composite", "fluxonium", "transmon_pair"])
def test_a_job_reuses_what_its_gate_solved(tmp_path, monkeypatch, name):
    document = {"composite": composite, "fluxonium": fluxonium, "transmon_pair": transmon_pair}[
        name
    ]()
    parameters = {"a.EJ": 5.0, "g": 0.05} if name == "composite" else {"EJ": 5.0}
    counts = counted(monkeypatch)
    frozen, gate = simulated(tmp_path, document, **parameters)
    # The overrides are applied before the one build.
    assert counts["build"] == counts["solve"] == (2 if name == "composite" else 1)
    monkeypatch.setenv("ENTANGLIX_SUBSYSTEMS", gate["subsystems"])
    before = {key: counts[key] for key in ("build", "solve", "constructor")}
    model = protocols.handed_over().load(frozen)
    assert before == {key: counts[key] for key in before}
    fresh = load_system(frozen)
    assert model.provenance == fresh.provenance
    np.testing.assert_allclose(
        np.linalg.eigvalsh(model.hamiltonian_ghz.full()),
        np.linalg.eigvalsh(fresh.hamiltonian_ghz.full()),
        atol=1e-9,
    )
    # A changed value is never taken from the handover.
    content = tomllib.loads(frozen.read_text())
    parameter = content["parameters"]["g" if name == "composite" else "EJ"]
    parameter["value"] *= 1.1
    changed = tomli_w.dumps(content).encode()
    np.testing.assert_allclose(
        np.linalg.eigvalsh(
            protocols.handed_over().load(frozen, content=changed).hamiltonian_ghz.full()
        ),
        np.linalg.eigvalsh(load_system(frozen, content=changed).hamiltonian_ghz.full()),
        atol=1e-9,
    )


def test_a_changed_handover_is_refused(tmp_path, monkeypatch):
    _, gate = simulated(tmp_path, fluxonium())
    monkeypatch.setenv("ENTANGLIX_SUBSYSTEMS", gate["subsystems"])
    path = Path(gate["subsystems"].partition(":")[2])
    path.write_bytes(path.read_bytes() + b"#")
    with pytest.raises(ValueError, match="solved subsystems changed after launch validation"):
        protocols.handed_over()


@pytest.mark.parametrize("workers", [None, 1, 2])
def test_a_launch_builds_its_circuits_once(tmp_path, monkeypatch, runner_repository, workers):
    """A simulation, or a sweep over a composite's coupling, on one process or two workers."""
    source = runner_repository / "src/entanglix/models.py"
    marker = "    def _build(self, spec: SystemSpec) -> None:\n"
    text = source.read_text()
    assert marker in text
    source.write_text(
        text.replace(
            marker,
            marker
            + "        import os, sys\n"
            + '        with open(os.environ["BUILD_LOG"], "a") as log:\n'
            + '            log.write(f"{sys.argv[1]}\\n")\n',
        )
    )
    monkeypatch.setenv("BUILD_LOG", str(tmp_path / "builds.log"))
    path = sweep_files(tmp_path)
    grid = tomllib.loads(path.read_text())
    grid["axes"] = grid["axes"][1:]
    path.write_text(tomli_w.dumps({**grid, "workers": workers or 1}))
    launch, protocol = (sweep, path) if workers else (simulate, tmp_path / "simulate.toml")
    launched = launch(protocol, runs_root=tmp_path / "runs", repository=runner_repository)
    assert launched["status"] == "completed"
    # Both circuits, by the gate alone.
    assert (tmp_path / "builds.log").read_text().split() == ["check", "check"]


def test_frozen_points_hold_their_own_copy_of_a_shared_file(tmp_path):
    frozen = compiled(sweep_files(tmp_path), tmp_path / "compiled")
    for index, ej in ((0, 4.0), (2, 5.0), (5, 6.5)):
        point = frozen / "points" / f"{index:06d}"
        sources = {
            item["id"]: item.get("source")
            for item in tomllib.loads((point / "system.toml").read_text())["model"]["subsystems"]
        }
        assert sources == {"a": "subsystem-0.toml", "b": "subsystem-1.toml", "t": None}
        a, b = (tomllib.loads((point / sources[name]).read_text()) for name in "ab")
        assert a["parameters"]["EJ"]["value"] == ej and a["parameters"]["phi"]["value"] == 0.2
        assert b["parameters"]["EJ"]["value"] == 5.7 and b["parameters"]["phi"]["value"] == 0.1
    # A replay compiles the frozen base again, whose copies are no longer shared.
    again = compiled(frozen / "sweep.toml", tmp_path / "again")
    for name in ("system.toml", "subsystem-0.toml", "subsystem-1.toml", "plan.toml"):
        for index in range(6):
            place = Path("points") / f"{index:06d}" / name
            assert (frozen / place).read_bytes() == (again / place).read_bytes()


@pytest.mark.parametrize(
    ("target", "value", "message"),
    [
        ("parameters.a.EJ", -1.0, "positive finite"),
        ("parameters.a.unknown", 1.0, "declared scalar"),
        ("parameters.a.b.EJ", 1.0, "unsupported sweep target"),
    ],
)
def test_submission_refuses_a_point_its_values_decide(tmp_path, target, value, message):
    path = sweep_files(tmp_path)
    grid = tomllib.loads(path.read_text())
    grid["axes"][0].update(target=target, values=[4.0, value])
    path.write_text(tomli_w.dumps(grid))
    with pytest.raises(ValueError, match=message):
        compiled(path, tmp_path / "compiled")


def test_a_point_is_refused_if_its_frozen_files_change_after_loading(tmp_path):
    frozen = compiled(sweep_files(tmp_path), tmp_path / "compiled")
    loaded = load_sweep(frozen)
    leaf = frozen / "points/000002/subsystem-0.toml"
    leaf.write_bytes(leaf.read_bytes() + b"\n")
    assert loaded.points[1]
    with pytest.raises(ValueError, match="frozen point 2 plan digest changed"):
        loaded.points[2]


def test_one_load_reads_a_shared_file_once(tmp_path, monkeypatch):
    path = write(tmp_path, composite(), leaf=fluxonium("leaf"))
    authored = (tmp_path / "leaf.toml").read_bytes()
    expected = load_system(path, parameters={"a.EJ": 5.0}).hamiltonian_ghz.full()
    override = protocols.override_parameters

    def change_after_reading(*args):
        result = override(*args)
        (tmp_path / "leaf.toml").write_bytes(authored.replace(b"EC", b"EX"))
        return result

    monkeypatch.setattr(protocols, "override_parameters", change_after_reading)
    files = {}
    loaded = SystemLoader().load(path, parameters={"a.EJ": 5.0}, files=files)
    np.testing.assert_array_equal(loaded.hamiltonian_ghz.full(), expected)
    assert files == {"system.toml": path.read_bytes(), "leaf.toml": authored}


def test_control_parameters_reach_a_referenced_subsystem(tmp_path, monkeypatch):
    for name in ("system.toml", "qubit.toml"):
        (tmp_path / name).write_bytes((EXAMPLES / "qubit-resonator" / name).read_bytes())
    authored = (tmp_path / "qubit.toml").read_bytes()
    changed = load_system(tmp_path / "qubit.toml", parameters={"EJ": 14.0})
    frequency = float((changed.hamiltonian_ghz[1, 1] - changed.hamiltonian_ghz[0, 0]).real)
    definition = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "parameters": {"q.EJ": 14.0},
        "frame": {"frequencies_ghz": {"q": frequency, "r": frequency}, "rwa": True},
        "channels": [
            {
                "id": "x",
                "drive": "charge_drive",
                "frequency_ghz": frequency,
                "phase_rad": 0.0,
                "amplitude_bound_ghz": 0.1,
            }
        ],
        "goal": {"kind": "unitary", "gate": "X", "subspace": [[1, 2]]},
        "pulse": {"kind": "zero_order", "T": 2.0, "seed": 7},
        "problem": {"template": "SmoothPulseProblem", "N": 5, "du_bound": 0.2},
        "solver": {"backend": "grape"},
    }
    path = tmp_path / "control.toml"
    path.write_text(tomli_w.dumps(definition))
    loaded = load_control(path)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    compile_control(path, frozen)
    leaf = tomllib.loads((frozen / "qubit.toml").read_text())
    assert leaf["parameters"]["EJ"]["value"] == 14.0
    assert (tmp_path / "qubit.toml").read_bytes() == authored
    # The frozen inputs give the same problem, so reruns and checks read the changed device.
    assert load_control(frozen / "control.toml").problem_bytes == loaded.problem_bytes
    # The digests are of the authored bytes the model was built from, not of a later file.
    load = SystemLoader.load

    def change_after_loading(self, *args, **kwargs):
        system = load(self, *args, **kwargs)
        (tmp_path / "qubit.toml").write_bytes(authored + b"\n")
        return system

    monkeypatch.setattr(SystemLoader, "load", change_after_loading)
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(ValueError, match="changed during compilation: qubit.toml"):
        compile_control(path, again)
