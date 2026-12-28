"""Physical-component references and separate basis/refinement evidence."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scqubits as scq
from scipy.constants import e, h, pi

from entanglix import models
from entanglix.cli import main
from entanglix.models import SpecError, hierarchy_problem, load_circuit, load_system
from entanglix.quantities import solve_spectrum

ROOT = Path(__file__).resolve().parents[1] / "examples"


def _variant(tmp_path, fixture: str, old: str, new: str) -> Path:
    source = tmp_path / "system.toml"
    source.write_text((ROOT / fixture / "system.toml").read_text().replace(old, new))
    return source


def test_lc_component_conversion_matches_resonance_formula():
    model = load_system(ROOT / "lc-circuit/system.toml")
    expected_ghz = 1 / (2 * pi * np.sqrt(80e-15 * 12e-9)) / 1e9
    energies = np.diag(model.hamiltonian_ghz.full()).real
    np.testing.assert_allclose(np.diff(energies), expected_ghz, rtol=1e-10)
    assert model.provenance["converted_branches"]["inductor"]["inductive_energy_ghz"] > 0
    assert {"charge", "phase"} <= model.operators.keys()


def test_harmonic_cutoff_keeps_retained_levels_below_spurious_state(tmp_path):
    expected_ghz = 1 / (2 * pi * np.sqrt(80e-15 * 12e-9)) / 1e9
    reason = "theta1 = 30 gives at most 14 usable levels; set theta1 to at least 31"
    with pytest.raises(SpecError, match=reason):
        load_system(_variant(tmp_path, "lc-circuit", "retained_levels = 6", "retained_levels = 15"))
    # The spurious state would leave the energies right and the top level's operators wrong.
    ladder = np.sqrt(np.arange(1, 14))
    for cutoff in (30, 29):
        boundary = load_system(
            _variant(
                tmp_path,
                "lc-circuit",
                "theta1 = 30 }\nretained_levels = 6",
                f"theta1 = {cutoff} }}\nretained_levels = 14",
            )
        )
        np.testing.assert_allclose(
            np.diff(np.diag(boundary.hamiltonian_ghz.full()).real), expected_ghz, rtol=1e-10
        )
        for name in ("phase", "charge"):
            steps = np.abs(np.diag(boundary.operators[name].full(), 1))
            np.testing.assert_allclose(steps / steps[0], ladder, rtol=1e-10)


def test_rounding_leaves_no_entries_where_symmetry_has_none(tmp_path):
    source = tmp_path / "system.toml"
    text = (ROOT / "lc-circuit/system.toml").read_text().replace("theta1 = 30", "theta1 = 120")
    source.write_text(text.replace("retained_levels = 6", "retained_levels = 50"))
    for terms in load_system(source).operator_terms.values():
        rows, columns = np.nonzero(terms[0].factors[0])
        assert set(rows - columns) == {-1, 1} and len(rows) == 98
    # A transmon's charge at ng = 0 joins states of opposite parity only.
    readout = load_system(ROOT / "readout/system.toml")
    rows, columns = np.nonzero(readout.operator_terms["q.charge"][0].factors[0])
    assert set((rows - columns) % 2) == {1}


def test_lc_operators_follow_node_orientation():
    model = load_system(ROOT / "lc-circuit/system.toml")
    ec = e**2 / (2 * h * 80e-15 * 1e9)
    el = (h / (2 * e * 2 * pi)) ** 2 / (12e-9 * h * 1e9)
    circuit = scq.Circuit.from_yaml_string(
        f"branches:\n- [C, 0, 1, {ec:.17g}]\n- [L, 0, 1, {el:.17g}]\n",
        truncated_dim=6,
        ext_basis="harmonic",
    )
    assert circuit.transformation_matrix[0, 0] == -1
    circuit.cutoff_ext_1 = 30
    _, vectors = circuit.eigensys(evals_count=6)
    # At a fixed basis, the independent circuit's projected operators should
    # agree to roundoff. The absolute floor also covers a zero operator.
    for name, raw in (("charge", -circuit.Q1_operator()), ("phase", -circuit.θ1_operator())):
        expected = vectors.conj().T @ raw @ vectors
        residual = np.linalg.norm(model.operators[name].full() - expected)
        assert residual <= max(1e-12 * np.linalg.norm(expected), 1e-12)


def test_scqubits_unit_setting_must_match_spec(monkeypatch):
    monkeypatch.setattr(scq, "get_units", lambda: "MHz")
    with pytest.raises(SpecError, match="scqubits units must be GHz"):
        load_system(ROOT / "lc-circuit/system.toml")


def test_fluxonium_circuit_spectrum_and_oriented_flux(tmp_path):
    model = load_system(ROOT / "fluxonium/system.toml")
    reference = scq.Fluxonium(EJ=5.7, EC=1.2, EL=0.4, flux=0.25, cutoff=60, truncated_dim=6)
    expected = reference.eigenvals(evals_count=6)
    # The separate circuit/constructor paths differ by 1.55e-8 GHz here.
    np.testing.assert_allclose(
        np.diag(model.hamiltonian_ghz.full()).real - model.hamiltonian_ghz[0, 0].real,
        expected - expected[0],
        atol=2e-8,
        rtol=0,
    )
    reversed_flux = load_system(_variant(tmp_path, "fluxonium", "value = 0.25", "value = -0.25"))
    np.testing.assert_allclose(
        np.diag(model.hamiltonian_ghz.full()),
        np.diag(reversed_flux.hamiltonian_ghz.full()),
        rtol=0,
        atol=2e-8,
    )
    assert model.operators["sin_phase"][0, 0].real > 0.1
    np.testing.assert_allclose(
        model.operators["sin_phase"][0, 0],
        -reversed_flux.operators["sin_phase"][0, 0],
        atol=2e-8,
    )
    assert [loop["branch"] for loop in model.provenance["oriented_loops"]] == ["inductor"]
    reversed_branch = load_system(
        _variant(
            tmp_path,
            "fluxonium",
            'id = "inductor"\nkind = "L"\nnodes = [0, 1]',
            'id = "inductor"\nkind = "L"\nnodes = [1, 0]',
        )
    )
    np.testing.assert_allclose(
        model.operators["sin_phase"][0, 0],
        -reversed_branch.operators["sin_phase"][0, 0],
        atol=2e-8,
    )


def test_extended_offset_is_dropped_and_reported_with_oriented_loop(tmp_path, capsys):
    source = _variant(
        tmp_path, "fluxonium", "offset_charges = {}", 'offset_charges = { "1" = 0.3 }'
    )
    baseline = load_system(ROOT / "fluxonium/system.toml")
    shifted = load_system(source)
    np.testing.assert_array_equal(shifted.hamiltonian_ghz.full(), baseline.hamiltonian_ghz.full())
    np.testing.assert_array_equal(
        shifted.operators["charge"].full(), baseline.operators["charge"].full()
    )
    assert shifted.provenance["coordinate_offsets"] == [0.0]
    assert shifted.provenance["dropped_offsets"] == {"theta1": 0.3}
    assert shifted.provenance["oriented_loops"] == [
        {"branch": "inductor", "nodes": [0, 1], "value": 0.25, "unit": "Phi0"}
    ]
    assert main(["validate", str(source)]) == 0
    output = capsys.readouterr().out
    assert "derived coordinate offset charges: [0.0]" in output
    assert "dropped extended-coordinate offsets: {'theta1': 0.3}" in output
    assert "closure branch inductor (0→1): 0.25 Phi0" in output
    assert "charge: n − ng in Cooper-pair units" in output
    assert "phase: extended-coordinate phase in radians" in output


def test_fluxonium_harmonic_cutoff_refines_independently_of_retained_levels(tmp_path):
    values = []
    sin_expectations = []
    for cutoff in (40, 60, 80):
        model = load_system(_variant(tmp_path, "fluxonium", "theta1 = 60", f"theta1 = {cutoff}"))
        energies = np.diag(model.hamiltonian_ghz.full()).real
        values.append(energies[:4] - energies[0])
        sin_expectations.append(model.operators["sin_phase"][0, 0].real)
    # The 40-state cutoff visibly fails; 60→80 changes energies and a signed
    # ground-state observable by much less than their declared fixture limits.
    assert np.max(np.abs(values[0] - values[1])) > 1e-5
    assert np.max(np.abs(values[1] - values[2])) <= 1e-5
    assert abs(sin_expectations[0] - sin_expectations[1]) > 1e-6
    assert abs(sin_expectations[1] - sin_expectations[2]) <= 1e-6
    larger = load_system(
        _variant(tmp_path, "fluxonium", "retained_levels = 6", "retained_levels = 8")
    )
    original = load_system(ROOT / "fluxonium/system.toml")
    np.testing.assert_allclose(
        np.diag(original.hamiltonian_ghz.full()),
        np.diag(larger.hamiltonian_ghz.full())[:6],
        rtol=0,
        atol=2e-8,
    )
    assert larger.dimensions == (8,) and original.dimensions == (6,)


def _lowest(model, count=6):
    """The lowest energies and states of a hierarchical circuit, solved from its groups."""
    energies, vectors = np.linalg.eigh(model.hamiltonian_ghz.full())
    return energies[:count], vectors[:, :count]


def _in_states(model, name, vectors):
    return vectors.conj().T @ model.operators[name].full() @ vectors


def test_two_mode_component_circuit_and_node_charge_reference(tmp_path):
    source = _variant(
        tmp_path,
        "two-mode-circuit",
        'offset_charges = { "1" = 0.0, "2" = 0.0 }',
        'offset_charges = { "1" = 0.2, "2" = -0.1 }',
    )
    model = load_system(source)
    ec1 = e**2 / (2 * h * 60e-15 * 1e9)
    ec2 = e**2 / (2 * h * 70e-15 * 1e9)
    ecc = e**2 / (2 * h * 2e-15 * 1e9)
    circuit = scq.Circuit.from_yaml_string(
        "branches:\n"
        "- [JJ, 0, 1, 15, 2]\n"
        f"- [C, 0, 1, {ec1:.17g}]\n"
        "- [JJ, 0, 2, 18, 2]\n"
        f"- [C, 0, 2, {ec2:.17g}]\n"
        f"- [C, 1, 2, {ecc:.17g}]\n",
        truncated_dim=6,
    )
    circuit.configure(transformation_matrix=np.eye(2, dtype=int))
    circuit.cutoff_n_1 = 10
    circuit.cutoff_n_2 = 10
    circuit.ng1 = -0.2
    circuit.ng2 = 0.1
    energies, vectors = circuit.eigensys(evals_count=6)
    ours, states = _lowest(model)
    np.testing.assert_allclose(ours, energies, rtol=0, atol=1e-8)
    for node, offset in ((1, 0.2), (2, -0.1)):
        expected = vectors.conj().T @ getattr(circuit, f"n{node}_operator")() @ vectors
        expected -= offset * np.eye(6)
        np.testing.assert_allclose(
            np.diag(_in_states(model, f"node{node}.charge", states)),
            np.diag(expected),
            rtol=0,
            atol=1e-8,
        )
    assert model.provenance["transformation"] == [[1.0, 0.0], [0.0, 1.0]]
    assert model.provenance["transformation_source"] == "authored"


def test_two_mode_cutoff_refinement(tmp_path):
    values = []
    # Cutoff 5 gives 11 charge states, too few for the example's 10 group levels.
    for cutoff in (6, 8, 10):
        model = load_system(
            _variant(
                tmp_path,
                "two-mode-circuit",
                "theta1 = 10, theta2 = 10",
                f"theta1 = {cutoff}, theta2 = {cutoff}",
            )
        )
        energies, _ = _lowest(model, 4)
        values.append(energies - energies[0])
    assert np.max(np.abs(values[0] - values[1])) > 1e-5
    assert np.max(np.abs(values[1] - values[2])) <= 1e-5


def _two_mode_reference(transformation, cutoff, offsets):
    ec1 = e**2 / (2 * h * 60e-15 * 1e9)
    ec2 = e**2 / (2 * h * 70e-15 * 1e9)
    ecc = e**2 / (2 * h * 2e-15 * 1e9)
    circuit = scq.Circuit.from_yaml_string(
        "branches:\n- [JJ, 0, 1, 15, 2]\n"
        f"- [C, 0, 1, {ec1:.17g}]\n"
        "- [JJ, 0, 2, 18, 2]\n"
        f"- [C, 0, 2, {ec2:.17g}]\n"
        f"- [C, 1, 2, {ecc:.17g}]\n",
        truncated_dim=6,
    )
    circuit.configure(transformation_matrix=np.array(transformation))
    circuit.cutoff_n_1 = cutoff
    circuit.cutoff_n_2 = cutoff
    circuit.ng1, circuit.ng2 = offsets
    return circuit


def _shear(tmp_path, cutoff, levels):
    source = _variant(tmp_path, "two-mode-circuit", "[[1, 0], [0, 1]]", "[[1, 1], [1, 0]]")
    source.write_text(
        source.read_text()
        .replace(
            'offset_charges = { "1" = 0.0, "2" = 0.0 }',
            'offset_charges = { "1" = 0.2, "2" = -0.1 }',
        )
        .replace("theta1 = 10, theta2 = 10", f"theta1 = {cutoff}, theta2 = {cutoff}")
        .replace("hierarchy_levels = [10, 10]", f"hierarchy_levels = [{levels}, {levels}]")
    )
    return load_system(source)


def test_nontrivial_unimodular_transform_maps_node_charges(tmp_path):
    # The shear couples the two groups strongly, so they keep nearly their whole bases.
    model = _shear(tmp_path, 15, 29)
    np.testing.assert_allclose(model.provenance["coordinate_offsets"], [0.1, 0.2])
    circuit = _two_mode_reference([[1, 1], [1, 0]], 15, (-0.1, -0.2))
    energies, vectors = circuit.eigensys(evals_count=6)
    ours, states = _lowest(model)
    np.testing.assert_allclose(ours, energies, rtol=0, atol=1e-8)
    q1 = circuit.n2_operator() - 0.2 * np.eye(961)
    q2 = circuit.n1_operator() - circuit.n2_operator() + 0.1 * np.eye(961)
    for name, raw in (("node1.charge", q1), ("node2.charge", q2)):
        expected = vectors.conj().T @ raw @ vectors
        np.testing.assert_allclose(
            np.diag(_in_states(model, name, states)), np.diag(expected), rtol=0, atol=1e-8
        )
    # Node 2's charge involves both groups, one term each; node 1's only the second.
    factors = {
        name: [[factor is not None for factor in term.factors] for term in terms]
        for name, terms in model.operator_terms.items()
    }
    assert factors == {
        "node1.charge": [[False, True]],
        "node2.charge": [[True, False], [False, True]],
    }


def test_group_levels_converge_more_slowly_under_a_shear(tmp_path):
    def error(model, transformation, offsets):
        energies = _two_mode_reference(transformation, 10, offsets).eigenvals(evals_count=6)
        return np.max(np.abs(_lowest(model)[0] - energies))

    identity = load_system(ROOT / "two-mode-circuit/system.toml")
    assert error(identity, [[1, 0], [0, 1]], (0.0, 0.0)) < 1e-9
    # The same partition and group levels are far from converged under the shear.
    errors = [
        error(_shear(tmp_path, 10, levels), [[1, 1], [1, 0]], (-0.1, -0.2)) for levels in (10, 19)
    ]
    assert errors[0] > 1e-2 and errors[1] < 1e-5


def test_flux_bias_survives_the_hierarchy(tmp_path):
    source = tmp_path / "system.toml"
    source.write_text(
        """format_version = "0.2.0"
id = "junction_loop"

[units]
energy = "GHz"
time = "ns"

[model]
kind = "circuit"
nodes = [0, 1, 2]
ground = 0
transformation = [[1, 0], [0, 1]]
offset_charges = { "1" = 0.1, "2" = 0.0 }

[[model.branches]]
id = "left"
kind = "JJ"
nodes = [0, 1]
josephson_energy = { value = 12.0, unit = "GHz" }
charging_energy = { value = 1.0, unit = "GHz" }

[[model.branches]]
id = "right"
kind = "JJ"
nodes = [0, 2]
josephson_energy = { value = 14.0, unit = "GHz" }
charging_energy = { value = 1.2, unit = "GHz" }

[[model.branches]]
id = "bridge"
kind = "JJ"
nodes = [1, 2]
josephson_energy = { value = 4.0, unit = "GHz" }
charging_energy = { value = 3.0, unit = "GHz" }

[[model.external_fluxes]]
branch = "bridge"
value = 0.3
unit = "Phi0"

[truncation]
cutoffs = { theta1 = 8, theta2 = 8 }
hierarchy = [[1], [2]]
hierarchy_levels = [12, 12]
"""
    )
    model = load_system(source)
    circuit = scq.Circuit.from_yaml_string(
        "branches:\n- [JJ, 0, 1, 12, 1]\n- [JJ, 0, 2, 14, 1.2]\n- [JJ, 1, 2, 4, 3]\n",
        truncated_dim=6,
    )
    circuit.configure(
        transformation_matrix=np.eye(2, dtype=int), closure_branches=[circuit.branches[2]]
    )
    circuit.cutoff_n_1 = 8
    circuit.cutoff_n_2 = 8
    circuit.ng1 = -0.1
    unbiased = circuit.eigenvals(evals_count=6)
    circuit.Φ1 = 0.3
    energies, vectors = circuit.eigensys(evals_count=6)
    # The bias moves these levels by about 3 GHz; the hierarchy keeps it.
    assert np.max(np.abs(energies - unbiased)) > 1
    ours, states = _lowest(model)
    np.testing.assert_allclose(ours, energies, rtol=0, atol=1e-8)
    for node, offset in ((1, 0.1), (2, 0.0)):
        expected = vectors.conj().T @ getattr(circuit, f"n{node}_operator")() @ vectors
        np.testing.assert_allclose(
            np.diag(_in_states(model, f"node{node}.charge", states)),
            np.diag(expected) - offset,
            rtol=0,
            atol=1e-8,
        )


def test_group_of_two_coordinates_matches_native_diagonalization(tmp_path):
    import tomli_w

    def branch(kind, nodes, ec, ej=None):
        energies = {"charging_energy": {"value": ec, "unit": "GHz"}}
        if ej is not None:
            energies["josephson_energy"] = {"value": ej, "unit": "GHz"}
        return {"id": f"{kind}{nodes[0]}{nodes[1]}", "kind": kind, "nodes": nodes, **energies}

    branches = [
        branch("JJ", [0, 1], 1.0, 10.0),
        branch("JJ", [0, 2], 1.1, 12.0),
        branch("JJ", [0, 3], 0.9, 15.0),
        branch("C", [1, 2], 2.0),
        branch("C", [2, 3], 8.0),
    ]
    offsets = {"1": 0.1, "2": -0.2, "3": 0.15}
    document = {
        "format_version": "0.2.0",
        "id": "three_node",
        "units": {"energy": "GHz", "time": "ns"},
        "model": {
            "kind": "circuit",
            "nodes": [0, 1, 2, 3],
            "ground": 0,
            "transformation": np.eye(3, dtype=int).tolist(),
            "offset_charges": offsets,
            "branches": branches,
        },
        # Groups of unequal size, one of them holding two coordinates out of order.
        "truncation": {
            "cutoffs": {"theta1": 4, "theta2": 4, "theta3": 5},
            "hierarchy": [[2, 1], [3]],
            "hierarchy_levels": [60, 9],
        },
    }
    (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
    model = load_system(tmp_path / "system.toml")
    assert model.subsystem_ids == ("theta2_theta1", "theta3") and model.dimensions == (60, 9)
    circuit = scq.Circuit.from_yaml_string(
        "branches:\n- [JJ, 0, 1, 10, 1]\n- [JJ, 0, 2, 12, 1.1]\n- [JJ, 0, 3, 15, 0.9]\n"
        "- [C, 1, 2, 2]\n- [C, 2, 3, 8]\n",
        truncated_dim=6,
    )
    circuit.configure(transformation_matrix=np.eye(3, dtype=int))
    circuit.cutoff_n_1, circuit.cutoff_n_2, circuit.cutoff_n_3 = 4, 4, 5
    circuit.ng1, circuit.ng2, circuit.ng3 = -0.1, 0.2, -0.15
    energies, vectors = circuit.eigensys(evals_count=6)
    ours, states = _lowest(model)
    np.testing.assert_allclose(ours, energies, rtol=0, atol=1e-8)
    # The levels are nondegenerate, so magnitudes do not depend on eigenvector phases.
    for node, offset in offsets.items():
        raw = getattr(circuit, f"n{node}_operator")()
        expected = vectors.conj().T @ raw @ vectors - offset * np.eye(6)
        np.testing.assert_allclose(
            np.abs(_in_states(model, f"node{node}.charge", states)),
            np.abs(expected),
            rtol=0,
            atol=1e-8,
        )


def test_hierarchical_circuit_labels_each_group_eigenstate():
    path = ROOT / "two-mode-circuit/system.toml"
    spectrum = solve_spectrum(load_system(path), 6)
    assert spectrum.subsystem_ids == ("theta1", "theta2") and spectrum.dimensions == (10, 10)
    assert [spectrum.bare_label(index) for index in range(3)] == [(0, 0), (1, 0), (0, 1)]
    # Its scqubits circuit carries the file's transformation, bias and parameters.
    circuit = load_circuit(path)
    assert {str(name) for name in circuit.sym_hamiltonian_expr().free_symbols} >= {"n1", "n2"}
    with pytest.raises(SpecError, match="only a circuit"):
        load_circuit(ROOT / "two-level/system.toml")


def test_multinode_circuits_require_a_hierarchy(tmp_path, capsys):
    declared = "hierarchy = [[1], [2]]\nhierarchy_levels = [10, 10]\n"
    assert main(["validate", str(_variant(tmp_path, "two-mode-circuit", declared, ""))]) == 64
    captured = capsys.readouterr()
    assert "multi-node circuits require truncation.hierarchy" in captured.err
    assert "partition to adopt: hierarchy = [[1], [2]]" in captured.err
    assert main(["validate", str(ROOT / "two-mode-circuit/system.toml")]) == 0
    assert (
        "circuit hierarchy: [[1], [2]], keeping [10, 10] eigenstates of subsystems theta1, theta2"
        in (capsys.readouterr().out)
    )


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("hierarchy = [[1], [2]]", "hierarchy = [[1, 2]]", "at least two nonempty groups"),
        ("hierarchy = [[1], [2]]", "hierarchy = [[1], []]", "at least two nonempty groups"),
        ("hierarchy = [[1], [2]]", "hierarchy = [[1], [1, 2]]", "each coordinate in one"),
        ("hierarchy = [[1], [2]]", "hierarchy = [[1], [3]]", "each coordinate in one"),
        ("hierarchy_levels = [10, 10]", "hierarchy_levels = [10]", "one positive count per group"),
        (
            "hierarchy_levels = [10, 10]",
            "hierarchy_levels = [10, 0]",
            "one positive count per group",
        ),
        ("hierarchy_levels = [10, 10]\n", "", "declared together"),
        ("hierarchy_levels = [10, 10]", "hierarchy_levels = [20, 10]", "exceeds 19, the most kept"),
        ("[10, 10]", "[10, 10]\nretained_levels = 6", "omit retained_levels"),
    ],
)
def test_hierarchy_refusals(tmp_path, old, new, message):
    with pytest.raises(SpecError, match=message):
        load_system(_variant(tmp_path, "two-mode-circuit", old, new))


@pytest.mark.parametrize(
    ("truncation", "message"),
    [
        ("hierarchy = [[1]]\nhierarchy_levels = [6]", "takes no truncation.hierarchy"),
        ("", "requires truncation.retained_levels"),
    ],
)
def test_single_coordinate_circuit_keeps_its_own_levels(tmp_path, truncation, message):
    source = _variant(tmp_path, "lc-circuit", "retained_levels = 6", truncation)
    with pytest.raises(SpecError, match=f"single-coordinate circuit {message}"):
        load_system(source)


@pytest.mark.parametrize(
    ("fixture", "old", "new", "message"),
    [
        ("fluxonium", 'branch = "inductor"', 'branch = "missing"', "unknown closure"),
        (
            "fluxonium",
            '[[model.external_fluxes]]\nbranch = "inductor"\nvalue = 0.25\nunit = "Phi0"\n\n',
            "",
            "external_fluxes",
        ),
        ("two-mode-circuit", "[[1, 0], [0, 1]]", "[[2, 0], [0, 1]]", "unimodular"),
        ("two-mode-circuit", '"2" = 0.0', '"2" = "zero"', "offset_charges"),
    ],
)
def test_invalid_circuit_conventions_have_diagnostics(tmp_path, fixture, old, new, message):
    with pytest.raises(SpecError, match=message):
        load_system(_variant(tmp_path, fixture, old, new))


def test_missing_multinode_transformation_shows_default_to_author(tmp_path, capsys):
    source = _variant(tmp_path, "two-mode-circuit", "transformation = [[1, 0], [0, 1]]\n", "")
    assert main(["validate", str(source)]) == 64
    captured = capsys.readouterr()
    assert "scqubits default to adopt: [[" in captured.err
    assert captured.out == ""


def _two_node_circuit(
    path, branches, fluxes, *, transformation, cutoffs, levels, offsets="{}", tail=""
) -> Path:
    """A grounded two-node circuit with one coordinate per group, branch values in GHz."""
    parts = [
        'format_version = "0.2.0"\nid = "two_node"\n\n[units]\nenergy = "GHz"\ntime = "ns"\n',
        f'[model]\nkind = "circuit"\nnodes = [0, 1, 2]\nground = 0\n'
        f"transformation = {transformation}\noffset_charges = {offsets}\n",
    ]
    for identifier, kind, nodes, values in branches:
        fields = "".join(
            f'{key} = {{ value = {value}, unit = "GHz" }}\n' for key, value in values.items()
        )
        parts.append(
            f'[[model.branches]]\nid = "{identifier}"\nkind = "{kind}"\nnodes = {nodes}\n{fields}'
        )
    for branch, value in fluxes.items():
        parts.append(
            f'[[model.external_fluxes]]\nbranch = "{branch}"\nvalue = {value}\nunit = "Phi0"\n'
        )
    parts.append(
        f"[truncation]\ncutoffs = {cutoffs}\nhierarchy = [[1], [2]]\n"
        f"hierarchy_levels = {levels}\n{tail}"
    )
    path.write_text("\n".join(parts))
    return path


# Two fluxoniums coupled by an inductor between their nodes; the fluxes are symmetric, because
# constructor and circuit flux signs need not coincide.
FLUXONIUMS = [(5.7, 1.2, 0.4), (4.8, 1.0, 0.5)]
COUPLER_EL = 0.05
FLUXONIUM_PAIR = [
    branch
    for node, (ej, ec, el) in enumerate(FLUXONIUMS, start=1)
    for branch in (
        (f"junction_{node}", "JJ", [0, node], {"josephson_energy": ej, "charging_energy": ec}),
        (f"inductor_{node}", "L", [0, node], {"inductive_energy": el}),
    )
] + [("coupler", "L", [1, 2], {"inductive_energy": COUPLER_EL})]
PAIR_FLUXES = {"junction_1": 0.5, "junction_2": 0.5, "coupler": 0.0}


def _phase_products(model, first, second):
    """Low transitions and Re(⟨0|φ₁|k⟩⟨k|φ₂|0⟩), whose sign follows the coupling's."""
    energies, vectors = np.linalg.eigh(model.hamiltonian_ghz.full())
    one, two = (
        vectors.conj().T @ model.operators[name].full() @ vectors for name in (first, second)
    )
    return energies[1:4] - energies[0], (one[0, 1:3] * two[1:3, 0]).real


def test_coupled_fluxonium_netlist_matches_the_composite_workaround(tmp_path):
    netlist = load_system(
        _two_node_circuit(
            tmp_path / "system.toml",
            FLUXONIUM_PAIR,
            PAIR_FLUXES,
            transformation="[[1, 0], [0, 1]]",
            cutoffs="{ theta1 = 110, theta2 = 110 }",
            levels="[10, 10]",
        )
    )
    # The coupler's E_L(φ₁ − φ₂)²/2 renormalizes each inductive energy and couples the phases.
    composite = tmp_path / "composite.toml"
    composite.write_text(
        'format_version = "0.2.0"\nid = "pair"\n\n[units]\nenergy = "GHz"\ntime = "ns"\n\n'
        '[model]\nkind = "composite"\n\n'
        + "".join(
            f'[[model.subsystems]]\nid = "f{node}"\nkind = "fluxonium"\n'
            f'josephson_energy = {{ value = {ej}, unit = "GHz" }}\n'
            f'charging_energy = {{ value = {ec}, unit = "GHz" }}\n'
            f'inductive_energy = {{ value = {el + COUPLER_EL!r}, unit = "GHz" }}\n'
            'flux = { value = 0.5, unit = "Phi0" }\ncutoff = 110\nretained_levels = 10\n\n'
            for node, (ej, ec, el) in enumerate(FLUXONIUMS, start=1)
        )
        + f'[[model.interactions]]\ncoefficient = {{ value = {-COUPLER_EL}, unit = "GHz" }}\n'
        'factors = ["f1.phase", "f2.phase"]\n'
    )
    transitions, products = _phase_products(netlist, "node1.phase", "node2.phase")
    expected_transitions, expected_products = _phase_products(
        load_system(composite), "f1.phase", "f2.phase"
    )
    # Each group is one renormalized fluxonium keeping 10 levels, as in the workaround, so the
    # two agree to roundoff.
    np.testing.assert_allclose(transitions, expected_transitions, rtol=0, atol=1e-10)
    np.testing.assert_allclose(products, expected_products, rtol=0, atol=1e-10)
    assert np.all(np.abs(products) > 0.1)
    with pytest.raises(SpecError, match="theta2 = 10 gives at most 4 usable levels"):
        load_system(
            _two_node_circuit(
                tmp_path / "system.toml",
                FLUXONIUM_PAIR,
                PAIR_FLUXES,
                transformation="[[1, 0], [0, 1]]",
                cutoffs="{ theta1 = 110, theta2 = 10 }",
                levels="[10, 10]",
            )
        )


COUPLED = {
    # A transformation that puts half-angles in each junction.
    "junction coupler": (
        [
            *FLUXONIUM_PAIR[:4],
            ("bridge", "JJ", [1, 2], {"josephson_energy": 1.5, "charging_energy": 9.0}),
        ],
        {"junction_1": 0.2, "junction_2": 0.1, "bridge": 0.15},
        {
            "transformation": "[[0.5, 0.5], [0.5, -0.5]]",
            "cutoffs": "{ theta1 = 30, theta2 = 30 }",
            "levels": "[8, 8]",
        },
    ),
    # Node 2 has no junction of its own.
    "bare node": (
        [
            ("junction", "JJ", [0, 1], {"josephson_energy": 15.0, "charging_energy": 2.0}),
            ("shunt_1", "C", [0, 1], {"charging_energy": 0.3}),
            ("shunt_2", "C", [0, 2], {"charging_energy": 0.27}),
            ("bridge", "JJ", [1, 2], {"josephson_energy": 3.0, "charging_energy": 9.0}),
        ],
        {},
        {
            "transformation": "[[1, 0], [0, 1]]",
            "cutoffs": "{ theta1 = 8, theta2 = 8 }",
            "levels": "[8, 8]",
            "offsets": '{ "1" = 0.1, "2" = -0.2 }',
        },
    ),
}


@pytest.mark.parametrize("name", COUPLED)
def test_junctions_between_groups_match_the_hamiltonian_scqubits_assembles(tmp_path, name):
    branches, fluxes, settings = COUPLED[name]
    source = _two_node_circuit(tmp_path / "system.toml", branches, fluxes, **settings)
    model = load_system(source)
    for term in model.hamiltonian_terms:
        assert len(term.factors) == 2
    np.testing.assert_allclose(
        _lowest(model)[0], load_circuit(source).eigenvals(evals_count=6), rtol=0, atol=1e-9
    )


def test_a_junction_reaches_each_coordinate_of_a_harmonic_group(tmp_path):
    """Resonators on nodes 2 and 3 as one group or two give the same circuit."""
    import tomli_w

    def value(number):
        return {"value": number, "unit": "GHz"}

    branches = [
        {"id": "j1", "kind": "JJ", "nodes": [0, 1], "josephson_energy": value(4.0)},
        {"id": "bridge", "kind": "JJ", "nodes": [1, 2], "josephson_energy": value(1.5)},
        {"id": "l1", "kind": "L", "nodes": [0, 1], "inductive_energy": value(1.0)},
        {"id": "l2", "kind": "L", "nodes": [0, 2], "inductive_energy": value(0.9)},
        {"id": "l3", "kind": "L", "nodes": [0, 3], "inductive_energy": value(0.8)},
        {"id": "l23", "kind": "L", "nodes": [2, 3], "inductive_energy": value(0.5)},
        {"id": "c1", "kind": "C", "nodes": [0, 1], "charging_energy": value(1.2)},
        {"id": "c2", "kind": "C", "nodes": [0, 2], "charging_energy": value(1.1)},
        {"id": "c3", "kind": "C", "nodes": [0, 3], "charging_energy": value(1.0)},
    ]
    for junction in branches[:2]:
        junction["charging_energy"] = value(10.0)

    def energies(hierarchy, levels, cutoff):
        document = {
            "format_version": "0.2.0",
            "id": "harmonic_group",
            "units": {"energy": "GHz", "time": "ns"},
            "model": {
                "kind": "circuit",
                "nodes": [0, 1, 2, 3],
                "ground": 0,
                "transformation": np.eye(3, dtype=int).tolist(),
                "offset_charges": {},
                "branches": branches,
                "external_fluxes": [
                    {"branch": "j1", "value": 0.2, "unit": "Phi0"},
                    {"branch": "bridge", "value": 0.2, "unit": "Phi0"},
                    {"branch": "l23", "value": 0.0, "unit": "Phi0"},
                ],
            },
            "truncation": {
                "cutoffs": {"theta1": 30, "theta2": cutoff, "theta3": cutoff},
                "hierarchy": hierarchy,
                "hierarchy_levels": levels,
            },
        }
        (tmp_path / "system.toml").write_text(tomli_w.dumps(document))
        found, _ = _lowest(load_system(tmp_path / "system.toml"), 4)
        return found[1:] - found[0]

    together = energies([[1], [2, 3]], [10, 20], 41)
    apart = energies([[1], [2], [3]], [10, 8, 8], 41)
    np.testing.assert_allclose(together, apart, rtol=0, atol=5e-3)


def test_each_extended_coordinate_bounds_its_group_levels():
    coordinates = {"theta1": "extended", "theta2": "extended", "theta3": "periodic"}
    cutoffs = {"theta1": 30, "theta2": 20, "theta3": 5}
    assert hierarchy_problem(coordinates, cutoffs, [[1, 2], [3]], [9, 5]) == ""
    assert "theta2 = 20 gives at most 9 usable levels" in hierarchy_problem(
        coordinates, cutoffs, [[1, 2], [3]], [10, 5]
    )


# A fluxonium on node 1 and a transmon on node 2, coupled by a capacitor.
FLUXONIUM_TRANSMON = [
    ("junction_f", "JJ", [0, 1], {"josephson_energy": 5.7, "charging_energy": 1.2}),
    ("inductor_f", "L", [0, 1], {"inductive_energy": 0.4}),
    ("junction_t", "JJ", [0, 2], {"josephson_energy": 15.0, "charging_energy": 2.0}),
    ("shunt_t", "C", [0, 2], {"charging_energy": 0.32}),
    ("coupling", "C", [1, 2], {"charging_energy": 9.7}),
]
# The transmon group keeps 29 of its 31 charge states.
IDENTITY = ("[[1, 0], [0, 1]]", "{ theta1 = 110, theta2 = 15 }", "[40, 29]")
# Swaps the coordinate order and gives the extended coordinate a real scale and shear.
SHEARED = ("[[0, 1.25], [1, 0.25]]", "{ theta1 = 15, theta2 = 110 }", "[29, 40]")


def _mixed(tmp_path, transformation, cutoffs, levels, offsets='{ "2" = 0.2 }', tail=""):
    return _two_node_circuit(
        tmp_path / "system.toml",
        FLUXONIUM_TRANSMON,
        {"inductor_f": 0.25},
        transformation=transformation,
        cutoffs=cutoffs,
        levels=levels,
        offsets=offsets,
        tail=tail,
    )


def test_mixed_circuit_is_unchanged_by_a_valid_transformation(tmp_path, capsys):
    source = _mixed(tmp_path, *IDENTITY)
    assert main(["validate", str(source)]) == 0
    assert "node1.phase: node phase in radians" in capsys.readouterr().out
    identity = load_system(source)
    sheared = load_system(_mixed(tmp_path, *SHEARED))

    def observables(model):
        energies, states = _lowest(model)
        elements = (
            _in_states(model, name, states)[0, 1:5] for name in ("node1.phase", "node1.charge")
        )
        return [energies[1:5] - energies[0], *map(np.abs, elements)]

    # M maps the phase and M⁻ᵀ the charge. The shear mixes the groups' coordinates, so they keep
    # 40 fluxonium levels: at 30 these observables differ by 3e-7, at 40 by 2e-9.
    for value, expected in zip(observables(sheared), observables(identity), strict=True):
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-7)
    assert identity.provenance["coordinate_offsets"] == [0.0, 0.2]
    assert sheared.provenance["coordinate_offsets"] == [0.2, 0.0]
    # The transmon offset reaches the sheared extended coordinate, where it is dropped.
    assert sheared.provenance["dropped_offsets"] == pytest.approx({"theta2": 0.05})
    assert "node2.phase" not in identity.operators
    supplied = load_system(_mixed(tmp_path, *IDENTITY, offsets='{ "1" = 0.3, "2" = 0.2 }'))
    assert supplied.provenance["dropped_offsets"] == {"theta1": 0.3}
    np.testing.assert_array_equal(supplied.hamiltonian_ghz.full(), identity.hamiltonian_ghz.full())


@pytest.mark.parametrize(
    ("transformation", "offsets", "tail", "message"),
    [
        # The second column leaves the periodic subspace; scqubits only warns.
        ("[[1, 1], [0, 1]]", '{ "2" = 0.2 }', "", "changes the quantized coordinate categories"),
        # Keeps the categories but doubles the periodic identification.
        ("[[1, 0], [0, 2]]", '{ "2" = 0.2 }', "", "integer and primitive"),
        ("[[1, 0], [0, 1.0000001]]", '{ "2" = 0.2 }', "", "integer and primitive"),
        # Construction would use the tiny entry, which ties node 1 to the periodic coordinate.
        ("[[1, 1e-16], [0, 1]]", '{ "2" = 0.2 }', "", "integer and primitive"),
        (
            "[[1, 0], [0, 1]]",
            '{ "1" = 0.0 }',
            "",
            r"reaching a periodic coordinate; missing: \['2'\]",
        ),
        (
            "[[1, 0], [0, 1]]",
            '{ "2" = 0.2 }',
            '\n[[drives]]\nid = "flux"\nfactors = ["node2.phase"]\n',
            "'node2.phase' is unavailable: node 2's phase depends on periodic coordinate theta2",
        ),
    ],
)
def test_mixed_circuit_refusals(tmp_path, transformation, offsets, tail, message):
    with pytest.raises(SpecError, match=message):
        load_system(_mixed(tmp_path, transformation, *IDENTITY[1:], offsets, tail))


def test_observables_name_why_a_node_phase_is_unavailable(tmp_path):
    from entanglix.quantities import observable_terms

    reason = "is unavailable: node 2's phase depends on periodic coordinate theta2"
    circuit = load_system(_mixed(tmp_path, *IDENTITY))
    with pytest.raises(ValueError, match=f"'node2.phase' {reason}"):
        observable_terms(circuit, "node2.phase")
    composite = tmp_path / "composite.toml"
    composite.write_text(
        'format_version = "0.2.0"\nid = "pair"\n\n[units]\nenergy = "GHz"\ntime = "ns"\n\n'
        '[model]\nkind = "composite"\n\n'
        '[[model.subsystems]]\nid = "c"\nsource = "system.toml"\n\n'
        '[[model.subsystems]]\nid = "r"\nkind = "oscillator"\n'
        'frequency = { value = 7.0, unit = "GHz" }\nretained_levels = 3\n'
    )
    with pytest.raises(ValueError, match=f"'c.node2.phase' {reason}"):
        observable_terms(load_system(composite), "c.node2.phase")
    with pytest.raises(ValueError, match="unknown observable operator: c.node3.phase"):
        observable_terms(load_system(composite), "c.node3.phase")


FLUX_LITERAL = 'value = 0.25\nunit = "Phi0"'


def _flux_parameter(tmp_path, value=0.25, unit="Phi0", reference='value = { parameter = "phi" }'):
    source = _variant(tmp_path, "fluxonium", FLUX_LITERAL, reference)
    source.write_text(
        source.read_text() + f'\n[parameters]\nphi = {{ value = {value!r}, unit = "{unit}" }}\n'
    )
    return source


def test_flux_parameter_constructs_the_literal_model(tmp_path, capsys):
    bound = load_system(_flux_parameter(tmp_path))
    literal = load_system(ROOT / "fluxonium/system.toml")
    np.testing.assert_array_equal(bound.hamiltonian_ghz.full(), literal.hamiltonian_ghz.full())
    for name, operator in literal.operators.items():
        np.testing.assert_array_equal(bound.operators[name].full(), operator.full())
    loop = bound.provenance["oriented_loops"][0]
    assert loop == {
        "branch": "inductor",
        "nodes": [0, 1],
        "value": 0.25,
        "unit": "Phi0",
        "parameter": "phi",
    }
    assert "parameter" not in literal.provenance["oriented_loops"][0]
    assert main(["validate", str(tmp_path / "system.toml")]) == 0
    assert "closure branch inductor (0→1): 0.25 Phi0 from parameter phi" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("unit", "reference", "message"),
    [
        ("GHz", 'value = { parameter = "phi" }', "external_fluxes.inductor: expected Phi0"),
        ("Phi0", 'value = { parameter = "missing" }', "unknown parameter 'missing'"),
        ("Phi0", 'value = { parameter = "phi" }\nunit = "Phi0"', "omit unit"),
        ("Phi0", "value = 0.25", 'requires unit = "Phi0"'),
    ],
)
def test_flux_parameter_refusals(tmp_path, unit, reference, message):
    with pytest.raises(SpecError, match=message):
        load_system(_flux_parameter(tmp_path, unit=unit, reference=reference))


def test_sweep_over_a_flux_parameter_matches_separately_built_models(tmp_path):
    import tomli_w

    from entanglix.protocols.sweep import compile_sweep, load_sweep

    _flux_parameter(tmp_path)
    spec = {
        "format_version": "0.2.0",
        "system": "system.toml",
        "kind": "spectrum",
        "levels": 3,
        "needs": {"device": "cpu"},
        "parameters": {"phi": 0.25},
        "refinement": {
            "fluxonium_circuit": {"retained_levels_step": 1, "cutoff_steps": {"theta1": 2}}
        },
    }
    (tmp_path / "simulate.toml").write_text(tomli_w.dumps(spec))
    values = [0.0, 0.25, 0.4]
    grid = {
        "format_version": "0.2.0",
        "base": "simulate.toml",
        "axes": [{"id": "phi", "target": "parameters.phi", "values": values}],
    }
    (tmp_path / "sweep.toml").write_text(tomli_w.dumps(grid))
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    compile_sweep(tmp_path / "sweep.toml", compiled, [], ROOT.parent)
    points = load_sweep(compiled).points
    assert len(points) == len(values)
    for value, point in zip(values, points, strict=True):
        separate = tmp_path / f"literal-{value}"
        separate.mkdir()
        literal = _variant(separate, "fluxonium", "value = 0.25", f"value = {value!r}")
        np.testing.assert_array_equal(
            point.system.hamiltonian_ghz.full(), load_system(literal).hamiltonian_ghz.full()
        )
        assert point.system.provenance["oriented_loops"][0]["value"] == value


# A junction from node 1 reaches both coordinates of the second group.
SPREAD_JUNCTION = """
import sys
from entanglix.models import load_system
for term in load_system(sys.argv[1]).hamiltonian_terms:
    print(term.coefficient_ghz, *(f if f is None else f.tobytes().hex() for f in term.factors))
"""


def test_a_circuit_is_the_same_to_the_last_bit_in_every_process(tmp_path):
    """Control checks compare a frozen problem byte by byte with one built again."""
    import tomli_w

    def value(number):
        return {"value": number, "unit": "GHz"}

    branches = [("j1", "JJ", [0, 1], 4.0), ("bridge", "JJ", [1, 2], 1.5), ("l1", "L", [0, 1], 1.0)]
    branches += [("l2", "L", [0, 2], 0.9), ("l3", "L", [0, 3], 0.8), ("l23", "L", [2, 3], 0.5)]
    branches += [("c1", "C", [0, 1], 1.2), ("c2", "C", [0, 2], 1.1), ("c3", "C", [0, 3], 1.0)]
    quantity = {"JJ": "josephson_energy", "L": "inductive_energy", "C": "charging_energy"}
    document = {
        "format_version": "0.2.0",
        "id": "spread",
        "units": {"energy": "GHz", "time": "ns"},
        "model": {
            "kind": "circuit",
            "nodes": [0, 1, 2, 3],
            "ground": 0,
            "transformation": [[1, 0, 0], [0, 1, 1], [0, 1, -1]],
            "offset_charges": {},
            "branches": [
                {"id": name, "kind": kind, "nodes": nodes, quantity[kind]: value(energy)}
                | ({"charging_energy": value(10.0)} if kind == "JJ" else {})
                for name, kind, nodes, energy in branches
            ],
            "external_fluxes": [
                {"branch": name, "value": flux, "unit": "Phi0"}
                for name, flux in (("j1", 0.2), ("bridge", 0.2), ("l23", 0.0))
            ],
        },
        "truncation": {
            "cutoffs": {"theta1": 20, "theta2": 14, "theta3": 14},
            "hierarchy": [[1], [2, 3]],
            "hierarchy_levels": [6, 6],
        },
    }
    source = tmp_path / "system.toml"
    source.write_text(tomli_w.dumps(document))
    jobs = [
        subprocess.Popen(
            [sys.executable, "-W", "ignore", "-c", SPREAD_JUNCTION, str(source)],
            env={**os.environ, "PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
        )
        for seed in ("0", "2")
    ]
    first, second = (job.communicate()[0] for job in jobs)
    assert first and first == second


def test_each_operator_of_a_circuit_is_projected_once(monkeypatch):
    read = []
    native = models._Circuit._native

    def counted(self, name, index):
        read.append((name, index))
        return native(self, name, index)

    monkeypatch.setattr(models._Circuit, "_native", counted)
    load_system(ROOT / "two-mode-circuit/system.toml")
    assert sorted(read) == [("n", 1), ("n", 2)]
