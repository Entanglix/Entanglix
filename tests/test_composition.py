"""Independent CPU references for coupled systems and constant drives."""

from dataclasses import replace
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import scqubits as scq
from scipy.constants import e, h

from entanglix import models
from entanglix.engines import EvolutionInputError, evolve_cpu
from entanglix.engines.frames import prepare_dynamics
from entanglix.evolution import EvolutionInput, RotatingFrame
from entanglix.models import SpecError, TensorTerm, full_matrix, load_system
from entanglix.quantities import Labels, Population, observable_terms, solve_spectrum

ROOT = Path(__file__).resolve().parents[1]
QUBIT_RESONATOR = ROOT / "examples/qubit-resonator/system.toml"
THREE = ROOT / "examples/three-subsystem/system.toml"
TWO_LEVEL = ROOT / "examples/two-level/system.toml"


def tensor(factors, dimensions):
    """The full matrix of one term's factors, by NumPy alone."""
    full = np.eye(1)
    for factor, size in zip(factors, dimensions, strict=True):
        full = np.kron(full, np.eye(size) if factor is None else factor)
    return full


def test_qubit_resonator_agrees_with_independent_transmon_reference():
    model = load_system(QUBIT_RESONATOR)
    c_junction = e**2 / (2 * h * 2.0e9)
    ec = e**2 / (2 * h * (c_junction + 60e-15) * 1e9)
    qubit = scq.Transmon(EJ=15, EC=ec, ng=0.23, ncut=30, truncated_dim=6)
    energies, vectors = qubit.eigensys(evals_count=6)
    charge = vectors.conj().T @ qubit.n_operator() @ vectors - 0.23 * np.eye(6)
    resonator = scq.Oscillator(E_osc=6.2, truncated_dim=5)
    lower = resonator.annihilation_operator()
    position = lower + lower.conj().T
    reference = (
        np.kron(np.diag(energies), np.eye(5))
        + np.kron(np.eye(6), np.diag(resonator.eigenvals(evals_count=5)))
        + 0.05 * np.kron(charge, position)
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(model.hamiltonian_ghz.full()),
        np.linalg.eigvalsh(reference),
        rtol=0,
        atol=2e-8,
    )
    np.testing.assert_allclose(model.operators["r.position"].full(), np.kron(np.eye(6), position))
    assert model.dimensions == (6, 5) and model.subsystem_ids == ("q", "r")
    assert model.hamiltonian_ghz.dims == [[6, 5], [6, 5]]
    assert len(model.hamiltonian_terms) == 3
    assert all(len(term.factors) == 2 for term in model.hamiltonian_terms)
    np.testing.assert_allclose(
        sum(
            term.coefficient_ghz * tensor(term.factors, model.dimensions)
            for term in model.hamiltonian_terms
        ),
        model.hamiltonian_ghz.full(),
    )
    assert set(model.drives) == {"charge_drive"} and set(model.dissipators) == {"resonator_loss"}
    # Each acts on one subsystem and stores nothing for the other.
    [drive] = model.drive_terms["charge_drive"]
    [loss], rate = model.dissipator_terms["resonator_loss"]
    assert drive.factors[1] is None and loss.factors[0] is None and rate == 0.01
    np.testing.assert_allclose(np.diag(drive.factors[0]), np.diag(charge), atol=1e-10)
    np.testing.assert_allclose(loss.factors[1], lower)
    full, same_rate = model.dissipators["resonator_loss"]
    np.testing.assert_allclose(full.full(), np.kron(np.eye(6), lower), rtol=0, atol=1e-12)
    assert same_rate == rate
    np.testing.assert_allclose(
        model.drives["charge_drive"].full(), np.kron(drive.factors[0], np.eye(5)), atol=1e-12
    )
    assert model.provenance["subsystems"]["q"]["parameters"]["Csh"]["prior"]["kind"] == "uniform"


def test_qubit_resonator_refines_cutoff_and_retained_levels_separately(tmp_path):
    qubit_text = (QUBIT_RESONATOR.parent / "qubit.toml").read_text()
    composite_text = QUBIT_RESONATOR.read_text()

    def result(cutoff: int, qubit_levels: int, resonator_levels: int):
        (tmp_path / "qubit.toml").write_text(
            qubit_text.replace("theta1 = 30", f"theta1 = {cutoff}").replace(
                "retained_levels = 6", f"retained_levels = {qubit_levels}"
            )
        )
        (tmp_path / "system.toml").write_text(
            composite_text.replace("retained_levels = 5", f"retained_levels = {resonator_levels}")
        )
        model = load_system(tmp_path / "system.toml")
        energies, vectors = np.linalg.eigh(model.hamiltonian_ghz.full())
        occupation = np.vdot(vectors[:, 0], model.operators["r.number"].full() @ vectors[:, 0]).real
        return energies[:4] - energies[0], occupation

    baseline = result(30, 6, 5)
    for refined in (result(40, 6, 5), result(30, 8, 5), result(30, 6, 7)):
        np.testing.assert_allclose(refined[0], baseline[0], rtol=0, atol=1e-6)
        np.testing.assert_allclose(refined[1], baseline[1], rtol=0, atol=1e-7)


def test_resonator_loss_acts_on_populated_state():
    model = load_system(QUBIT_RESONATOR)
    model = replace(model, hamiltonian_terms=model.hamiltonian_terms[:2])
    initial = np.zeros(30)
    initial[1] = 1  # q ground, one resonator excitation; rightmost index varies fastest.
    one_photon = (TensorTerm(1, (None, np.diag([0, 1, 0, 0, 0]))),)
    times = np.linspace(0, 10, 6)
    result = evolve_cpu(model, initial, times, observables={"one": one_photon})
    np.testing.assert_allclose(result.expectations["one"].real, np.exp(-0.01 * times), atol=2e-7)
    lossless = evolve_cpu(
        replace(model, dissipator_terms={}), initial, times, observables={"one": one_photon}
    )
    np.testing.assert_allclose(lossless.expectations["one"].real, np.ones(len(times)), atol=2e-8)


def test_nonuniform_tensor_dimensions_and_order():
    model = load_system(THREE)
    assert model.dimensions == (3, 4, 5)
    assert model.subsystem_ids == ("q1", "q2", "r")
    lower = scq.Oscillator(E_osc=6.2, truncated_dim=5).annihilation_operator()
    np.testing.assert_allclose(
        model.operators["r.position"].full(), np.kron(np.eye(12), lower + lower.conj().T)
    )
    assert len(model.hamiltonian_terms) == 5
    acted = [tuple(f is not None for f in term.factors) for term in model.hamiltonian_terms]
    assert acted[:3] == [(True, False, False), (False, True, False), (False, False, True)]
    assert acted[3:] == [(True, False, True), (False, True, True)]


def test_fluxonium_constructor_matches_direct_class(tmp_path):
    source = tmp_path / "system.toml"
    source.write_text("""format_version = "0.2.0"
id = "flux_and_mode"
[units]
energy = "GHz"
time = "ns"
[model]
kind = "composite"
[[model.subsystems]]
id = "f"
kind = "fluxonium"
josephson_energy = { value = 5.7, unit = "GHz" }
charging_energy = { value = 1.2, unit = "GHz" }
inductive_energy = { value = 0.4, unit = "GHz" }
flux = { value = 0.25, unit = "Phi0" }
cutoff = 60
retained_levels = 6
[[model.subsystems]]
id = "r"
kind = "oscillator"
frequency = { value = 6.2, unit = "GHz" }
retained_levels = 2
""")
    model = load_system(source)
    reference = scq.Fluxonium(EJ=5.7, EC=1.2, EL=0.4, flux=0.25, cutoff=60, truncated_dim=6)
    energies, vectors = reference.eigensys(evals_count=6)
    np.testing.assert_allclose(
        np.diag(model.hamiltonian_ghz.full())[::2] - np.diag(model.hamiltonian_ghz.full())[0],
        energies - energies[0],
        rtol=0,
        atol=2e-8,
    )
    expected_phase = vectors.conj().T @ reference.phi_operator() @ vectors
    np.testing.assert_allclose(
        np.diag(model.operators["f.phase"].full())[::2], np.diag(expected_phase), rtol=0, atol=2e-8
    )
    circuit_text = (ROOT / "examples/fluxonium/system.toml").read_text()
    forward_path = tmp_path / "forward.toml"
    forward_path.write_text(circuit_text)
    reversed_path = tmp_path / "reversed.toml"
    reversed_path.write_text(
        circuit_text.replace(
            'id = "inductor"\nkind = "L"\nnodes = [0, 1]',
            'id = "inductor"\nkind = "L"\nnodes = [1, 0]',
        )
    )
    forward = load_system(forward_path)
    reversed_circuit = load_system(reversed_path)
    for name in ("phase", "sin_phase"):
        constructor_diagonal = np.diag(model.operators[f"f.{name}"].full())[::2]
        np.testing.assert_allclose(
            constructor_diagonal,
            np.diag(reversed_circuit.operators[name].full()),
            rtol=0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            constructor_diagonal, -np.diag(forward.operators[name].full()), rtol=0, atol=1e-7
        )


def test_transmon_constructor_keeps_conventional_ng(tmp_path):
    source = tmp_path / "system.toml"
    source.write_text(THREE.read_text().replace("ng = 0.0", "ng = 0.23"))
    model = load_system(source)
    reference = scq.Transmon(EJ=15, EC=0.25, ng=0.23, ncut=20, truncated_dim=3)
    energies, vectors = reference.eigensys(evals_count=3)
    np.testing.assert_allclose(
        np.diag(model.hamiltonian_ghz.full())[::20] - model.hamiltonian_ghz[0, 0],
        energies - energies[0],
        rtol=0,
        atol=1e-8,
    )
    charge = vectors.conj().T @ reference.n_operator() @ vectors - 0.23 * np.eye(3)
    np.testing.assert_allclose(
        np.diag(model.operators["q1.charge"].full())[::20], np.diag(charge), rtol=0, atol=1e-8
    )


def test_constant_and_piecewise_drives_use_ghz_once():
    model = load_system(TWO_LEVEL)
    model = replace(
        model, hamiltonian_terms=(TensorTerm(1, (np.zeros((2, 2)),)),), dissipator_terms={}
    )
    initial = np.array([1, 0])
    excited = (TensorTerm(1, (np.diag([0, 1]),)),)
    times = np.array([0.0, 1.0, 2.0])
    constant = evolve_cpu(
        model,
        initial,
        times,
        observables={"excited": excited},
        drive_amplitudes_ghz={"x_drive": 0.125},
    )
    np.testing.assert_allclose(constant.expectations["excited"].real, [0, 0.5, 1], atol=2e-8)
    piecewise = evolve_cpu(
        model,
        initial,
        times,
        observables={"excited": excited},
        drive_amplitudes_ghz={"x_drive": np.array([0.125, 0.0])},
    )
    np.testing.assert_allclose(piecewise.expectations["excited"].real, [0, 0.5, 0.5], atol=2e-8)
    assert piecewise.diagnostics["segments"] == 2
    with pytest.raises(EvolutionInputError, match="one value per output interval"):
        evolve_cpu(model, initial, times, drive_amplitudes_ghz={"x_drive": [0.125]})


def test_nonhermitian_interaction_requires_conjugate(tmp_path):
    (tmp_path / "qubit.toml").write_text(TWO_LEVEL.read_text().split("[[drives]]")[0])
    copyfile(TWO_LEVEL.parent / "operators.npz", tmp_path / "operators.npz")
    source = tmp_path / "system.toml"
    source.write_text("""format_version = "0.2.0"
id = "exchange"
[units]
energy = "GHz"
time = "ns"
[model]
kind = "composite"
[[model.subsystems]]
id = "q"
source = "qubit.toml"
[[model.subsystems]]
id = "r"
kind = "oscillator"
frequency = { value = 6.2, unit = "GHz" }
retained_levels = 3
[[model.interactions]]
coefficient = { value = 0.05, unit = "GHz" }
factors = ["q.lower", "r.annihilation"]
add_hermitian_conjugate = true
""")
    model = load_system(source)
    lower_q = np.array([[0, 1], [0, 0]])
    lower_r = scq.Oscillator(E_osc=6.2, truncated_dim=3).annihilation_operator()
    expected = np.kron(np.diag([0, 0.2]), np.eye(3)) + np.kron(np.eye(2), np.diag([0, 6.2, 12.4]))
    exchange = np.kron(lower_q, lower_r)
    expected += 0.05 * (exchange + exchange.conj().T)
    np.testing.assert_allclose(model.hamiltonian_ghz.full(), expected)
    assert len(model.hamiltonian_terms) == 4
    source.write_text(
        source.read_text().replace(
            "add_hermitian_conjugate = true", "add_hermitian_conjugate = false"
        )
    )
    with pytest.raises(SpecError, match="Hermitian"):
        load_system(source)


LEVELS = """format_version = "0.2.0"
id = "levels"
[units]
energy = "GHz"
time = "ns"
[model]
kind = "operators"
dimensions = [3]
basis = "declared"
array_file = "levels.npz"
hamiltonian = "H"
operators = { x = "x", lower = "lower" }
"""


def _levels(directory):
    """An explicit three-level leaf, unsorted and non-diagonal."""
    (directory / "levels.toml").write_text(LEVELS)
    declared = np.array([[4.0, 0.3, 0.1j], [0.3, 0.0, 0.2], [-0.1j, 0.2, 2.5]])
    x = np.array([[0.0, 1.0, 0.5], [1.0, 0.3, 0.0], [0.5, 0.0, -0.2]])
    np.savez(directory / "levels.npz", H=declared, x=x, lower=np.eye(3, k=1))
    return declared, x


def test_composite_matches_its_leaves_and_keeps_term_order(tmp_path):
    """A hierarchical circuit beside one unsorted, non-diagonal explicit leaf used twice."""
    copyfile(ROOT / "examples/two-mode-circuit/system.toml", tmp_path / "circuit.toml")
    declared, x = _levels(tmp_path)
    source = tmp_path / "system.toml"
    source.write_text("""format_version = "0.2.0"
id = "mixed"
[units]
energy = "GHz"
time = "ns"
[model]
kind = "composite"
[[model.subsystems]]
id = "c"
source = "circuit.toml"
[[model.subsystems]]
id = "e1"
source = "levels.toml"
[[model.subsystems]]
id = "e2"
source = "levels.toml"
[[model.interactions]]
coefficient = { value = 0.03, unit = "GHz" }
factors = ["c.node1.charge", "e1.x"]
[[model.interactions]]
coefficient = { value = 0.02, unit = "GHz" }
factors = ["e1.lower", "e1.x", "e2.lower"]
add_hermitian_conjugate = true
[[model.interactions]]
coefficient = { value = 0.01, unit = "GHz" }
factors = ["c.node2.charge", "c.node2.charge"]
""")
    model = load_system(source)
    circuit = load_system(tmp_path / "circuit.toml")
    leaf = load_system(tmp_path / "levels.toml")
    lower = leaf.operators["lower"].full()
    product = lower @ leaf.operators["x"].full()
    # Products on one leaf multiply its retained-basis operators, in authored order.
    charges = [circuit.operator_terms[f"node{node + 1}.charge"][0].factors[node] for node in (0, 1)]
    first, second, coupling = circuit.hamiltonian_terms
    expected = [
        (1, (first.factors[0], None, None, None)),
        (1, (None, second.factors[1], None, None)),
        (1, (None, None, declared, None)),
        (1, (None, None, None, declared)),
        (coupling.coefficient_ghz, (*coupling.factors, None, None)),
        (0.03, (charges[0], None, x, None)),
        (0.02, (None, None, product, lower)),
        (0.02, (None, None, product.conj().T, lower.T)),
        (0.01, (None, charges[1] @ charges[1], None, None)),
    ]
    # The circuit joins as its groups.
    assert model.subsystem_ids == ("c.theta1", "c.theta2", "e1", "e2")
    assert model.dimensions == (10, 10, 3, 3)
    assert len(model.hamiltonian_terms) == len(expected)
    reference = np.zeros((900, 900), dtype=complex)
    for term, (coefficient, factors) in zip(model.hamiltonian_terms, expected, strict=True):
        assert term.coefficient_ghz == coefficient
        for factor, value in zip(term.factors, factors, strict=True):
            assert (factor is None) == (value is None)
            if value is not None:
                np.testing.assert_allclose(factor, value, rtol=0, atol=1e-13)
        reference += coefficient * tensor(factors, model.dimensions)
    # The explicit leaf keeps its declared basis, order and off-diagonal part.
    np.testing.assert_array_equal(model.hamiltonian_terms[2].factors[2], declared)
    np.testing.assert_allclose(model.hamiltonian_ghz.full(), reference, rtol=0, atol=1e-12)
    # Frames and populations name a group as they name a subsystem.
    ground = np.eye(900)[0]
    frame = RotatingFrame({"c.theta1": 5.0}, True)
    prepared = prepare_dynamics(model, EvolutionInput(ground, np.linspace(0, 1, 3), frame=frame))
    assert prepared.diagnostics["frame"]["excitation_numbers"]["c.theta1"] == list(range(10))
    population = Population(kind="population", subsystem="c.theta2", level=0)
    [term] = observable_terms(model, population)
    assert [None if f is None else f[0, 0] for f in term.factors][1] == 1


def test_labels_follow_an_explicit_leaf_in_declared_order(tmp_path):
    """Declared state 0 lies above state 1, so the ground state is labelled (1, 0)."""
    (tmp_path / "leaf.toml").write_text(LEVELS.replace("dimensions = [3]", "dimensions = [2]"))
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.savez(
        tmp_path / "levels.npz", H=np.array([[5.0, 0.1], [0.1, 0.0]]), x=x, lower=np.eye(2, k=1)
    )
    source = tmp_path / "system.toml"
    source.write_text(
        THREE.read_text().split("[[model.subsystems]]")[0]
        + '[[model.subsystems]]\nid = "e"\nsource = "leaf.toml"\n'
        + '[[model.subsystems]]\nid = "r"\nkind = "oscillator"\n'
        + 'frequency = { value = 7.0, unit = "GHz" }\nretained_levels = 3\n'
        + '[[model.interactions]]\ncoefficient = { value = 0.05, unit = "GHz" }\n'
        + 'factors = ["e.x", "r.position"]\n'
    )
    model = load_system(source)
    assert solve_spectrum(model, 6).bare_label(0) == (1, 0)
    # The ladder starts from the dressed ground state, taken for the first declared states.
    assert solve_spectrum(model, 6, Labels(method="LX")).bare_label(0) == (0, 0)
    alone = solve_spectrum(load_system(tmp_path / "leaf.toml"), 2)
    assert alone.bare_label(0) is None
    with pytest.raises(ValueError, match="has no bare product states"):
        alone.dressed_index((0,))


def test_explicit_composite_ignores_the_scqubits_unit_setting(tmp_path, monkeypatch):
    declared, _ = _levels(tmp_path)
    source = tmp_path / "system.toml"
    source.write_text(
        THREE.read_text().split("[[model.subsystems]]")[0]
        + '[[model.subsystems]]\nid = "a"\nsource = "levels.toml"\n'
        + '[[model.subsystems]]\nid = "b"\nsource = "levels.toml"\n'
    )
    monkeypatch.setattr(scq, "get_units", lambda: "MHz")
    model = load_system(source)
    np.testing.assert_allclose(
        model.hamiltonian_ghz.full(), np.kron(declared, np.eye(3)) + np.kron(np.eye(3), declared)
    )


def test_bad_composite_references_and_operator_names(tmp_path):
    text = QUBIT_RESONATOR.read_text()
    (tmp_path / "qubit.toml").write_text((QUBIT_RESONATOR.parent / "qubit.toml").read_text())
    source = tmp_path / "system.toml"
    source.write_text(text.replace("q.charge", "q.missing"))
    with pytest.raises(SpecError, match="available"):
        load_system(source)
    source.write_text(text.replace('source = "qubit.toml"', 'source = "../qubit.toml"'))
    with pytest.raises(SpecError, match="beside the composite"):
        load_system(source)
    source.write_text(text.replace('id = "r"', 'id = "q"'))
    with pytest.raises(SpecError, match="unique"):
        load_system(source)
    source.write_text(text)
    (tmp_path / "qubit.toml").write_text(text)
    with pytest.raises(SpecError, match="cannot itself be a composite"):
        load_system(source)


def test_invalid_uniform_prior_is_reported(tmp_path):
    source = tmp_path / "system.toml"
    original = (ROOT / "examples/junction-shunt/system.toml").read_text()
    source.write_text(
        original.replace(
            '{ kind = "uniform", lower = 55.0, upper = 65.0 }',
            '{ kind = "uniform", lower = 60.0, upper = 55.0 }',
        )
    )
    with pytest.raises(SpecError, match="lower < upper"):
        load_system(source)


@pytest.mark.parametrize("second", ["raise", "lower"])
def test_interactions_that_are_hermitian_only_together(tmp_path, second):
    _levels(tmp_path)
    source = tmp_path / "system.toml"
    source.write_text(
        THREE.read_text().split("[[model.subsystems]]")[0]
        + '[[model.subsystems]]\nid = "e"\nsource = "levels.toml"\n'
        + '[[model.subsystems]]\nid = "r"\nkind = "oscillator"\n'
        + 'frequency = { value = 7.0, unit = "GHz" }\nretained_levels = 3\n'
        + "".join(
            '[[model.interactions]]\ncoefficient = { value = 0.05, unit = "GHz" }\n'
            f'factors = ["e.{name}", "r.position"]\n'
            for name in ("lower", second)
        )
    )
    with np.load(tmp_path / "levels.npz") as archive:
        arrays = dict(archive)
    np.savez(tmp_path / "levels.npz", **arrays, **{"raise": np.eye(3, k=-1)})
    leaf = tmp_path / "levels.toml"
    leaf.write_text(leaf.read_text().replace('lower = "lower"', 'lower = "lower", raise = "raise"'))
    if second == "lower":
        with pytest.raises(SpecError, match="must be Hermitian"):
            load_system(source)
    else:
        full = load_system(source).hamiltonian_ghz.full()
        np.testing.assert_allclose(full, full.conj().T, rtol=0, atol=1e-14)


def test_full_matrices_are_formed_when_first_read_in_the_format_of_their_factors(monkeypatch):
    model = load_system(THREE)
    formed = []

    def counted(terms, dimensions):
        formed.append(len(terms))
        return full_matrix(terms, dimensions)

    monkeypatch.setattr("entanglix.models.full_matrix", counted)
    assert "r.position" in model.operators and sorted(model.operators)[0] == "q1.charge"
    assert formed == []
    position = model.operators["r.position"]
    assert model.operators["r.position"] is position and formed == [1]
    # Diagonal and banded factors give a matrix stored by diagonals; so does an identity slot.
    assert type(position.data).__name__ == "Dia"
    assert type(model.hamiltonian_ghz.data).__name__ == "Dia"
    lone = load_system(ROOT / "examples/junction-shunt/system.toml")
    assert type(lone.hamiltonian_ghz.data).__name__ == "Dia"
    assert type(lone.operators["charge"].data).__name__ == "Dense"


def test_interactions_must_be_hermitian_together(tmp_path, monkeypatch):
    """Couplings of Hermitian factors are, without forming a matrix; the rest are added up."""

    def refuse(*_):
        raise AssertionError("formed a matrix during construction")

    with monkeypatch.context() as patched:
        patched.setattr(models, "full_matrix", refuse)
        load_system(THREE)
    _levels(tmp_path)
    with np.load(tmp_path / "levels.npz") as archive:
        arrays = dict(archive)
    np.savez(tmp_path / "levels.npz", **arrays, **{"raise": np.eye(3, k=-1)})
    leaf = tmp_path / "levels.toml"
    leaf.write_text(leaf.read_text().replace('lower = "lower"', 'lower = "lower", raise = "raise"'))
    source = tmp_path / "system.toml"
    base = "".join(
        [
            THREE.read_text().split("[[model.subsystems]]")[0],
            '[[model.subsystems]]\nid = "e"\nsource = "levels.toml"\n',
            '[[model.subsystems]]\nid = "f"\nsource = "levels.toml"\n',
        ]
    )

    def written(coefficient, first, second):
        return (
            f'[[model.interactions]]\ncoefficient = {{ value = {coefficient}, unit = "GHz" }}\n'
            f'factors = ["e.{first}", "f.{second}"]\n'
        )

    exchange = written(0.05, "lower", "raise") + written(0.05, "raise", "lower")
    source.write_text(base + exchange)
    assert len(load_system(source).hamiltonian_terms) == 4
    source.write_text(base + written(0.05, "lower", "raise"))
    with pytest.raises(SpecError, match="must be Hermitian"):
        load_system(source)


def test_a_leaf_may_be_named_system_toml(tmp_path):
    """The name a launch freezes the composite under is not the leaf's."""
    _levels(tmp_path)
    (tmp_path / "levels.toml").rename(tmp_path / "system.toml")
    head = THREE.read_text().split("[model]")[0]
    (tmp_path / "chip.toml").write_text(
        head
        + """[parameters.g]
value = 0.1
unit = "GHz"
[model]
kind = "composite"
[[model.subsystems]]
id = "e"
source = "system.toml"
[[model.subsystems]]
id = "f"
source = "system.toml"
[[model.interactions]]
coefficient = { parameter = "g" }
factors = ["e.x", "f.x"]
"""
    )
    doubled = load_system(tmp_path / "chip.toml", parameters={"g": 0.2})
    assert [term.coefficient_ghz for term in doubled.hamiltonian_terms] == [1, 1, 0.2]
