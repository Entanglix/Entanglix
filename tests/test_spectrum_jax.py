"""The lowest states of several models from one JAX call, against full diagonalizations."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from entanglix.engines import spectrum_jax
from entanglix.engines.spectrum_jax import JaxEigensolver
from entanglix.models import ConstructedSystem, TensorTerm, choose_solver, eigensystem

DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]
ENGINES = ["jax-davidson", "jax-filter"]


def on(modes, **matrices):
    """A term's factors: ``m0`` acts on the first mode."""
    return tuple(matrices.get(f"m{mode}") for mode in range(modes))


def chain(sizes, frequencies, couplings, imaginary=()):
    """Oscillators with a coupling between neighbours, by charges where ``imaginary`` names it."""
    terms = []
    lower = [np.diag(np.sqrt(np.arange(1.0, size)), 1) for size in sizes]
    for mode, (size, frequency) in enumerate(zip(sizes, frequencies)):
        level = np.arange(size)
        energies = np.diag(frequency * level - 0.1 * level * (level - 1))
        terms.append(TensorTerm(1.0, on(len(sizes), **{f"m{mode}": energies})))
    for mode, coupling in enumerate(couplings):
        pair = {}
        for side in (mode, mode + 1):
            charge = f"{mode}{side}" in imaginary
            step = lower[side]
            pair[f"m{side}"] = 1j * (step - step.T) if charge else step + step.T
        terms.append(TensorTerm(coupling, on(len(sizes), **pair)))
    return ConstructedSystem("m", tuple(sizes), "declared", {}, tuple(terms), {})


def qubits(count, coupling):
    """A ring of equal qubits."""
    terms = [
        TensorTerm(5.0, on(count, **{f"m{mode}": np.diag([0.0, 1.0])})) for mode in range(count)
    ]
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    for mode in range(count):
        pair = {f"m{mode}": flip, f"m{(mode + 1) % count}": flip}
        terms.append(TensorTerm(coupling, on(count, **pair)))
    return ConstructedSystem("m", (2,) * count, "declared", {}, tuple(terms), {})


def exchange(size, frequencies, couplings):
    """Modes that only exchange excitations, so that nothing changes their total number."""
    sizes, pairs = (size,) * len(frequencies), [coupling / 2 for coupling in couplings]
    names = tuple(f"{mode}{side}" for mode in range(len(pairs)) for side in (mode, mode + 1))
    terms = chain(sizes, frequencies, pairs).hamiltonian_terms
    terms += chain(sizes, frequencies, pairs, names).hamiltonian_terms[len(sizes) :]
    return ConstructedSystem("m", sizes, "declared", {}, terms, {})


def lost(size):
    """One level far below many equal ones: a block of products with H has only two directions."""
    energies = np.diag([0.0, *[1.0] * (size - 1)])
    return ConstructedSystem(
        "m", (size, 1), "declared", {}, (TensorTerm(1.0, (energies, None)),), {}
    )


def check(system, outcome, levels):
    """The outcome holds the lowest states, each within its own group of equal levels."""
    energies, vectors, _ = outcome
    full = system.hamiltonian_ghz.full()
    exact, states = np.linalg.eigh(full)
    np.testing.assert_allclose(energies, exact[:levels], rtol=0, atol=1e-9)
    assert np.linalg.norm(full @ vectors - vectors * energies, axis=0).max() < 2e-8
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(levels), rtol=0, atol=1e-10)
    for level in range(levels):
        group = states[:, abs(exact - exact[level]) < 1e-6]
        assert np.linalg.norm(group.conj().T @ vectors[:, level]) == pytest.approx(1, abs=1e-9)


CASES = {
    "real": (5, [chain((6, 30), (5 + 0.1 * k, 6.2), [0.05]) for k in range(3)]),
    "charges": (
        5,
        [chain((6, 30), (5 + 0.1 * k, 6.2), [0.05], ("00", "01")) for k in range(3)],
    ),
    "complex": (
        5,
        [chain((5, 4, 9), (5, 5.5 + 0.1 * k, 6), [0.05, 0.08], ("00",)) for k in range(3)],
    ),
    # A coupling that is zero at one point, or at all.
    "a zero coupling": (5, [chain((6, 30), (5, 6.2), [0.05 * k]) for k in range(3)]),
    "no coupling": (5, [chain((6, 30), (5 + 0.1 * k, 6.2), [0.0]) for k in range(3)]),
    # Three equal modes have 1, 3 and 6 equal levels.
    "equal levels, whole": (4, [chain((6, 6, 6), (5 + k,) * 3, [0.0, 0.0]) for k in range(2)]),
    "equal levels, cut": (3, [chain((6, 6, 6), (5 + k,) * 3, [0.0, 0.0]) for k in range(2)]),
    "equal levels, coupled": (6, [qubits(8, 0.01), qubits(8, 0.02)]),
    "lost directions": (6, [lost(200), lost(200)]),
    # The lowest levels have more excitations than any of the lowest states without coupling.
    "hidden levels": (3, [exchange(6, (5.0,) * 3, [4.0 + k] * 2) for k in range(2)]),
    "small": (5, [chain((6, 5), (5 + 0.1 * k, 6.2), [0.05]) for k in range(3)]),
    "small, complex": (30, [chain((6, 5), (5, 6 + k), [0.05], ("00",)) for k in range(3)]),
    "small, cut": (3, [chain((4, 4, 4), (5 + k,) * 3, [0.0, 0.0]) for k in range(2)]),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", CASES)
def test_a_batch_finds_the_states_of_full_diagonalizations(case, engine, device):
    pytest.importorskip("jax")
    levels, systems = CASES[case]
    method = choose_solver(systems[0], levels, engine)
    assert method == ("jax-eigh" if case.startswith("small") else engine)
    together = JaxEigensolver(device).lowest_states(systems, levels, True, method)
    for system, outcome in zip(systems, together, strict=True):
        assert outcome[2] == method
        check(system, outcome, levels)
        solver = JaxEigensolver(device)
        [alone] = solver.lowest_states([system], levels, True, method)
        check(system, alone, levels)
        [(energies, states, _)] = solver.lowest_states([system], levels, False, method)
        assert states is None
        np.testing.assert_allclose(energies, outcome[0], rtol=0, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "offsets, couplings",
    [
        ((27, 30, 24, 21, 18, 15, 12, 9, 6, 3, 0), [0.029] + [1e-6] * 9),
        ((27, 30, 600, 0, 3, 6, 9, 12, 15, 18, 21, 24), [0.0286] + [1e-5] * 10),
    ],
)
def test_davidson_finds_a_level_just_below_many_others(offsets, couplings, device):
    """The first pair's coupling lowers a level that is not among the lowest bare states."""
    pytest.importorskip("jax")
    frequencies = [5 + 0.001 * offset for offset in offsets]
    one_excitation = np.diag(frequencies) + np.diag(couplings, 1) + np.diag(couplings, -1)
    expected = [0, np.linalg.eigvalsh(one_excitation)[0]]
    system = exchange(2, frequencies, couplings)
    harder = exchange(2, frequencies, [0.9, *couplings[1:]])
    solver = JaxEigensolver(device)
    [alone] = solver.lowest_states([system], 2, False, "jax-davidson")
    beside, _ = solver.lowest_states([system, harder], 2, False, "jax-davidson")
    for energies, *_ in (alone, beside):
        np.testing.assert_allclose(energies, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_a_point_that_does_not_converge_leaves_the_others(device):
    """The block cuts through a group of 28 levels that are only about 1e-6 GHz apart."""
    pytest.importorskip("jax")
    systems = [qubits(8, 0.01), qubits(8, 1e-6), qubits(8, 0.02)]
    solver = JaxEigensolver(device)
    first, error, last = solver.lowest_states(systems, 12, True, "jax-filter")
    assert "the 12 lowest states did not converge" in str(error)
    check(systems[0], first, 12)
    check(systems[2], last, 12)
    # A full diagonalization has no such limit.
    [found] = solver.lowest_states([systems[1]], 12, True, "jax-eigh")
    np.testing.assert_allclose(
        found[0], np.linalg.eigvalsh(systems[1].hamiltonian_ghz.full())[:12], rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("device", DEVICES)
def test_davidson_that_does_not_converge_names_the_filter(device, monkeypatch):
    pytest.importorskip("jax")
    # Read when JAX compiles, so no other test may use this size.
    monkeypatch.setattr(spectrum_jax, "MOST_ROUNDS", 10)
    systems = [chain((7, 23), (5, 6.2), [coupling]) for coupling in (0.05, 5.0, 0.1)]
    first, error, last = JaxEigensolver(device).lowest_states(systems, 5, True, "jax-davidson")
    assert "did not converge" in str(error) and "try engine jax-filter" in str(error)
    check(systems[0], first, 5)
    check(systems[2], last, 5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ENGINES)
def test_later_batches_reuse_compilation(method, device, caplog):
    """A smaller batch is filled up, and a coupling that it lacks is kept as zeros."""
    jax = pytest.importorskip("jax")
    solver = JaxEigensolver(device)
    systems = [chain((6, 31), (5 + 0.1 * k, 6.2), [0.05 * (k < 3)]) for k in range(5)]
    solver.lowest_states(systems[:3], 5, True, method)
    with caplog.at_level(logging.WARNING), jax.log_compiles(True):
        found = solver.lowest_states(systems[3:], 5, True, method)
        found += solver.lowest_states(systems[4:], 5, True, method)
    assert not [record.message for record in caplog.records if "Compiling " in record.message]
    assert len(found) == 3
    for system, outcome in zip([*systems[3:], systems[4]], found, strict=True):
        check(system, outcome, 5)


def test_a_batch_size_fills_the_gpu_within_its_memory(monkeypatch):
    limit = {"bytes_limit": 2**36}
    device = SimpleNamespace(memory_stats=lambda: limit)
    jax = SimpleNamespace(devices=lambda kind: [device])
    monkeypatch.setattr(spectrum_jax, "configured_jax", lambda: jax)
    solver, small, large = (
        JaxEigensolver(),
        chain((5, 6), (5, 6), [0.1]),
        chain((50, 60), (5, 6), [0.1]),
    )
    assert solver.batch_size(small, 5, "jax-eigh") == 1_000_000 // 30
    assert solver.batch_size(large, 6, "jax-davidson") == 1_000_000 // 3000
    limit["bytes_limit"] = 2**30
    # The numbers for each model: its solve's, and its small matrices.
    for method, levels, solve in (
        ("jax-eigh", 200, 6 * 3000**2),
        ("jax-filter", 6, 3000 * 32 * 14),
        ("jax-davidson", 60, 3000 * (90 + 600)),
    ):
        numbers = solve + 2 * (50**2 + 60**2)
        assert solver.batch_size(large, levels, method) == max(1, 2**29 // (16 * numbers))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("sizes", "levels", "full"),
    [
        ((8, 16), 1, True),
        ((3, 43), 6, False),
        ((20, 20), 19, False),
        ((20, 20), 20, True),
        ((20, 20), 400, True),
    ],
)
def test_the_size_and_the_levels_pick_the_method(sizes, levels, full, engine):
    method = choose_solver(chain(sizes, (5, 6), [0.1]), levels, engine)
    assert method == ("jax-eigh" if full else engine)


def test_scipy_does_not_solve_in_place_of_jax():
    with pytest.raises(ValueError, match="no solver jax-eigh"):
        eigensystem(chain((5, 6), (5, 6), [0.1]), 3, solver="jax-eigh")
