"""Shared evolution conventions and CPU-checkable GPU storage selection."""

from pathlib import Path

import numpy as np
import pytest
from qutip.solver.integrator import IntegratorException

from entanglix.engines import EvolutionInput, EvolutionInputError, QuTiPIntegrator
from entanglix.engines.cudensitymat import local_storage
from entanglix.evolution import expectations
from entanglix.models import TensorTerm, full_matrix, is_hermitian, load_system

TWO_LEVEL = Path(__file__).resolve().parents[1] / "examples/two-level/system.toml"


def test_integrator_contract_and_interval_boundary():
    system = load_system(TWO_LEVEL)
    engine = QuTiPIntegrator()
    assert engine.capabilities().open_system
    assert engine.capabilities().device_kind == "cpu"
    assert not engine.capabilities().batched
    request = EvolutionInput(
        np.array([1, 0]),
        np.array([0.0, 1.0, 2.0]),
        {"excited": (TensorTerm(1, (np.diag([0, 1]),)),)},
        {"x_drive": np.array([0.125, 0.0])},
    )
    result = engine.evolve(system, request)
    assert result.dimensions == (2,)
    assert (result.engine, result.method, result.dtype, result.device) == (
        "qutip-cpu",
        "vern9",
        "complex128",
        "cpu",
    )
    assert result.diagnostics["segments"] == 2
    assert result.diagnostics["max_steps"] == request.max_steps
    assert result.diagnostics["step_limit_scope"] == "per_output_interval"
    assert len(result.states) == len(request.times_ns)
    np.testing.assert_allclose(
        result.expectations["excited"].real[2],
        result.expectations["excited"].real[1] * np.exp(-0.01),
        atol=2e-8,
    )


def test_shared_input_rejects_bad_interval_values_and_nonpositive_states():
    system = load_system(TWO_LEVEL)
    engine = QuTiPIntegrator()
    times = np.array([0.0, 1.0, 2.0])
    with pytest.raises(EvolutionInputError, match="one value per output interval"):
        engine.evolve(
            system, EvolutionInput(np.array([1, 0]), times, drive_amplitudes_ghz={"x_drive": [0.1]})
        )
    with pytest.raises(EvolutionInputError, match="positive semidefinite"):
        engine.evolve(system, EvolutionInput(np.diag([1.1, -0.1]), times))


def test_expectations_from_factors_agree_with_the_full_operator():
    dimensions, rng = (2, 3, 2, 4), np.random.default_rng(5)

    def random(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    # A factor on every subset of the subsystems, the empty one included.
    terms = [
        TensorTerm(
            complex(random()),
            tuple(
                random(size, size) if mask >> k & 1 else None for k, size in enumerate(dimensions)
            ),
        )
        for mask in range(16)
    ]
    kets, states = random(3, 48), random(3, 48, 48)
    for chosen in (terms, *([term] for term in terms)):
        full = full_matrix(chosen, dimensions).full()
        for stack, expected in (
            (kets, [np.vdot(ket, full @ ket) for ket in kets]),
            (states, [np.trace(full @ state) for state in states]),
        ):
            np.testing.assert_allclose(
                expectations(chosen, stack, dimensions), expected, rtol=1e-12
            )


def test_an_observable_is_terms_with_one_factor_per_subsystem():
    system = load_system(TWO_LEVEL.parents[1] / "qubit-resonator/system.toml")
    number = system.operator_terms["r.number"]
    for terms, message in (
        (system.operators["r.number"].full(), "sequence of tensor terms"),
        ([], "sequence of tensor terms"),
        ([np.eye(30)], "one factor per subsystem"),
        ([TensorTerm(1, (np.eye(30),))], "one factor per subsystem"),
        ([TensorTerm(1, (np.eye(5), None))], "sizes"),
        ([TensorTerm(1, (None, np.full((5, 5), np.nan)))], "finite"),
        ([TensorTerm(np.inf, number[0].factors)], "finite"),
        ([TensorTerm(1, (None, "number"))], "numeric"),
    ):
        request = EvolutionInput(np.eye(30)[0], np.array([0.0, 1.0]), {"n": terms})
        with pytest.raises(EvolutionInputError, match=f"observable 'n'.*{message}"):
            QuTiPIntegrator().evolve(system, request)


def test_hermitian_sums_are_recognized_from_the_subsystems_they_act_on(monkeypatch):
    lower, raising, formed = np.eye(3, k=1), np.eye(3, k=-1), []

    def counted(terms, dimensions):
        formed.append(tuple(dimensions))
        return full_matrix(terms, dimensions)

    monkeypatch.setattr("entanglix.models.full_matrix", counted)
    exchange = [TensorTerm(2j, (None, lower, raising)), TensorTerm(-2j, (None, raising, lower))]
    assert is_hermitian([TensorTerm(1, (None, lower + raising, None))]) and formed == []
    assert is_hermitian(exchange) and not is_hermitian(exchange[:1])
    assert is_hermitian([TensorTerm(1, (None, 1j * np.eye(3), 1j * np.eye(3)))])
    assert not is_hermitian([TensorTerm(1j, (None, None, None))])
    # The first subsystem stands in with one level.
    assert formed == [(1, 3, 3), (1, 3, 3), (1, 3, 3), (1,)]


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "10", None])
def test_shared_input_rejects_invalid_step_limit(limit):
    system = load_system(TWO_LEVEL)
    with pytest.raises(EvolutionInputError, match="max_steps must be a positive integer"):
        QuTiPIntegrator().evolve(
            system, EvolutionInput(np.array([1, 0]), np.array([0.0, 1.0]), max_steps=limit)
        )


def test_cpu_step_limit_is_applied():
    system = load_system(TWO_LEVEL)
    with pytest.raises(IntegratorException, match="step"):
        QuTiPIntegrator().evolve(
            system,
            EvolutionInput(np.array([1, 1j]) / np.sqrt(2), np.array([0.0, 1.0]), max_steps=1),
        )


def test_cpu_composite_matches_exact_liouvillian(composite_evolution_reference):
    system, request, expected = composite_evolution_reference
    result = QuTiPIntegrator().evolve(system, request)
    residual = max(np.linalg.norm(a - b) for a, b in zip(result.states, expected))
    assert residual < 1e-7, residual
    assert result.diagnostics["max_steps"] == request.max_steps


def test_local_storage_rule_at_sixteen_diagonals():
    assert local_storage(np.eye(16)) == "Dense"
    assert local_storage(np.eye(17)) == "Dia"
    narrow = np.eye(20)
    for offset in range(1, 8):
        narrow += np.eye(20, k=offset) + np.eye(20, k=-offset)
    assert local_storage(narrow) == "Dia"  # 15 occupied diagonals.
    wide = narrow + np.eye(20, k=8) + np.eye(20, k=-8)
    assert local_storage(wide) == "Dense"  # 17 occupied diagonals.
