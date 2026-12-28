"""Numerical residuals and scoped reports, shared with engine acceptance tests."""

import math

import numpy as np

from entanglix.corrector import load_policy

STORED_STATES = "every stored state at every output time"


def physical_residuals(states):
    """Residuals of a sequence of kets or of density matrices."""
    states = np.asarray(states)
    if (
        states.ndim not in {2, 3}
        or states.shape[1] != states.shape[-1]
        or not np.isfinite(states).all()
    ):
        raise ValueError("stored states must be a finite sequence of kets or density matrices")
    if states.ndim == 2:
        return {"norm_error": float(np.max(abs(np.linalg.norm(states, axis=1) - 1)))}
    return {
        "trace_error": float(np.max(abs(np.trace(states, axis1=1, axis2=2) - 1))),
        "hermiticity_error": float(
            np.max(np.linalg.norm(states - states.conj().transpose(0, 2, 1), axis=(1, 2)))
        ),
        "minimum_eigenvalue": float(
            np.linalg.eigvalsh((states + states.conj().transpose(0, 2, 1)) / 2).min()
        ),
    }


def check(name, residual, tolerance, *, scope, minimum=False, **details):
    passed = residual >= tolerance if minimum else residual <= tolerance
    return {
        "name": name,
        "scope": scope,
        "outcome": "pass" if passed else "fail",
        "residual": float(residual),
        "tolerance": float(tolerance),
        **details,
    }


def inapplicable(name, reason, *, scope):
    return {"name": name, "scope": scope, "outcome": "inapplicable", "reason": reason}


def trace_distance(first, second):
    """Half the trace norm of the difference of two density matrices, or of two kets' projectors.

    Kets are normalized here; the component of one orthogonal to the other keeps full precision
    where `1 - |overlap|^2` does not.
    """
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        return math.inf
    if first.ndim == 1:
        first, second = first / np.linalg.norm(first), second / np.linalg.norm(second)
        return float(np.linalg.norm(second - first * np.vdot(first, second)))
    difference = first - second
    return float(abs(np.linalg.eigvalsh((difference + difference.conj().T) / 2)).sum() / 2)


def output_checks(states, dimensions, *, policy=None, scope=STORED_STATES):
    policy = policy or load_policy()
    states = np.asarray(states)
    if states.shape[1:] != (math.prod(dimensions),) * (states.ndim - 1):
        raise ValueError("stored state dimensions do not match the validated model")
    residuals = physical_residuals(states)
    limits = policy.thresholds["output"]
    warnings = top_level_populations(states, dimensions, policy=policy, scope=scope)
    if "norm_error" in residuals:
        norm = check("norm", residuals["norm_error"], limits["norm_atol"], scope=scope)
        return [norm], warnings
    checks = [
        check("trace", residuals["trace_error"], limits["trace_atol"], scope=scope),
        check(
            "hermiticity", residuals["hermiticity_error"], limits["hermiticity_atol"], scope=scope
        ),
        check(
            "positivity",
            residuals["minimum_eigenvalue"],
            limits["minimum_eigenvalue"],
            scope=scope,
            minimum=True,
        ),
    ]
    return checks, warnings


def top_level_populations(states, dimensions, *, policy, scope=STORED_STATES):
    limits = policy.thresholds["output"]
    populations = abs(states) ** 2 if states.ndim == 2 else np.diagonal(states, 0, 1, 2).real
    populations = populations.reshape((len(states), *dimensions))
    warnings = []
    for axis in range(len(dimensions)):
        top = np.take(populations, dimensions[axis] - 1, axis=axis + 1)
        severity = float(np.max(top.reshape(len(states), -1).sum(axis=1)))
        warnings.append(
            {
                "name": "top_level_population",
                "subsystem_index": axis,
                "scope": scope,
                "population": severity,
                "threshold": limits["top_level_population_warning"],
                "triggered": severity > limits["top_level_population_warning"],
            }
        )
    return warnings
