"""Check discovery and scoped, same-frame convergence comparisons."""

import math
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from entanglix.corrector import (
    CHECK_DEFINITIONS,
    added_levels,
    load_policy,
    relevant_checks,
    validate_refinement,
)
from entanglix.corrector.checks import (
    STORED_STATES,
    check,
    inapplicable,
    output_checks,
    top_level_populations,
    trace_distance,
)
from entanglix.corrector.reference import embedding_matrix, prepare_refinement
from entanglix.engines.frames import prepare_dynamics
from entanglix.engines.selection import BUILT_IN
from entanglix.evolution import EvolutionInputError, normalize_input
from entanglix.models import full_matrix

WHOLE_WINDOW_LIMIT = "No built-in check measures whole-window error or the accuracy of a rotating-wave approximation."


def refinement_reason(loaded, policy):
    try:
        validate_refinement(
            loaded.definition,
            tomllib.loads(loaded.inputs["system.toml"].read_text()),
            loaded.inputs["system.toml"].parent,
            policy,
            loaded.system,
        )
    except ValueError as exc:
        return str(exc)
    frame = loaded.definition.evolution.frame if loaded.definition.evolution else None
    added = added_levels(loaded.system, loaded.definition.refinement)
    for name, numbers in (frame.excitation_numbers if frame else {}).items():
        if name in added and numbers != list(range(len(numbers))):
            return (
                "refinement extends only the canonical frame excitation numbers 0, 1, ...; "
                f"{name} declares {numbers}"
            )
    return ""


def refined_dimensions(loaded):
    added = added_levels(loaded.system, loaded.definition.refinement)
    return [
        count + added.get(name, 0)
        for name, count in zip(loaded.system.subsystem_ids, loaded.system.dimensions)
    ]


def segment_windows(request, policy):
    count = len(request.times_ns) - 1
    width = min(count, policy.thresholds["segments"]["segment_intervals"])
    windows = list(
        dict.fromkeys((start, start + width) for start in (0, (count - width) // 2, count - width))
    )
    changes = sorted(
        {
            int(index) + 1
            for value in request.drive_amplitudes_ghz.values()
            if np.ndim(value)
            for index in np.flatnonzero(np.diff(value))
        }
    )
    candidates = list(
        dict.fromkeys(
            (max(0, min(index - 1, count - width)), max(0, min(index - 1, count - width)) + width)
            for index in changes
        )
    )
    candidates = [window for window in candidates if window not in windows]
    slots = max(0, policy.thresholds["segments"]["max_segments"] - len(windows))
    if candidates and slots:
        indices = (
            np.linspace(0, len(candidates) - 1, min(slots, len(candidates))).round().astype(int)
        )
        windows.extend(candidates[index] for index in indices)
    return windows[: policy.thresholds["segments"]["max_segments"]], changes


def segment_coverage(request, windows, changes):
    intervals = {i for first, last in windows for i in range(first, last)}
    uncovered = [
        float(request.times_ns[i]) for i in changes if not any(a <= i < b for a, b in windows)
    ]
    return {
        "covered_fraction": len(intervals) / (len(request.times_ns) - 1),
        "uncovered_drive_changes": {
            "count": len(uncovered),
            **({"first_ns": uncovered[0], "last_ns": uncovered[-1]} if uncovered else {}),
        },
        "scope": "local agreement over sampled windows only; no extrapolation",
    }


def segment_tolerance(definition, policy):
    return definition.segment_tolerance or policy.thresholds["segments"]["trace_distance_atol"]


def check_listing(loaded, *, policy=None, timeout_seconds=None, selection=None):
    policy = policy or load_policy()
    definition = loaded.definition
    reason = refinement_reason(loaded, policy)
    dimensions = refined_dimensions(loaded)
    engine = (
        definition.engine
        if definition.device == "cpu" and definition.engine in BUILT_IN
        else "qutip-cpu"
    )
    entries = []
    for name in relevant_checks(definition.kind):
        item = {"name": name, "error_mode": CHECK_DEFINITIONS[name], "available": True}
        if name in {"segments", "spectral_refinement"}:
            problem = reason or (
                "no refinable subsystem"
                if name == "spectral_refinement" and not definition.refinement
                else ""
            )
            item.update(
                engine=engine,
                source_dimensions=list(loaded.system.dimensions),
                refined_dimensions=dimensions,
                refined_dimension=math.prod(dimensions),
            )
            if problem:
                item.update(available=False, reason=problem)
            if name == "segments":
                windows, changes = segment_windows(loaded.request, policy)
                item["windows"] = [
                    {
                        "start_ns": float(loaded.request.times_ns[a]),
                        "end_ns": float(loaded.request.times_ns[b]),
                    }
                    for a, b in windows
                ]
                item["coverage"] = segment_coverage(loaded.request, windows, changes)
                item["tolerance"] = segment_tolerance(definition, policy)
        if name == "diagnostics" and reason:
            item["refined_cutoff_note"] = reason
        entries.append(item)
    return {
        "model": {
            "system_id": loaded.system.id,
            "subsystem_ids": list(loaded.system.subsystem_ids),
            "dimensions": list(loaded.system.dimensions),
            "dimension": math.prod(loaded.system.dimensions),
        },
        "execution": {
            "engine": definition.engine,
            "device": definition.device,
            "output_count": len(loaded.request.times_ns) if loaded.request else definition.levels,
            "selection": selection or {},
            **({"timeout_seconds": timeout_seconds} if timeout_seconds is not None else {}),
        },
        "checks": entries,
        **({"limit": WHOLE_WINDOW_LIMIT} if loaded.request is not None else {}),
    }


def refined_segments(loaded, arrays, policy):
    request = loaded.request
    reason = refinement_reason(loaded, policy)
    if reason:
        return inapplicable("segments", reason, scope="local windows")
    windows, changes = segment_windows(request, policy)
    tolerance = segment_tolerance(loaded.definition, policy)
    entries = []
    with tempfile.TemporaryDirectory(prefix="entanglix-segments-") as directory:
        refined = prepare_refinement(loaded, Path(directory), policy)
        mapping = embedding_matrix(loaded.system, refined.system)
        if refined.definition.engine == "dynamiqs":
            from entanglix.engines.dynamiqs_jax import DynamiqsIntegrator

            integrator = DynamiqsIntegrator(device_kind="cpu")
        else:
            from entanglix.engines import QuTiPIntegrator

            integrator = QuTiPIntegrator()

        def embedded(state):
            return mapping @ state if request.kets else mapping @ state @ mapping.conj().T

        for first, last in windows:
            stored = arrays["states"][first : last + 1]
            start = stored[0]
            checks = []
            if request.kets:
                # An unnormalized ket is reported, then compared as the state it represents.
                norms = np.linalg.norm(stored, axis=1)
                checks.append(
                    check(
                        "stored_norm",
                        float(np.max(abs(norms - 1))),
                        policy.thresholds["output"]["norm_atol"],
                        scope="stored states of this window",
                    )
                )
                start = start / norms[0]
            segment = replace(
                refined.request,
                initial_state=embedded(start),
                times_ns=request.times_ns[first : last + 1],
                drive_amplitudes_ghz={
                    name: value[first:last] if np.ndim(value) else value
                    for name, value in request.drive_amplitudes_ghz.items()
                },
            )
            try:
                normalize_input(refined.system, segment)
            except EvolutionInputError as exc:
                checks.append(
                    check(
                        "restart_state",
                        1,
                        0,
                        scope="stored state used to restart this window",
                        diagnostic=str(exc),
                    )
                )
            else:
                states = integrator.evolve(refined.system, segment).states
                physical, _ = output_checks(
                    np.asarray(states),
                    refined.system.dimensions,
                    policy=policy,
                    scope="every state of the window's own solve",
                )
                distance = max(
                    trace_distance(embedded(state), other)
                    for state, other in zip(stored, states, strict=True)
                )
                checks += [
                    *physical,
                    check(
                        "trace_distance",
                        distance,
                        tolerance,
                        scope="the largest over the window's saved times",
                    ),
                ]
            entries.append(
                {
                    "start_ns": float(segment.times_ns[0]),
                    "end_ns": float(segment.times_ns[-1]),
                    "engine": refined.definition.engine,
                    "dimensions": list(refined.system.dimensions),
                    "rtol": segment.rtol,
                    "atol": segment.atol,
                    "max_steps": segment.max_steps,
                    "checks": checks,
                }
            )
    return {
        "name": "segments",
        "outcome": "fail"
        if any(item["outcome"] == "fail" for entry in entries for item in entry["checks"])
        else "pass",
        "scope": "local convergence comparison in the source frame; inherits accumulated error"
        + (
            "; on QuTiP, so it also compares the engines"
            if loaded.definition.engine not in BUILT_IN
            else ""
        ),
        "segments": entries,
        "coverage": segment_coverage(request, windows, changes),
    }


def stored_states(arrays):
    """The states an output holds, and what they cover."""
    if "states" in arrays:
        return arrays["states"], STORED_STATES
    return arrays["final_state"][None], "the stored final state"


def diagnostics(loaded, arrays, policy):
    states, scope = stored_states(arrays)
    warnings = top_level_populations(states, loaded.system.dimensions, policy=policy, scope=scope)
    values = {"top_level_population": warnings}
    reason = refinement_reason(loaded, policy)
    if reason:
        values["refined_cutoff_omitted"] = reason
    else:
        with tempfile.TemporaryDirectory(prefix="entanglix-diagnostics-") as directory:
            refined = prepare_refinement(loaded, Path(directory), policy)
            mapping = embedding_matrix(loaded.system, refined.system)
            old = np.linalg.eigvalsh(loaded.system.hamiltonian_ghz.full())
            energies, vectors = np.linalg.eigh(refined.system.hamiltonian_ghz.full())
            values["cutoff_shifts_ghz"] = (
                energies[: len(old)] - energies[0] - old + old[0]
            ).tolist()
            values["outside_weights"] = (
                1 - np.sum(abs(mapping.conj().T @ vectors[:, : len(old)]) ** 2, axis=0)
            ).tolist()
    prepared = prepare_dynamics(loaded.system, normalize_input(loaded.system, loaded.request))
    if prepared.frame_levels_ghz is not None:
        full = np.linalg.eigvalsh(loaded.system.hamiltonian_ghz.full())
        projected = full_matrix(prepared.hamiltonian, loaded.system.dimensions).full()
        rwa = np.linalg.eigvalsh(projected + np.diag(prepared.frame_levels_ghz))
        values["full_against_rwa_shifts_ghz"] = (full - full[0] - rwa + rwa[0]).tolist()
    return {
        "name": "diagnostics",
        "scope": f"top-level populations of {scope}; ordered static shifts and weights, not dynamics error estimates",
        "values": values,
    }
