"""Construct one refined CPU plan, keeping tensor order and eigenstate gauge."""

import shutil
import tomllib
from pathlib import Path

import numpy as np
import tomli_w

from entanglix.engines.selection import BUILT_IN
from entanglix.models import load_system
from entanglix.protocols.plans import SPECTRUM_ENGINES, load_plan


def _phases(pairs, count):
    # Align independently diagonalized retained eigenstates using local operators.
    # A spanning forest allows symmetries that split the operator algebra into sectors.
    edges = []
    for old, new in pairs:
        for first in range(count):
            for second in range(first + 1, count):
                weight = min(abs(old[first, second]), abs(new[first, second]))
                if weight > 1e-10:
                    ratio = old[first, second] / new[first, second]
                    edges.append((-weight, first, second, ratio / abs(ratio)))
    phases = np.ones(count, dtype=complex)
    edges.sort(key=lambda edge: edge[:3])
    known = set()
    for root in range(count):
        if root in known:
            continue
        known.add(root)
        while True:
            edge = next(
                (edge for edge in edges if (edge[1] in known) != (edge[2] in known)),
                None,
            )
            if edge is None:
                break
            _, first, second, ratio = edge
            if first in known:
                phases[second] = phases[first] * ratio
                known.add(second)
            else:
                phases[first] = phases[second] / ratio
                known.add(first)
    return phases


def embed_state(system, refined, state):
    phases = np.array([1], dtype=complex)
    for axis, count in enumerate(system.dimensions):
        pairs = [
            (old.factors[axis], new.factors[axis])
            for name, terms in sorted(system.operator_terms.items())
            for old, new in zip(terms, refined.operator_terms[name], strict=True)
            if old.factors[axis] is not None
        ]
        phases = np.kron(phases, _phases(pairs, count))
    indices = np.ravel_multi_index(
        np.unravel_index(np.arange(len(phases)), system.dimensions), refined.dimensions
    )
    state = np.asarray(state)
    if state.ndim == 1:
        result = np.zeros(np.prod(refined.dimensions), dtype=complex)
        result[indices] = state * phases
    else:
        result = np.zeros((np.prod(refined.dimensions),) * 2, dtype=complex)
        result[np.ix_(indices, indices)] = phases[:, None] * state * phases.conj()[None, :]
    return result


def embedding_matrix(system, refined):
    """Map the ordered source basis into the refined basis with aligned phases."""
    return np.column_stack(
        [embed_state(system, refined, state) for state in np.eye(np.prod(system.dimensions))]
    )


def write_refined_system(inputs, refinement, directory: Path) -> Path:
    """Copy the frozen inputs into ``directory`` and refine its system.toml and sources."""
    for name, path in inputs.items():
        shutil.copyfile(path, directory / name)
    document = tomllib.loads((directory / "system.toml").read_text())
    model = document["model"]

    def refine(leaf, step):
        target = leaf.get("truncation", leaf["model"])
        if step.retained_levels_step is not None:
            target["retained_levels"] += step.retained_levels_step
        for name, increment in step.cutoff_steps.items():
            if name == "cutoff":
                target["cutoff"] += increment
            else:
                target["cutoffs"][name] += increment
        if step.hierarchy_levels_steps:
            target["hierarchy_levels"] = [
                count + increment
                for count, increment in zip(
                    target["hierarchy_levels"], step.hierarchy_levels_steps, strict=True
                )
            ]

    if model["kind"] == "composite":
        for index, item in enumerate(model["subsystems"]):
            step = refinement.get(item["id"])
            if step is None:
                continue
            if "source" in item:
                leaf = tomllib.loads((directory / item["source"]).read_text())
                refine(leaf, step)
                # Two subsystems may share a file but request different refinements.
                name = f"refined-subsystem-{index}.toml"
                while (directory / name).exists():
                    name = "refined-" + name
                (directory / name).write_text(tomli_w.dumps(leaf))
                item["source"] = name
            else:
                refine({"model": item}, step)
    elif refinement:
        refine(document, refinement[document["id"]])
    (directory / "system.toml").write_text(tomli_w.dumps(document))
    return directory / "system.toml"


def refinement_engine(definition) -> str:
    """The CPU engine that solves the refined model of a computation."""
    if definition.kind == "spectrum":
        [engine] = SPECTRUM_ENGINES["cpu"]
        return engine
    # Only a built-in CPU engine refines its own run, so no check needs a plugin.
    kept = definition.device == "cpu" and definition.engine in BUILT_IN
    return definition.engine if kept else "qutip-cpu"


def prepare_refinement(loaded, directory: Path, policy):
    """Write a combined refinement; returned plan is validated before any solve."""
    refined = load_system(
        write_refined_system(loaded.inputs, loaded.definition.refinement, directory)
    )
    plan = loaded.definition.model_dump(exclude_none=True, exclude={"quantities", "labels"})
    plan.update(engine=refinement_engine(loaded.definition), device="cpu")
    if loaded.request is not None:
        # Checks compare the refined model's states, so it needs no observable or quantity.
        plan["evolution"]["observables"] = {}
        evolution = plan["evolution"]
        if "frame" in evolution:
            # Canonical excitation numbers extend with the added retained levels.
            sizes = dict(zip(refined.subsystem_ids or (refined.id,), refined.dimensions))
            for name, numbers in evolution["frame"]["excitation_numbers"].items():
                if numbers == list(range(len(numbers))):
                    numbers[:] = range(sizes[name])
        factor = policy.thresholds["refinement"]["tolerance_factor"]
        evolution["rtol"] = min(evolution["rtol"] * factor, policy.thresholds["refinement"]["rtol"])
        evolution["atol"] = min(evolution["atol"] * factor, policy.thresholds["refinement"]["atol"])
        # Retain the numerical initial state in the same ordered low-level subspace.
        name = "reference-state.npz"
        while (directory / name).exists():
            name = "refined-" + name
        np.savez(
            directory / name,
            initial_state=embed_state(loaded.system, refined, loaded.request.initial_state)
            if loaded.definition.refinement
            else loaded.request.initial_state,
        )
        evolution["array_file"] = name
        evolution["initial_state"] = "initial_state"
    (directory / "plan.toml").write_text(tomli_w.dumps(plan))
    return load_plan(directory / "system.toml", directory / "plan.toml")
