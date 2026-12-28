"""Plan computation shared by simulation and sweep workers."""

import functools
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from entanglix.models import SystemLoader, choose_solver, eigensystem
from entanglix.protocols import handed_over
from entanglix.protocols.plans import load_plan
from entanglix.quantities import (
    PythonQuantity,
    archived_only,
    evaluate,
    metrics_of,
    named_basis,
    reported_values,
    solve_spectrum,
    trajectory,
)
from entanglix.runner import _digest, _load_record, publish_toml


def create_engine(definition):
    """The engine that dynamics, or a spectrum in JAX, were launched with."""
    if definition.kind == "spectrum":
        from entanglix.engines.spectrum_jax import JaxEigensolver

        return JaxEigensolver()
    if definition.engine == "cudensitymat":
        from entanglix.engines.cudensitymat import CuQuantumIntegrator

        return CuQuantumIntegrator()
    if definition.engine == "dynamiqs":
        from entanglix.engines.dynamiqs_jax import DynamiqsIntegrator

        return DynamiqsIntegrator(device_kind="gpu" if definition.device == "cuda" else "cpu")
    if definition.engine == "qutip-cpu":
        from entanglix.engines import QuTiPIntegrator

        return QuTiPIntegrator()
    from entanglix.engines.selection import EngineSelectionError, load_engine

    integrator, identity = load_engine(definition.engine)
    launch = _load_record(Path(os.environ["ENTANGLIX_RUN_DIR"]) / "run.toml")["launch"]
    if identity["record_sha256"] != launch["selection"].get("record_sha256"):
        raise EngineSelectionError("engine installation changed after launch validation")
    return integrator


def wanted_evolution(loaded, store):
    """A computation's request, for every state only where ``store`` or a quantity needs them."""
    # A quantity receives the whole trajectory, so it stays in memory until then.
    python = any(isinstance(item, PythonQuantity) for item in loaded.definition.quantities.values())
    return replace(loaded.request, final_only=store == "final" and not python)


def solve_together(points, store, solver, engine):
    """Several points' evolutions or lowest states from one call, or a point's own error."""
    if points[0].request is not None:
        return engine.evolve_batch(
            [(point.system, wanted_evolution(point, store)) for point in points]
        )
    definition = points[0].definition
    states = bool(definition.quantities) or store == "eigenvectors"
    systems = [point.system for point in points]
    return engine.lowest_states(systems, definition.levels, states, solver)


def compute(loaded, store=None, solver=None, engine=None, solved=None):
    """One computation's arrays to keep, as ``store`` names them, and how it was done.

    ``solver`` is the one a sweep chose for the spectra of all its points, and ``engine`` the one
    it keeps for them. ``solved`` is what `solve_together` gave the point in a batch.
    """
    definition, system = loaded.definition, loaded.system
    if loaded.definition.kind == "spectrum":
        arrays, data = {}, None
        solver = solver or choose_solver(system, definition.levels, definition.engine)
        if solved is None and solver.startswith("jax"):
            engine = engine or create_engine(definition)
            [solved] = solve_together([loaded], store, solver, engine)
            if isinstance(solved, Exception):
                raise solved
        if definition.quantities:
            data = solve_spectrum(system, definition.levels, definition.labels, solver, solved)
            energies, vectors, method = data.energies_ghz, data.vectors, data.method
        else:
            energies, vectors, method = solved or eigensystem(
                system, definition.levels, states=store == "eigenvectors", solver=solver
            )
        details = {"engine": definition.engine, "diagnostics": {}, "method": method}
        if vectors is not None:
            details["basis"] = named_basis(system)
        if store != "quantities":
            arrays["energies_ghz"] = energies
        if store == "eigenvectors":
            arrays["eigenvectors"] = vectors
            if len(system.bare_energies_ghz) > 1:
                arrays["bare_energies_ghz"] = functools.reduce(
                    np.add.outer, system.bare_energies_ghz
                )
    else:
        result = solved or (engine or create_engine(definition)).evolve(
            system, wanted_evolution(loaded, store)
        )
        states = np.asarray(result.states)
        arrays = {"times_ns": result.times_ns}
        if store == "final":
            arrays["final_state"] = states[-1]
        else:
            arrays["states"] = states
        arrays.update({f"observable.{name}": value for name, value in result.expectations.items()})
        details = {
            "engine": result.engine,
            "method": result.method,
            "diagnostics": result.diagnostics,
        }
        data = trajectory(system, result.times_ns, states, result.expectations)
    computed, unavailable = evaluate(definition.quantities, data, loaded.functions)
    arrays.update(computed)
    return arrays, {**details, "unavailable": unavailable}


def point_values(loaded, arrays):
    return reported_values(loaded.request.observables if loaded.request else {}, arrays)


def execute(plan: Path) -> None:
    run = Path(os.environ["ENTANGLIX_RUN_DIR"])
    launch = _load_record(run / "run.toml")["launch"]
    source = run / "spec/system.toml"
    system = (handed_over() or SystemLoader()).load(source)
    loaded = load_plan(source, plan, system=system)
    if loaded.digest != launch["plan_sha256"]:
        raise ValueError("frozen execution plan digest changed")
    arrays, details = compute(loaded)
    reported = point_values(loaded, arrays)
    output = run / "artifacts/output.npz"
    np.savez(output, **arrays)
    artifacts = {"output": {"path": "artifacts/output.npz", "sha256": _digest(output.read_bytes())}}
    summary = {}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    if loaded.request is None:
        axes.plot(np.arange(len(arrays["energies_ghz"])), arrays["energies_ghz"], "o-")
        axes.set(xlabel="Level", ylabel="Energy (GHz)")
    else:
        for name in loaded.request.observables:
            values = arrays[f"observable.{name}"]
            summary[name] = {
                "initial_real": float(values[0].real),
                "final_real": float(values[-1].real),
                "maximum_magnitude": float(abs(values).max()),
            }
            axes.plot(arrays["times_ns"], values.real, label=f"{name} (real)")
            if np.max(abs(values.imag)) > 1e-12:
                axes.plot(arrays["times_ns"], values.imag, "--", label=f"{name} (imaginary)")
        axes.set(xlabel="Time (ns)", ylabel="Declared observable expectation")
        if loaded.request.observables:
            axes.legend()
    frame = details["diagnostics"].get("frame", {}).get("kind", "lab")
    axes.set_title(f"{details['engine']} / {loaded.definition.device}; {frame} frame")
    plot = run / "artifacts/observables.png"
    figure.savefig(plot)
    plt.close(figure)
    artifacts["plot"] = {
        "path": "artifacts/observables.png",
        "sha256": _digest(plot.read_bytes()),
    }
    publish_toml(
        run / "result.toml",
        {
            "record_version": 2,
            "kind": loaded.definition.kind,
            "device": loaded.definition.device,
            "dimensions": list(loaded.system.dimensions),
            "plan_sha256": loaded.digest,
            "metrics": metrics_of(reported),
            "archived_only": archived_only(reported),
            "summary": summary,
            **details,
            "artifacts": artifacts,
        },
        replace=True,
    )
