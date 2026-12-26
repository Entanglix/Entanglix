"""Sweep gate and job behind the runner's inherited start barrier."""

import itertools
import multiprocessing
import os
import threading
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from entanglix.engines.selection import BUILT_IN, EngineSelectionError
from entanglix.models import choose_solver
from entanglix.protocols import handed_over
from entanglix.protocols._plan_job import compute, create_engine, point_values
from entanglix.protocols.sweep import load_sweep
from entanglix.quantities import (
    archived_only,
    assemble_grids,
    metric_name,
    metrics_of,
    named_basis,
    number_grids,
)
from entanglix.runner import (
    _digest,
    _load_record,
    check_frozen,
    failure_message,
    publish_toml,
)

# BLAS and OpenMP libraries read these; JAX can create further threads of its own.
THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def draw_metric(axes, grid_axes, values, name):
    grid_axes = [axis for axis in grid_axes if len(axis.values) > 1]
    values = values.squeeze()
    if len(grid_axes) == 1:
        axes.plot(grid_axes[0].values, values, "o-")
        axes.set(xlabel=grid_axes[0].id, ylabel=name)
    elif len(grid_axes) == 2:
        image = axes.pcolormesh(
            grid_axes[0].values, grid_axes[1].values, values.T, shading="nearest"
        )
        axes.set(xlabel=grid_axes[0].id, ylabel=grid_axes[1].id)
        axes.figure.colorbar(image, ax=axes, label=name)
    else:
        axes.plot(values.ravel(), "o-")
        axes.set(xlabel="Point index (last axis varies fastest)", ylabel=name)


def compute_point(points, kept, run, store, solver, entry, frozen):
    """Compute and publish one point; returns its index, values, what it lacks, and files.

    ``kept`` holds the built-in engine that a process uses for all its points.
    """
    index = entry["index"]
    target = run / "artifacts/points" / f"{index:06d}"
    target.mkdir(parents=True)
    error = values = None
    unavailable = []
    try:
        point = points[index]
        # A plugin's engine may hold on to its first model, so every point gets a new one.
        if point.request is not None and point.definition.engine in BUILT_IN and not kept:
            kept["engine"] = create_engine(point.definition)
        arrays, details = compute(point, store, solver, **kept)
        values = point_values(point, arrays)
        unavailable = details["unavailable"]
    except EngineSelectionError:
        raise
    except Exception as exc:
        traceback.print_exc()
        error = failure_message(exc) or type(exc).__name__
        # A failed solve can leave an engine unusable, so the next point gets a new one.
        kept.clear()
    # A failure is the point's own only on its frozen inputs; a changed one ends the sweep.
    check_frozen(run, frozen)
    if error is not None:
        files = ("failure.toml",)
        publish_toml(
            target / "failure.toml",
            {
                "record_version": 1,
                "index": index,
                "coordinate": entry["coordinate"],
                "error": error,
                "plan_sha256": entry["plan_sha256"],
            },
        )
    else:
        files = ("output.npz", "result.toml")
        temporary = target / "output.tmp.npz"
        np.savez(temporary, **arrays)
        output = target / "output.npz"
        temporary.replace(output)
        record = {
            "record_version": 2,
            "index": index,
            "coordinate": entry["coordinate"],
            "plan_sha256": point.digest,
            "metrics": metrics_of(values),
            "archived_only": archived_only(values),
            "dimensions": list(point.system.dimensions),
            "device": point.definition.device,
            "output_sha256": _digest(output.read_bytes()),
            **details,
        }
        publish_toml(target / "result.toml", record)
    artifacts = {
        f"point_{index}_{name.split('.')[0]}": {
            "path": str((target / name).relative_to(run)),
            "sha256": _digest((target / name).read_bytes()),
        }
        for name in files
    }
    return index, values, unavailable, error, artifacts


def start_worker(points):
    """Prepare a worker with its own copy of the points' loader; it ends with the job."""
    global worker_state
    threading.Thread(target=end_with_job, daemon=True).start()
    worker_state = points, {}


def end_with_job():
    # A killed job would otherwise leave its workers waiting, and the run active.
    multiprocessing.parent_process().join()
    os._exit(1)


def work(*task):
    return compute_point(*worker_state, *task)


def computed(loaded, tasks):
    """Each point's outcome as it finishes, from this process or from the workers."""
    if loaded.workers == 1:
        kept = {}
        for task in tasks:
            yield compute_point(loaded.points, kept, *task)
        return
    # Workers share the cores, so each one's numerical libraries use a single thread.
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    remaining = iter(tasks)
    try:
        with ProcessPoolExecutor(
            loaded.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=start_worker,
            initargs=(loaded.points,),
        ) as pool:
            # One point for each worker: the pool starts anything queued even after an error.
            running = {
                pool.submit(work, *task) for task in itertools.islice(remaining, loaded.workers)
            }
            while running:
                done, running = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
                running |= {
                    pool.submit(work, *task) for task in itertools.islice(remaining, len(done))
                }
    except BrokenProcessPool as exc:
        raise RuntimeError(
            "a sweep worker ended unexpectedly; exhausted memory is a possible cause"
        ) from exc


def extremes(values):
    if np.isnan(values).all():
        return {}
    return {
        "minimum": float(np.nanmin(values)),
        "maximum": float(np.nanmax(values)),
        "minimum_point": int(np.nanargmin(values)),
        "maximum_point": int(np.nanargmax(values)),
    }


def execute(path):
    run = Path(os.environ["ENTANGLIX_RUN_DIR"])
    loaded = load_sweep(path.parent, loader=handed_over())
    manifest = _load_record(run / "run.toml")
    if loaded.digest != manifest["launch"]["plan_sha256"]:
        raise ValueError("frozen sweep digest changed")
    frozen = {}
    for name, digest in manifest["spec_sha256"].items():
        frozen.setdefault(str(Path(name).parent), {})[name] = digest
    entries = loaded.manifest["points"]
    # A value can make a stored operator sparse, so no point chooses its own solver.
    definition = loaded.base.definition
    solver = None
    if definition.kind == "spectrum":
        solver = choose_solver(loaded.system, definition.levels, definition.device)
    tasks = [
        (run, loaded.store, solver, entry, frozen[f"points/{index:06d}"])
        for index, entry in enumerate(entries)
    ]
    artifacts, rows, failed, unavailable = {}, {}, [], []
    count = len(entries)
    for index, values, missing, error, files in computed(loaded, tasks):
        artifacts.update(files)
        coordinate = entries[index]["coordinate"]
        if error is not None:
            failed.append({"index": index, "coordinate": coordinate, "error": error})
            print(f"point {index + 1}/{count} failed: {error}", flush=True)
            continue
        rows[index] = values
        unavailable += [{"index": index, "coordinate": coordinate, **item} for item in missing]
        print(f"point {index + 1}/{count} completed: {metrics_of(values)}", flush=True)
    failed.sort(key=lambda item: item["index"])
    unavailable.sort(key=lambda item: item["index"])
    if not rows:
        raise ValueError(f"every point failed; point 0: {failed[0]['error']}")
    shape = loaded.manifest["shape"]
    grids = assemble_grids(loaded.base, rows, shape)
    numbers = number_grids(grids, shape)
    output = run / "artifacts/output.npz"
    np.savez(output, **grids)
    artifacts["output"] = {
        "path": str(output.relative_to(run)),
        "sha256": _digest(output.read_bytes()),
    }
    vectors = definition.kind == "spectrum" and (
        definition.quantities or loaded.store == "eigenvectors"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotted = {
        metric_name(name): np.abs(values) if values.dtype.kind == "c" else values
        for name, values in grids.items()
        if metric_name(name) and values.shape == tuple(shape)
    }
    for plot_index, (name, values) in enumerate(plotted.items()):
        figure, axes = plt.subplots()
        label = name if name in numbers else f"|{name}|"
        draw_metric(axes, loaded.definition.axes, values, label)
        figure.tight_layout()
        plot = run / "artifacts" / f"metric-{plot_index}.png"
        figure.savefig(plot)
        plt.close(figure)
        artifacts[f"plot_{name}"] = {
            "path": str(plot.relative_to(run)),
            "sha256": _digest(plot.read_bytes()),
        }
    publish_toml(
        run / "result.toml",
        {
            "record_version": 2,
            "kind": loaded.manifest["kind"],
            "engine": loaded.base.definition.engine,
            "device": loaded.base.definition.device,
            "dimensions": list(loaded.system.dimensions),
            "plan_sha256": loaded.digest,
            "shape": shape,
            "store": loaded.store,
            **({"basis": named_basis(loaded.system)} if vectors else {}),
            "workers": loaded.workers,
            **({"threads_per_worker": 1} if loaded.workers > 1 else {}),
            "failed_points": failed,
            "unavailable": unavailable,
            "metrics": {name: values.tolist() for name, values in numbers.items()},
            "archived_only": [
                metric_name(name)
                for name in grids
                if metric_name(name) and metric_name(name) not in numbers
            ],
            "summary": {name: extremes(values) for name, values in numbers.items()},
            "smallest_overlaps": {
                name.partition(".")[2]: float(np.nanmin(values))
                for name, values in grids.items()
                if name.startswith("overlap.") and not np.isnan(values).all()
            },
            "artifacts": artifacts,
        },
        replace=True,
    )


if __name__ == "__main__":
    from entanglix.protocols._simulate_job import main

    raise SystemExit(main("sweep"))
