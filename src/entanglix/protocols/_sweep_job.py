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

from entanglix.corrector.metrics import metric_values
from entanglix.engines.selection import EngineSelectionError
from entanglix.models import SystemLoader
from entanglix.protocols._plan_job import compute
from entanglix.protocols.sweep import Points, load_sweep
from entanglix.runner import _digest, _load_record, failure_message, publish_toml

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


def compute_point(points, run, entry, frozen):
    """Compute and publish one point; returns its index, metrics or error, and files."""
    index = entry["index"]
    target = run / "artifacts/points" / f"{index:06d}"
    target.mkdir(parents=True)
    error = metrics = None
    try:
        point = points[index]
        arrays, details = compute(point)
        metrics = metric_values(point.definition.metrics, arrays)
    except EngineSelectionError:
        raise
    except Exception as exc:
        traceback.print_exc()
        error = failure_message(exc) or type(exc).__name__
    # A failure is the point's own only on its frozen inputs; a changed one ends the sweep.
    for name, digest in frozen.items():
        if _digest((run / "spec" / name).read_bytes()) != digest:
            raise ValueError(f"frozen input digest mismatch: {name}")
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
            "index": index,
            "coordinate": entry["coordinate"],
            "plan_sha256": point.digest,
            "metrics": metrics,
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
    return index, metrics, error, artifacts


def start_worker(root, entries, varied):
    """Prepare a worker, which builds its model at its first point and ends with the job."""
    global worker_points
    threading.Thread(target=end_with_job, daemon=True).start()
    worker_points = Points(root, entries, SystemLoader(varied))


def end_with_job():
    # A killed job would otherwise leave its workers waiting, and the run active.
    multiprocessing.parent_process().join()
    os._exit(1)


def work(*task):
    return compute_point(worker_points, *task)


def computed(loaded, tasks):
    """Each point's outcome as it finishes, from this process or from the workers."""
    if loaded.workers == 1:
        for task in tasks:
            yield compute_point(loaded.points, *task)
        return
    # Workers share the cores, so each one's numerical libraries use a single thread.
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))
    remaining = iter(tasks)
    try:
        with ProcessPoolExecutor(
            loaded.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=start_worker,
            initargs=(loaded.root, loaded.manifest["points"], loaded.definition.varied),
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


def execute(path):
    run = Path(os.environ["ENTANGLIX_RUN_DIR"])
    loaded = load_sweep(path.parent)
    manifest = _load_record(run / "run.toml")
    if loaded.digest != manifest["launch"]["plan_sha256"]:
        raise ValueError("frozen sweep digest changed")
    frozen = {}
    for name, digest in manifest["spec_sha256"].items():
        frozen.setdefault(str(Path(name).parent), {})[name] = digest
    entries = loaded.manifest["points"]
    tasks = [(run, entry, frozen[f"points/{index:06d}"]) for index, entry in enumerate(entries)]
    artifacts, rows, completed, failed = {}, [], [], []
    count = len(entries)
    for index, metrics, error, files in computed(loaded, tasks):
        artifacts.update(files)
        if error is not None:
            coordinate = entries[index]["coordinate"]
            failed.append({"index": index, "coordinate": coordinate, "error": error})
            print(f"point {index + 1}/{count} failed: {error}", flush=True)
            continue
        rows.append(metrics)
        completed.append(index)
        print(f"point {index + 1}/{count} completed: {metrics}", flush=True)
    failed.sort(key=lambda item: item["index"])
    if not rows:
        raise ValueError(f"every point failed; point 0: {failed[0]['error']}")
    grids = {}
    for name in rows[0]:
        # A failed point leaves its entry empty.
        values = np.full(count, np.nan)
        values[completed] = [row[name] for row in rows]
        grids[name] = values.reshape(loaded.manifest["shape"])
    output = run / "artifacts/output.npz"
    np.savez(output, **grids)
    artifacts["output"] = {
        "path": str(output.relative_to(run)),
        "sha256": _digest(output.read_bytes()),
    }
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for plot_index, (name, values) in enumerate(grids.items()):
        figure, axes = plt.subplots()
        draw_metric(axes, loaded.definition.axes, values, name)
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
            "shape": loaded.manifest["shape"],
            "workers": loaded.workers,
            **({"threads_per_worker": 1} if loaded.workers > 1 else {}),
            "failed_points": failed,
            "metrics": {name: values.tolist() for name, values in grids.items()},
            "summary": {
                name: {
                    "minimum": float(np.nanmin(values)),
                    "maximum": float(np.nanmax(values)),
                    "minimum_point": int(np.nanargmin(values)),
                    "maximum_point": int(np.nanargmax(values)),
                }
                for name, values in grids.items()
            },
            "artifacts": artifacts,
        },
        replace=True,
    )


if __name__ == "__main__":
    from entanglix.protocols._simulate_job import main

    raise SystemExit(main("sweep"))
