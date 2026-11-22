"""Serial sweep gate and worker behind the runner's inherited start barrier."""

import os
import traceback
from pathlib import Path

import numpy as np

from entanglix.corrector.metrics import metric_values
from entanglix.engines.selection import EngineSelectionError
from entanglix.protocols._plan_job import compute
from entanglix.protocols.sweep import load_sweep
from entanglix.runner import _digest, _load_record, failure_message, publish_toml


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


def execute(path):
    run = Path(os.environ["ENTANGLIX_RUN_DIR"])
    loaded = load_sweep(path.parent)
    manifest = _load_record(run / "run.toml")
    if loaded.digest != manifest["launch"]["plan_sha256"]:
        raise ValueError("frozen sweep digest changed")
    frozen = {}
    for name, digest in manifest["spec_sha256"].items():
        frozen.setdefault(str(Path(name).parent), {})[name] = digest
    artifacts, rows, completed, failed = {}, [], [], []
    count = len(loaded.points)
    for index, entry in enumerate(loaded.manifest["points"]):
        target = run / "artifacts/points" / f"{index:06d}"
        target.mkdir(parents=True)
        error = None
        try:
            point = loaded.points[index]
            arrays, details = compute(point)
            metrics = metric_values(point.definition.metrics, arrays)
        except EngineSelectionError:
            raise
        except Exception as exc:
            traceback.print_exc()
            error = failure_message(exc) or type(exc).__name__
        # A failure is the point's own only on its frozen inputs; a changed one ends the sweep.
        for name, digest in frozen[f"points/{index:06d}"].items():
            if _digest((path.parent / name).read_bytes()) != digest:
                raise ValueError(f"frozen input digest mismatch: {name}")
        if error is not None:
            failed.append({"index": index, "coordinate": entry["coordinate"], "error": error})
            file = target / "failure.toml"
            publish_toml(
                file, {"record_version": 1, **failed[-1], "plan_sha256": entry["plan_sha256"]}
            )
            artifacts[f"point_{index}_failure"] = {
                "path": str(file.relative_to(run)),
                "sha256": _digest(file.read_bytes()),
            }
            print(f"point {index + 1}/{count} failed: {error}", flush=True)
            continue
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
        for name in ("output.npz", "result.toml"):
            file = target / name
            artifacts[f"point_{index}_{name.split('.')[0]}"] = {
                "path": str(file.relative_to(run)),
                "sha256": _digest(file.read_bytes()),
            }
        rows.append(metrics)
        completed.append(index)
        print(f"point {index + 1}/{count} completed: {metrics}", flush=True)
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
