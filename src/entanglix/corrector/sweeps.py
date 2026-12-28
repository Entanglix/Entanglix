"""Requested checks and explicit coverage for retained grids."""

import math
from dataclasses import replace

import numpy as np

from entanglix.corrector import load_policy, select_evidence
from entanglix.corrector.checks import check, inapplicable
from entanglix.corrector.dynamics import check_listing
from entanglix.quantities import assemble_grids, metric_name, number_grids, reported_values
from entanglix.runner import _load_record

# What a check needs each point to have stored, and the sweep's stores that have it.
STORED = {
    "segments": ("every state", ("all",)),
    "spectral_refinement": ("energies", ("energies", "eigenvectors")),
}


def storage_reason(name, store):
    if name not in STORED or store in STORED[name][1]:
        return ""
    needed, stores = STORED[name]
    named = " or ".join(f'"{item}"' for item in stores)
    return f'{name} needs {needed}, kept by store = {named}; this sweep has store = "{store}"'


def sweep_listing(loaded):
    policy = load_policy()
    listing = check_listing(loaded.base, policy=policy)
    corners = int(np.prod([1 if size == 1 else 2 for size in loaded.manifest["shape"]]))
    for entry in listing["checks"]:
        if entry["name"] in {"segments", "spectral_refinement"}:
            entry["selection"] = (
                "Selected after completion: corners, and warnings when diagnostics are requested"
            )
            entry["maximum_points"] = policy.thresholds["evidence"]["max_points"]
            if corners > entry["maximum_points"]:
                entry.update(
                    available=False,
                    reason="grid corners exceed the verification evidence-point bound",
                )
            if reason := storage_reason(entry["name"], loaded.store):
                entry.update(available=False, reason=reason)
    listing["execution"].update(
        point_count=len(loaded.points), workers=loaded.workers, store=loaded.store
    )
    if loaded.batch:
        listing["execution"]["batch"] = loaded.batch
    if loaded.definition.timeout_seconds:
        listing["execution"]["timeout_seconds"] = loaded.definition.timeout_seconds
    listing["grid"] = {
        "shape": loaded.manifest["shape"],
        "axes": [axis.model_dump() for axis in loaded.definition.axes],
    }
    return listing


def _point_output(source, index, names=None):
    directory = source / "artifacts/points" / f"{index:06d}"
    result = _load_record(directory / "result.toml")
    with np.load(directory / "output.npz", allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name]) for name in names or archive.files}
    return result, arrays


def _cell_residual(grid, expected, cell):
    """How far a recorded grid's cell is from the point's own value, or from being empty."""
    if grid is None or grid.shape != expected.shape:
        return math.inf
    found, value = grid[cell], expected[cell]
    missing = np.isnan(value)
    if not np.array_equal(np.isnan(found), missing):
        return math.inf
    return float(np.max(abs(found - value), where=~missing, initial=0))


def _numeric(read):
    """A recorded grid, or None where it is not an array of numbers."""
    try:
        values = np.asarray(read())
    except ValueError:
        return None
    return values if values.dtype.kind in "iufc" else None


def grid_checks(loaded, source, recorded, rows, policy):
    """Each successful point's checks of the sweep's grids, and the checks of the grids as a whole.

    ``rows`` maps successful points to their own values. The aggregate array repeats every one and
    the result its real numbers; a cell without a value is empty in each.
    """
    shape = tuple(loaded.manifest["shape"])
    tolerance = policy.thresholds["refinement"]["observable_atol"]
    expected = assemble_grids(loaded.base, rows, shape)
    numbers = number_grids(expected, shape)
    with np.load(source / "artifacts/output.npz", allow_pickle=False) as archive:
        grids = {name: _numeric(lambda: archive[name]) for name in archive.files}
    metrics = {name: _numeric(lambda: values) for name, values in recorded["metrics"].items()}

    def residual(name, index):
        copies = [grids.get(name)]
        if metric_name(name) in numbers:
            copies.append(metrics.get(metric_name(name)))
        cell = np.unravel_index(index, shape)
        return max(_cell_residual(copy, expected[name], cell) for copy in copies)

    points = {
        index: [
            check(
                "grid_consistency",
                residual(name, index),
                tolerance,
                scope="aggregate array and reported grid, each against the point's own value",
                value=name,
            )
            for name in expected
        ]
        for index in rows
    }
    names_match = grids.keys() == expected.keys() and metrics.keys() == numbers.keys()
    failed = [index for index in range(len(loaded.points)) if index not in rows]
    whole = [
        check(
            "grid_names",
            0 if names_match else 1,
            0,
            scope="grids the frozen spec declares, in the aggregate array and the result",
        ),
        check(
            "failed_points_empty",
            max((residual(name, index) for name in expected for index in failed), default=0),
            0,
            scope="cells of failed points, in the aggregate array and the result",
        ),
    ]
    return points, whole


def sweep_checks(loaded, source, recorded, request, declaration, policy):
    from entanglix.corrector.dynamics import diagnostics, refined_segments
    from entanglix.corrector.verification import integrity, spectral_refinement

    shape = tuple(loaded.manifest["shape"])
    count = len(loaded.points)
    failed = {item["index"] for item in recorded.get("failed_points", [])}
    successful = [index for index in range(count) if index not in failed]
    dynamics = loaded.base.request is not None

    def effective(index):
        point = loaded.points[index]
        return replace(
            point, definition=point.definition.model_copy(update={"refinement": declaration})
        )

    diagnostic_rows = []
    warnings = None
    if "diagnostics" in request["checks"] and dynamics:
        warning_values = np.zeros(count)
        for index in successful:
            _, arrays = _point_output(source, index)
            item = diagnostics(effective(index), arrays, policy)
            diagnostic_rows.append({"index": index, **item})
            warning_values[index] = max(
                (
                    w["population"] if w["triggered"] else 0
                    for w in item["values"]["top_level_population"]
                ),
                default=0,
            )
        warnings = warning_values.reshape(shape)
    selection, reason = None, ""
    if set(request["checks"]) & {"segments", "spectral_refinement"}:
        try:
            selection = select_evidence(
                shape, warnings=warnings, failed=frozenset(failed), policy=policy
            )
        except ValueError as exc:
            reason = str(exc)
    outcomes = []
    for name in request["checks"]:
        if (name in {"integrity", "segments", "diagnostics"} and not dynamics) or (
            name == "spectral_refinement" and dynamics
        ):
            item = inapplicable(
                name, f"not applicable to {loaded.manifest['kind']}", scope="sweep computation"
            )
        elif name == "diagnostics":
            item = {
                "name": name,
                "scope": "every retained point; quantities are descriptive only",
                "points": diagnostic_rows,
            }
        elif unstored := storage_reason(name, loaded.store):
            item = inapplicable(name, unstored, scope="stored points")
        elif name in {"segments", "spectral_refinement"} and reason:
            item = inapplicable(name, reason, scope="bounded grid evidence")
        else:
            rows, values, whole = [], {}, []
            for index in successful if name == "integrity" else selection.points:
                # Eigenvectors can be large, and refinement compares energies only.
                names = ["energies_ghz"] if name == "spectral_refinement" else None
                result, arrays = _point_output(source, index, names)
                point = effective(index)
                if result["index"] != index or result["plan_sha256"] != point.digest:
                    raise ValueError("point result does not match its frozen plan")
                item = (
                    integrity(point, arrays, result, policy)
                    if name == "integrity"
                    else refined_segments(point, arrays, policy)
                    if name == "segments"
                    else spectral_refinement(point, arrays, policy)
                )
                if name == "integrity":
                    try:
                        values[index] = reported_values(point.request.observables, arrays)
                    except (ValueError, KeyError):
                        values[index] = {}  # The point's own checks have failed.
                rows.append(
                    {
                        "index": index,
                        "coordinate": loaded.manifest["points"][index]["coordinate"],
                        **item,
                    }
                )
            if name == "integrity":
                cells, whole = grid_checks(loaded, source, recorded, values, policy)
                for row in rows:
                    row["checks"] += cells[row["index"]]
                    if any(item["outcome"] == "fail" for item in row["checks"]):
                        row["outcome"] = "fail"
            item = {
                "name": name,
                "outcome": "fail"
                if any(row["outcome"] == "fail" for row in (*rows, *whole))
                else "inapplicable"
                if not rows or any(row["outcome"] == "inapplicable" for row in rows)
                else "pass",
                **({} if rows else {"reason": "every point this check selects failed"}),
                "scope": "all retained points"
                if name == "integrity"
                else "selected points only; no convergence claim at unsampled points",
                **({"checks": whole} if whole else {}),
                "points": rows,
            }
        checked = {
            row["index"] for row in item.get("points", []) if row.get("outcome") != "inapplicable"
        }
        item["coverage"] = {
            "point_count": count,
            "checked_points": sorted(checked),
            "uncovered_points": [i for i in range(count) if i not in checked],
            **({"failed_points": sorted(failed)} if failed else {}),
            "selection_reasons": {str(i): list(selection.reasons[i]) for i in selection.points}
            if selection and name in {"segments", "spectral_refinement"}
            else {},
            "uncovered_warning_points": [
                int(i) for i in np.flatnonzero(warnings.ravel()) if i not in checked
            ]
            if warnings is not None and name in {"segments", "spectral_refinement"}
            else [],
        }
        outcomes.append(item)
    return outcomes
