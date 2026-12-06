"""Standalone HTML output and noninteractive scientific plots."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .adapters import _optional
from .dataset import ScientificDataset
from .exceptions import ValidationError
from .reporting import atomic_write, audit
from .timeseries import _measurements, _timestamps


def write_html_report(
    dataset: ScientificDataset,
    path: str | Path,
    *,
    overwrite: bool = False,
    strict: bool = False,
    protected: tuple[str | Path, ...] = (),
) -> None:
    """Write a standalone audit using escaped text and locally embedded CSS."""
    report = audit(dataset, strict=strict)
    validation = report["validation"]
    status = "Passed" if validation["passed"] else "Failed"

    def table(headers: tuple[str, ...], rows: Sequence[tuple[Any, ...]]) -> str:
        titles = "".join(f'<th scope="col">{escape(title)}</th>' for title in headers)
        cells = "".join(
            "<tr>"
            + "".join(f"<td>{escape('—' if item is None else str(item))}</td>" for item in row)
            + "</tr>"
            for row in rows
        )
        return f'<div class="table"><table><thead><tr>{titles}</tr></thead><tbody>{cells}</tbody></table></div>'

    issues = table(
        ("Rule", "Level", "Column", "Count", "Explanation"),
        [
            (item["code"], item["severity"], item["column"], item["count"], item["message"])
            for item in validation["issues"]
        ],
    )
    columns = table(
        ("Column", "Missing", "Finite", "Nonfinite", "Mean", "Sample SD"),
        [
            (
                item["name"],
                item["missing"],
                item["finite_numeric"],
                item["nonfinite"],
                item["mean"],
                item["sample_std"],
            )
            for item in report["profile"]["columns"]
        ],
    )
    history = table(
        ("Operation", "Column", "Target unit"),
        [
            (op["name"], op["parameters"].get("column"), op["parameters"].get("target_unit"))
            for op in report["provenance"]["operations"]
        ],
    )
    fingerprint = report["provenance"]["content_fingerprint"]
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SciDataGuard audit</title>
<style>
body {{ background: #fff; color: #182331; font: 1rem system-ui; margin: 2rem auto; padding: 0 1rem; max-width: 72rem; }}
.table {{ overflow-x: auto; }} table {{ width: 100%; border-collapse: collapse; }}
th, td {{ border: 1px solid #78889a; text-align: left; padding: .5rem; }} th {{ background: #e9eef4; }}
code {{ overflow-wrap: anywhere; }}
</style></head><body><main>
<h1>SciDataGuard audit</h1><p>Validation <strong>{status}</strong>. Rows {validation["row_count"]}.</p>
<h2>Validation issues</h2>{issues}
<h2>Quality profile</h2>{columns}
<h2>Transformations</h2>{history}
<p>Standard uncertainties represent one standard deviation. Independent propagation requires independent inputs.</p>
<h2>Content fingerprint</h2><p><code>{fingerprint}</code></p>
</main></body></html>
"""
    atomic_write(path, document.encode(), overwrite=overwrite, protected=protected)


def write_plot(
    dataset: ScientificDataset,
    path: str | Path,
    *,
    kind: Literal["histogram", "missing", "time"],
    column: str | None = None,
    timestamp: str | None = None,
    timezone: str | None = None,
    bins: int = 20,
    anomaly_rows: Sequence[int] = (),
    max_points: int = 20_000,
    overwrite: bool = False,
    protected: tuple[str | Path, ...] = (),
) -> None:
    """Save a bounded PNG or SVG. Time plots show discrete observations and flags."""
    suffix = Path(path).suffix.lower()
    if suffix not in (".png", ".svg") or kind not in ("histogram", "missing", "time"):
        raise ValidationError("Unsupported plot type or output format")
    if (
        type(max_points) is not int
        or max_points <= 0
        or type(bins) is not int
        or not 1 <= bins <= 200
    ):
        raise ValidationError("Invalid plot limits")
    if len(dataset._frame) > max_points or (
        kind == "missing" and len(dataset._frame.columns) > 100
    ):
        raise ValidationError("Plot exceeds point or column limits. Select a subset explicitly")
    figure_type = _optional("matplotlib.figure", "plots").Figure
    canvas_type = _optional("matplotlib.backends.backend_agg", "plots").FigureCanvasAgg
    figure = figure_type(figsize=(8, 4.5), layout="constrained")
    canvas_type(figure)
    axis = figure.subplots()
    try:
        if kind == "missing":
            counts = dataset._frame.isna().sum()
            axis.barh([str(col).replace("$", r"\$") for col in counts.index], counts.to_numpy())
            axis.set_xlabel("Missing observations")
        elif column is None:
            raise ValidationError("Measurement plot requires a column")
        else:
            values = _measurements(dataset, column).to_numpy(dtype=float, na_value=np.nan)
            label = column
            for spec in dataset.schema.columns:
                if spec.name == column and spec.unit:
                    label += f" ({spec.unit})"
            label = label.replace("$", r"\$")
            if kind == "histogram":
                sample = values[np.isfinite(values)]
                axis.hist(sample, bins=bins)
                axis.set_xlabel(label)
                axis.set_ylabel(f"Count (n={len(sample)})")
            else:
                if timestamp is None:
                    raise ValidationError("Time plot requires a timestamp column")
                times, _, _ = _timestamps(dataset, timestamp, timezone)
                keep = times.notna() & np.isfinite(values)
                axis.scatter(
                    times[keep], values[keep], s=10, label=f"Observed (n={int(keep.sum())})"
                )
                flagged = np.asarray(anomaly_rows, dtype=int)
                if np.any(flagged < 0) or np.any(flagged >= len(values)):
                    raise ValidationError("Anomaly position is outside the dataset")
                flagged = flagged[keep[flagged]]
                if len(flagged):
                    axis.scatter(times[flagged], values[flagged], marker="x", label="Flagged")
                axis.legend()
                axis.set_xlabel("Time (UTC)")
                axis.set_ylabel(label)
        stream = BytesIO()
        figure.savefig(stream, format=suffix[1:])
    finally:
        figure.clear()
    atomic_write(path, stream.getvalue(), overwrite=overwrite, protected=protected)
