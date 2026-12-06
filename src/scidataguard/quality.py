"""Numerical summaries and explicit missing-data actions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from ._numerics import linear_quantiles, sample_std, stable_mean
from .dataset import ScientificDataset
from .exceptions import ValidationError
from .provenance import scalar
from .validation import finite, matches


@dataclass(frozen=True, slots=True)
class ColumnProfile:
    name: str
    missing: int
    nonmissing: int
    missing_fraction: float | None
    finite_numeric: int
    nonfinite: int
    nonnumeric: int
    distinct: int
    status: str
    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None
    sample_std: float | None
    quantiles: tuple[float, float, float] | None
    zero_variance: bool | None
    std_status: str


@dataclass(frozen=True, slots=True)
class QualityProfile:
    rows: int
    columns: tuple[ColumnProfile, ...]
    quantile_method: str = "linear (0.25, 0.5, 0.75)"
    ddof: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile(dataset: ScientificDataset) -> QualityProfile:
    """Summarize finite numeric cells, with sample SD and linear quartiles."""
    summaries = []
    rows = len(dataset._frame)
    for name, series in dataset._frame.items():
        observed = series.dropna()
        if observed.dtype.kind in "iuf":
            numeric = observed
            numbers = numeric.to_numpy(dtype=float)
            sample = numbers[np.isfinite(numbers)]
        else:
            typed = observed.map(lambda v: matches(v, "float")).astype(bool)
            numeric = observed[typed]
            sample = numeric[numeric.map(finite).astype(bool)].to_numpy(dtype=float)
        n = len(sample)
        nonfinite, nonnumeric = len(numeric) - n, len(observed) - len(numeric)
        missing = rows - len(observed)
        minimum = maximum = mean = median = std = None
        quantiles = None
        constant = None
        std_status = "insufficient_data"
        status = "empty" if not rows else "all_missing" if missing == rows else "nonnumeric"
        if len(numeric):
            status = "mixed" if nonnumeric else "numeric" if n else "no_finite_values"
        if n:
            minimum, maximum = float(sample.min()), float(sample.max())
            constant = minimum == maximum
            mean = stable_mean(sample)
            q1, median, q3 = linear_quantiles(sample, (0.25, 0.5, 0.75))
            quantiles = (q1, median, q3)
            if n > 1:
                candidate = sample_std(sample)
                std, std_status = (candidate, "ok") if finite(candidate) else (None, "overflow")
            if constant and numeric.nunique() > 1 and not nonfinite:
                constant, std, std_status = None, None, "precision_limit"
                status = "precision_limit"
            elif status == "numeric" and constant:
                status = "constant"
        summaries.append(
            ColumnProfile(
                str(name),
                missing,
                len(observed),
                missing / rows if rows else None,
                n,
                nonfinite,
                nonnumeric,
                int(observed.nunique()),
                status,
                minimum,
                maximum,
                mean,
                median,
                std,
                quantiles,
                constant,
                std_status,
            )
        )
    return QualityProfile(rows, tuple(summaries))


def apply_missing(
    dataset: ScientificDataset,
    columns: list[str] | tuple[str, ...],
    policy: Literal["leave", "reject", "drop", "constant", "mean", "median"],
    *,
    value: str | float | bool | None = None,
) -> ScientificDataset:
    """Apply the selected policy to explicit columns without mutating the dataset."""
    from .schema import DatasetSchema

    if policy not in ("leave", "reject", "drop", "constant", "mean", "median"):
        raise ValidationError("Unknown missing-data policy")
    frame = dataset.frame
    if not columns or len(set(columns)) != len(columns) or any(col not in frame for col in columns):
        raise ValidationError("Select existing, distinct columns")
    mask = frame[list(columns)].isna()
    rows = int(mask.any(axis=1).sum())
    affected = int(mask.to_numpy().sum())
    parameters: dict[str, Any] = {
        "columns": list(columns),
        "policy": policy,
        "affected_cells": 0,
        "affected_rows": 0,
    }
    schema: DatasetSchema = dataset.schema
    if policy == "reject" and rows:
        raise ValidationError("Missing values violate the selected policy")
    if policy == "drop":
        frame = frame.loc[~mask.any(axis=1)]
    if policy in ("constant", "mean", "median"):
        specs = {col.name: col for col in schema.columns}
        protected = set(schema.primary_key) | {
            col.uncertainty_column for col in schema.columns if col.uncertainty_column
        }
        if any(col in protected or (col in specs and specs[col].unique) for col in columns):
            raise ValidationError("Imputation of identifiers and uncertainty columns is disabled")
        if policy == "constant" and (value is None or (type(value) is float and not finite(value))):
            raise ValidationError("A finite supported fill value is required")
        for col in columns:
            spec = specs.get(col)
            fill = value
            if policy in ("mean", "median"):
                if spec is None or spec.dtype != "float":
                    raise ValidationError(
                        "Statistical imputation needs a declared float measurement"
                    )
                observed = frame[col].dropna()
                if not len(observed) or not all(
                    matches(v, "float") and finite(v) for v in observed
                ):
                    raise ValidationError(
                        "Statistical imputation needs finite numeric observations"
                    )
                series = observed.to_numpy(dtype=float)
                fill = (
                    stable_mean(series) if policy == "mean" else linear_quantiles(series, (0.5,))[0]
                )
            if spec is not None and not matches(fill, spec.dtype):
                raise ValidationError("Fill value does not match the declared dtype")
            # Object storage preserves valid fills for nullable and categorical pandas arrays.
            if mask[col].any():
                series_for_fill = frame[col].astype(object).copy()
                series_for_fill.loc[mask[col]] = fill
                frame[col] = series_for_fill
        if policy == "constant":
            parameters["value"] = scalar(value)
    if policy in ("drop", "constant", "mean", "median"):
        parameters.update(affected_cells=affected, affected_rows=rows)
    return dataset.derive(frame, schema, "missing", parameters)
