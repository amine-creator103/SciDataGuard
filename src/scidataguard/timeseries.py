"""UTC timestamp auditing, explicit resampling, and bounded interpolation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd

from ._numerics import stable_mean
from .dataset import ScientificDataset
from .exceptions import ValidationError
from .io import parse_cell
from .validation import finite, matches


@dataclass(frozen=True, slots=True)
class TimeAudit:
    rows: int
    valid: int
    missing: int
    invalid: int
    naive: int
    duplicate_rows: tuple[int, ...]
    reversals: tuple[int, ...]
    gaps: tuple[int, ...]
    median_interval_seconds: float | None
    duration_seconds: float | None
    irregular: bool | None


def _timestamps(
    dataset: ScientificDataset, column: str, timezone: str | None
) -> tuple[pd.DatetimeIndex, int, int]:
    if column not in dataset._frame:
        raise ValidationError("Timestamp column is absent")
    normalized = []
    invalid = naive = 0
    for value in dataset._frame[column]:
        if pd.isna(value):
            normalized.append(pd.NaT)
            continue
        value = parse_cell(value, "datetime") if isinstance(value, str) else value
        if not matches(value, "datetime"):
            invalid += 1
            normalized.append(pd.NaT)
            continue
        try:
            timestamp = pd.Timestamp(value)
            if timestamp.tzinfo is None:
                naive += 1
                if timezone is None:
                    normalized.append(pd.NaT)
                    continue
                timestamp = timestamp.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
                if pd.isna(timestamp):
                    invalid += 1
                    normalized.append(pd.NaT)
                    continue
            normalized.append(timestamp.tz_convert("UTC"))
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ValidationError(
                "Could not normalize timestamps using the requested timezone"
            ) from exc
    return pd.DatetimeIndex(normalized, tz="UTC"), invalid, naive


def audit_time(
    dataset: ScientificDataset,
    column: str,
    *,
    timezone: str | None = None,
    gap_factor: float = 1.5,
    tolerance: float = 0.01,
) -> TimeAudit:
    """Inspect order and positive intervals without sorting. Tolerance is relative."""
    if not math.isfinite(gap_factor) or gap_factor <= 1 or not 0 <= tolerance < 1:
        raise ValidationError("Gap factor must exceed one and tolerance must be in [0, 1)")
    times, invalid, naive = _timestamps(dataset, column, timezone)
    present = np.flatnonzero(times.notna())
    selected = times[present]
    steps = np.asarray((selected[1:] - selected[:-1]) / pd.Timedelta(seconds=1))
    positive = steps[steps > 0]
    cadence = float(np.median(positive)) if len(positive) else None
    gaps = (
        present[1:][steps > cadence * gap_factor] if cadence is not None else np.empty(0, dtype=int)
    )
    irregular = (
        None if cadence is None else bool(np.any(np.abs(steps - cadence) > cadence * tolerance))
    )
    duration = (
        (selected.max() - selected.min()) / pd.Timedelta(seconds=1) if len(selected) else None
    )
    return TimeAudit(
        len(times),
        len(selected),
        int(dataset._frame[column].isna().sum()),
        invalid,
        naive,
        tuple(map(int, present[selected.duplicated(keep=False)])),
        tuple(map(int, present[1:][steps < 0])),
        tuple(map(int, gaps)),
        cadence,
        duration,
        irregular,
    )


def _axis(dataset: ScientificDataset, column: str, timezone: str | None) -> pd.DatetimeIndex:
    axis, _, _ = _timestamps(dataset, column, timezone)
    if len(axis) == 0 or axis.hasnans or not axis.is_monotonic_increasing or axis.has_duplicates:
        raise ValidationError(
            "Operation requires a nonempty, unique, increasing and resolved time axis"
        )
    return axis


def _measurements(dataset: ScientificDataset, column: str) -> pd.Series:
    if column not in dataset._frame:
        raise ValidationError("Measurement column is absent")
    series = dataset._frame[column]
    if not series.dropna().map(lambda v: matches(v, "float") and finite(v)).all():
        raise ValidationError("Operation requires finite numeric observations")
    return series.astype("Float64")


def sort_time(
    dataset: ScientificDataset, column: str, *, timezone: str | None = None
) -> ScientificDataset:
    """Return stable UTC order with source values preserved and unresolved times last."""
    axis, _, _ = _timestamps(dataset, column, timezone)
    order = pd.Series(axis).sort_values(kind="stable").index
    return dataset.derive(
        dataset._frame.iloc[order],
        dataset.schema,
        "sort_time",
        {"column": column, "timezone": timezone},
    )


def resample(
    dataset: ScientificDataset,
    timestamp: str,
    measurement: str,
    *,
    frequency: str,
    aggregation: Literal["mean", "min", "max", "count"],
    closed: Literal["left", "right"] = "left",
    label: Literal["left", "right"] = "left",
    timezone: str | None = None,
    max_bins: int = 1_000_000,
) -> pd.DataFrame:
    """Return a UTC-indexed aggregate and observed count per fixed-width bin."""
    if (
        aggregation not in ("mean", "min", "max", "count")
        or closed not in ("left", "right")
        or label not in ("left", "right")
    ):
        raise ValidationError("Unsupported resampling policy")
    axis = _axis(dataset, timestamp, timezone)
    series = _measurements(dataset, measurement)
    series.index = axis
    try:
        offset = pd.tseries.frequencies.to_offset(frequency)
        if (
            offset is None
            or offset.nanos <= 0
            or (axis[-1] - axis[0]) // pd.Timedelta(offset.nanos, unit="ns") + 2 > max_bins
        ):
            raise ValidationError("Frequency is invalid or would produce too many bins")
        grouped = series.resample(offset, closed=closed, label=label, origin="epoch")
        result = grouped.agg(aggregation)
    except (ValueError, OverflowError) as exc:
        raise ValidationError("Frequency must be a supported fixed interval") from exc
    counts = grouped.count()
    if aggregation == "mean":
        nonfinite = ~np.isfinite(result.to_numpy(dtype=float, na_value=np.nan))
        for index in result.index[nonfinite & (counts.to_numpy() > 0)]:
            sample = series.iloc[grouped.indices[index]].dropna().to_numpy(dtype=float)
            result.loc[index] = stable_mean(sample)
    return pd.DataFrame({"value": result, "observed_count": counts})


@dataclass(frozen=True, slots=True)
class InterpolationResult:
    dataset: ScientificDataset
    imputed_rows: tuple[int, ...]


def interpolate(
    dataset: ScientificDataset,
    timestamp: str,
    measurement: str,
    *,
    max_gap_seconds: float,
    timezone: str | None = None,
) -> InterpolationResult:
    """Linearly fill interior gaps bounded by observations within max_gap_seconds."""
    if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValidationError("Maximum interpolation gap must be positive and finite")
    if measurement in dataset.schema.primary_key or any(
        (spec.name == measurement and (spec.unique or spec.dtype != "float"))
        or spec.uncertainty_column == measurement
        for spec in dataset.schema.columns
    ):
        raise ValidationError("Interpolation requires an eligible float measurement")
    axis = _axis(dataset, timestamp, timezone)
    series = _measurements(dataset, measurement)
    observed = np.flatnonzero(series.notna())
    values = series.to_numpy(dtype=float, na_value=np.nan, copy=True)
    rows: list[int] = []
    for left, right in pairwise(map(int, observed)):
        if right - left <= 1:
            continue
        duration = (axis[right] - axis[left]) / pd.Timedelta(seconds=1)
        if duration <= max_gap_seconds:
            interior = np.arange(left + 1, right)
            weight = np.asarray((axis[interior] - axis[left]) / pd.Timedelta(seconds=1)) / duration
            values[interior] = (1 - weight) * values[left] + weight * values[right]
            rows.extend(map(int, interior))
    frame = dataset.frame
    frame[measurement] = pd.array(values, dtype="Float64")
    result = dataset.derive(
        frame,
        dataset.schema,
        "interpolate",
        {
            "timestamp": timestamp,
            "measurement": measurement,
            "max_gap_seconds": max_gap_seconds,
            "timezone": timezone,
            "affected_rows": len(rows),
        },
    )
    return InterpolationResult(result, tuple(rows))


def rolling_mean(
    dataset: ScientificDataset,
    timestamp: str,
    measurement: str,
    *,
    window: int,
    min_observations: int = 1,
    center: bool = False,
    timezone: str | None = None,
) -> pd.Series:
    """Return a sample-window mean, trailing by default. Centered windows use future data."""
    if (
        type(window) is not int
        or type(min_observations) is not int
        or not 1 <= min_observations <= window
    ):
        raise ValidationError("Rolling window and minimum observations must be positive integers")
    axis = _axis(dataset, timestamp, timezone)
    values = _measurements(dataset, measurement)
    values.index = axis
    rolling = values.rolling(window, min_periods=min_observations, center=center)
    result = rolling.mean()
    candidates = ~np.isfinite(result.to_numpy(dtype=float))
    if candidates.any():
        for position in np.flatnonzero(
            candidates & (rolling.count().to_numpy() >= min_observations)
        ):
            start = int(position) - (window // 2 if center else window - 1)
            sample = values.iloc[max(0, start) : start + window].dropna().to_numpy(dtype=float)
            result.iloc[int(position)] = stable_mean(sample)
    return result
