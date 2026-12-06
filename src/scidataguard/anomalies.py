"""Transparent robust anomaly flags for one numerical feature."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._numerics import normalized_deltas
from .exceptions import ValidationError
from .stats import _vector


@dataclass(frozen=True, slots=True)
class AnomalyResult:
    method: str
    status: str
    threshold: float
    n_finite: int
    positions: tuple[int, ...]
    scores: tuple[float | None, ...]
    flags: tuple[bool, ...]
    nonfinite_rows: tuple[int, ...]


def flag_anomalies(
    values: ArrayLike,
    *,
    method: Literal["iqr", "mad"] = "iqr",
    threshold: float | None = None,
    minimum: int = 4,
) -> AnomalyResult:
    """Return row-aligned scores and flags without modifying observations."""
    if method not in ("iqr", "mad") or type(minimum) is not int or minimum < 2:
        raise ValidationError("Unsupported anomaly method or minimum sample size")
    threshold = (1.5 if method == "iqr" else 3.5) if threshold is None else threshold
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValidationError("Anomaly threshold must be positive and finite")
    vector = _vector(values)
    keep = np.isfinite(vector)
    n = int(keep.sum())
    scores: list[float | None] = [None] * len(vector)
    flags = np.zeros(len(vector), dtype=bool)
    status = "insufficient_data"
    if n >= minimum:
        sample, _ = normalized_deltas(vector[keep])
        if method == "iqr":
            low, high = np.quantile(sample, [0.25, 0.75])
            spread = float(high - low)
            distance = np.maximum(np.maximum(low - sample, sample - high), 0)
        else:
            distance = np.abs(sample - np.median(sample))
            spread = float(np.median(distance)) / 0.6744897501960817
        status = "degenerate" if spread == 0 else "ok"
        if spread > 0:
            with np.errstate(over="ignore"):
                score = distance / spread
            flags[keep] = score > threshold
            for row, value in zip(np.flatnonzero(keep), score, strict=True):
                scores[row] = float(value) if math.isfinite(value) else None
    return AnomalyResult(
        method,
        status,
        threshold,
        n,
        tuple(map(int, np.flatnonzero(flags))),
        tuple(scores),
        tuple(map(bool, flags)),
        tuple(map(int, np.flatnonzero(~keep))),
    )
