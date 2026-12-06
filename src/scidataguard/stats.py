"""Paired correlations, linear regression, and Student t intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._numerics import centered_sample, stable_mean
from .adapters import _optional
from .exceptions import ValidationError


def _vector(values: ArrayLike) -> NDArray[np.float64]:
    try:
        raw = np.asarray(values)
        if raw.ndim != 1 or raw.dtype.kind not in "iuf":
            raise ValidationError("Expected a one-dimensional real numeric array")
        result = raw.astype(np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError("Expected a one-dimensional real numeric array") from exc
    return result


def _pair(x: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    left, right = _vector(x), _vector(y)
    if left.shape != right.shape:
        raise ValidationError("Paired arrays must match in shape")
    keep = np.isfinite(left) & np.isfinite(right)
    return left[keep], right[keep]


@dataclass(frozen=True, slots=True)
class Correlation:
    method: str
    n: int
    coefficient: float | None
    status: str


def correlation(
    x: ArrayLike, y: ArrayLike, *, method: Literal["pearson", "spearman"] = "pearson"
) -> Correlation:
    """Compute paired complete-case correlation, omitting nonfinite pairs."""
    if method not in ("pearson", "spearman"):
        raise ValidationError("Unsupported correlation method")
    left, right = _pair(x, y)
    n = len(left)
    if n < 2:
        return Correlation(method, n, None, "insufficient_data")
    if np.all(left == left[0]) or np.all(right == right[0]):
        return Correlation(method, n, None, "constant")
    if method == "spearman":
        scipy_stats = _optional("scipy.stats", "analysis")
        left = scipy_stats.rankdata(left)
        right = scipy_stats.rankdata(right)
    left, _ = centered_sample(left)
    right, _ = centered_sample(right)
    norm = float(np.linalg.norm(left) * np.linalg.norm(right))
    if norm == 0:
        return Correlation(method, n, None, "precision_limit")
    return Correlation(method, n, float(np.clip((left @ right) / norm, -1.0, 1.0)), "ok")


@dataclass(frozen=True, slots=True)
class Regression:
    n: int
    slope: float | None
    intercept: float | None
    r_squared: float | None
    status: str


def linear_regression(x: ArrayLike, y: ArrayLike) -> Regression:
    """Fit ordinary least squares. Slope units are y/x and intercept units equal y."""
    left, right = _pair(x, y)
    n = len(left)
    if n < 2:
        return Regression(n, None, None, None, "insufficient_data")
    if np.all(left == left[0]):
        return Regression(n, None, None, None, "constant_predictor")
    if np.all(right == right[0]):
        return Regression(n, 0.0, float(right[0]), None, "constant_response")
    xc, x_scale = centered_sample(left)
    yc, y_scale = centered_sample(right)
    if not np.any(xc) or not np.any(yc):
        return Regression(n, None, None, None, "precision_limit")
    coefficient = float((xc @ yc) / (xc @ xc))
    lm, le = math.frexp(coefficient)
    ym, ye = math.frexp(y_scale)
    xm, xe = math.frexp(x_scale)
    try:
        slope = math.ldexp(lm * ym / xm, le + ye - xe)
    except OverflowError:
        return Regression(n, None, None, None, "overflow")
    x_mean, y_mean = stable_mean(left), stable_mean(right)
    scale = max(abs(x_mean), abs(y_mean)) or 1.0
    intercept = (y_mean / scale - slope * (x_mean / scale)) * scale
    if not math.isfinite(intercept):
        return Regression(n, None, None, None, "overflow")
    r_squared = float(np.clip((xc @ yc) ** 2 / ((xc @ xc) * (yc @ yc)), 0.0, 1.0))
    return Regression(n, slope, intercept, r_squared, "ok")


@dataclass(frozen=True, slots=True)
class MeanInterval:
    n: int
    level: float
    mean: float | None
    lower: float | None
    upper: float | None
    status: str


def mean_interval(values: ArrayLike, *, level: float = 0.95) -> MeanInterval:
    """Two-sided Student t interval for a mean of iid normal observations."""
    if not 0 < level < 1:
        raise ValidationError("Confidence level must be between zero and one")
    vector = _vector(values)
    sample = vector[np.isfinite(vector)]
    n = len(sample)
    if n < 2:
        return MeanInterval(
            n, level, float(sample[0]) if n else None, None, None, "insufficient_data"
        )
    stats = _optional("scipy.stats", "analysis")
    centered, scale = centered_sample(sample)
    average = stable_mean(sample)
    critical = float(stats.t.isf((1 - level) / 2, n - 1))
    radius = (math.sqrt(float(centered @ centered) / (n - 1) / n) * critical) * scale
    lower, upper = average - radius, average + radius
    if not all(map(math.isfinite, (lower, upper))):
        return MeanInterval(n, level, average, None, None, "overflow")
    return MeanInterval(n, level, average, lower, upper, "ok")
