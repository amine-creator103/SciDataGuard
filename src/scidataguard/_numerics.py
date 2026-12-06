"""Binary64 reductions for nonempty, finite one-dimensional samples."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray


def stable_mean(sample: NDArray[np.float64]) -> float:
    """Sum accurately before division, even if an intermediate total overflows."""
    try:
        return math.fsum(sample) / len(sample)
    except OverflowError:
        exact = sum((Fraction(float(value)) for value in sample), Fraction())
        return float(exact / len(sample))


def normalized_deltas(sample: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Translate before scaling so representable near-offset differences survive."""
    low, high = float(sample.min()), float(sample.max())
    if low >= 0:
        origin = low
    elif high <= 0:
        origin = high
    else:
        # The midpoint keeps both extreme differences within binary64 range.
        origin = low / 2 + high / 2
    deltas = sample - origin
    scale = float(np.max(np.abs(deltas))) or 1.0
    return deltas / scale, scale


def centered_sample(sample: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Return centered normalized values and their scale."""
    deltas, scale = normalized_deltas(sample)
    return deltas - deltas.mean(), scale


def sample_std(sample: NDArray[np.float64]) -> float:
    """Compute ddof=1 sample standard deviation with a bounded variance sum."""
    centered, scale = centered_sample(sample)
    return math.sqrt(float(centered @ centered) / (len(sample) - 1)) * scale


def linear_quantiles(sample: NDArray[np.float64], levels: tuple[float, ...]) -> tuple[float, ...]:
    """Compute linear quantiles, avoiding subtraction overflow across zero."""
    indices = [(len(sample) - 1) * level for level in levels]
    bounds = [(math.floor(index), math.ceil(index)) for index in indices]
    ordered = np.partition(sample, sorted({i for pair in bounds for i in pair}))
    results = []
    for index, (lower, upper) in zip(indices, bounds, strict=True):
        left, right = float(ordered[lower]), float(ordered[upper])
        weight = index - lower
        if left < 0 < right:
            value = (1 - weight) * left + weight * right
        else:
            value = left + weight * (right - left)
        results.append(value)
    return tuple(results)
