"""Experimental, seeded Monte Carlo uncertainty propagation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .exceptions import UncertaintyError
from .uncertainty import _input


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    """Empirical summary, including retained draws and requested quantiles."""

    mean: float
    sample_std: float
    draws: int
    retained: int
    seed: int
    quantile_levels: tuple[float, ...]
    quantiles: tuple[float, ...]
    invalid_policy: str


def monte_carlo_normal(
    model: Callable[[NDArray[np.float64]], ArrayLike],
    means: ArrayLike,
    standard_uncertainties: ArrayLike,
    *,
    seed: int,
    draws: int = 10_000,
    quantile_levels: tuple[float, ...] = (0.025, 0.5, 0.975),
    invalid: Literal["raise", "drop"] = "raise",
) -> MonteCarloResult:
    """Summarize one vectorized output per draw for independent normal inputs.

    The trusted Python callable receives a (draws, inputs) array in caller
    units. Drop mode conditions the summary on finite output. Empirical
    quantiles are sensitive to distribution assumptions and sampling error.
    """
    means_array, uncertainty = _input(means), _input(standard_uncertainties)
    if means_array.ndim != 1 or not means_array.size or means_array.shape != uncertainty.shape:
        raise UncertaintyError(
            "Means and standard uncertainties must be nonempty vectors of equal length"
        )
    if np.any(uncertainty < 0) or type(seed) is not int or seed < 0:
        raise UncertaintyError("Uncertainties and seed must be nonnegative")
    if type(draws) is not int or draws < 2 or draws * means_array.size > 5_000_000:
        raise UncertaintyError(
            "At least two draws and at most five million input cells are supported"
        )
    if (
        invalid not in ("raise", "drop")
        or not quantile_levels
        or any(not 0 <= q <= 1 for q in quantile_levels)
    ):
        raise UncertaintyError("Invalid draw policy or quantile levels")
    rng = np.random.default_rng(seed)
    with np.errstate(over="ignore", invalid="ignore"):
        samples = rng.normal(means_array, uncertainty, size=(draws, means_array.size))
    good_inputs = np.isfinite(samples).all(axis=1)
    if invalid == "raise" and not good_inputs.all():
        raise UncertaintyError("Input sampling produced invalid draws")
    if int(good_inputs.sum()) < 2:
        raise UncertaintyError("At least two finite input draws are required")
    try:
        raw = np.asarray(model(samples if good_inputs.all() else samples[good_inputs]))
        if raw.shape != (int(good_inputs.sum()),) or raw.dtype.kind not in "iuf":
            raise UncertaintyError("Model must return one real number per draw")
        values = raw.astype(np.float64)
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
        raise UncertaintyError("Model could not produce real output draws") from exc
    good_outputs = np.isfinite(values)
    if (invalid == "raise" and not good_outputs.all()) or int(good_outputs.sum()) < 2:
        raise UncertaintyError("The model produced invalid draws")
    values = values[good_outputs]
    scale = float(np.max(np.abs(values))) or 1.0
    scaled = values / scale
    mean, std = float(scaled.mean()) * scale, float(scaled.std(ddof=1)) * scale
    quantiles = tuple(
        float(q) * scale for q in np.quantile(scaled, quantile_levels, method="linear")
    )
    if not np.isfinite(std):
        raise UncertaintyError("Sample standard deviation overflowed")
    return MonteCarloResult(
        mean, std, draws, len(values), seed, tuple(quantile_levels), quantiles, invalid
    )
