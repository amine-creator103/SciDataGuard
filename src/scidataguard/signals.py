"""Frequency and filtering operations for uniformly sampled real signals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._numerics import normalized_deltas
from .adapters import _optional
from .exceptions import ValidationError
from .stats import _vector


@dataclass(frozen=True, slots=True)
class Spectrum:
    frequency_hz: NDArray[np.float64]
    values: NDArray[np.float64]
    kind: str
    window: str


def _signal(
    values: ArrayLike,
    sample_rate: float,
    sample_times: ArrayLike | None,
    tolerance: float,
    *,
    minimum: int = 2,
) -> NDArray[np.float64]:
    sample = _vector(values)
    if len(sample) < minimum or not np.isfinite(sample).all():
        raise ValidationError("Signal must contain enough finite measurements")
    if not math.isfinite(sample_rate) or sample_rate <= 0 or not math.isfinite(1 / sample_rate):
        raise ValidationError("Sample rate and its reciprocal must be positive and finite")
    if not 0 <= tolerance < 1:
        raise ValidationError("Sampling tolerance must be in [0, 1)")
    if sample_times is not None:
        times = _vector(sample_times)
        if (
            len(times) != len(sample)
            or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), 1 / sample_rate, rtol=tolerance, atol=0)
        ):
            raise ValidationError("Signal timestamps are not uniform at the declared sample rate")
    return sample


def fft_amplitude(
    values: ArrayLike,
    sample_rate: float,
    *,
    sample_times: ArrayLike | None = None,
    tolerance: float = 1e-6,
) -> Spectrum:
    """Single-sided rectangular-window amplitude. Double interior bins only."""
    sample = _signal(values, sample_rate, sample_times, tolerance)
    n = len(sample)
    scale = float(np.max(np.abs(sample))) or 1.0
    bins = np.fft.rfft(sample / scale) / n
    amplitude = np.abs(bins)
    amplitude[1 : -1 if n % 2 == 0 else None] *= 2
    with np.errstate(over="ignore"):
        amplitude *= scale
    if not np.isfinite(amplitude).all():
        raise ValidationError("FFT amplitude overflowed")
    frequency = (np.arange(len(bins), dtype=float) / n) * sample_rate
    return Spectrum(frequency, amplitude, "amplitude", "boxcar")


def butterworth(
    values: ArrayLike,
    sample_rate: float,
    *,
    cutoff: float,
    order: int = 4,
    kind: Literal["lowpass", "highpass"] = "lowpass",
    zero_phase: bool = False,
    sample_times: ArrayLike | None = None,
    tolerance: float = 1e-6,
) -> NDArray[np.float64]:
    """Apply a causal or offline zero-phase Butterworth second-order-section filter."""
    sample = _signal(values, sample_rate, sample_times, tolerance)
    if type(order) is not int or not 1 <= order <= 20 or kind not in ("lowpass", "highpass"):
        raise ValidationError("Unsupported filter type or order")
    if not 0 < cutoff < sample_rate / 2:
        raise ValidationError("Cutoff must lie strictly below Nyquist and above zero")
    scipy_signal = _optional("scipy.signal", "analysis")
    try:
        sections = scipy_signal.butter(order, cutoff, btype=kind, fs=sample_rate, output="sos")
        apply = scipy_signal.sosfiltfilt if zero_phase else scipy_signal.sosfilt
        output = apply(sections, sample)
    except (ValueError, FloatingPointError) as exc:
        raise ValidationError("Filter could not process the sample or padding length") from exc
    if not np.isfinite(output).all():
        raise ValidationError("Filter produced nonfinite values")
    return output


def welch_psd(
    values: ArrayLike,
    sample_rate: float,
    *,
    segment_length: int,
    sample_times: ArrayLike | None = None,
    tolerance: float = 1e-6,
) -> Spectrum:
    """Hann-window Welch PSD in measurement squared per Hz with half overlap."""
    sample = _signal(values, sample_rate, sample_times, tolerance)
    if type(segment_length) is not int or not 2 <= segment_length <= len(sample):
        raise ValidationError("Welch segment length must be between two and the signal length")
    scipy_signal = _optional("scipy.signal", "analysis")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            frequency, density = scipy_signal.welch(
                sample,
                fs=sample_rate,
                window="hann",
                nperseg=segment_length,
                noverlap=segment_length // 2,
                detrend="constant",
                scaling="density",
            )
    except (ValueError, FloatingPointError) as exc:
        raise ValidationError("Welch density could not be computed") from exc
    if not np.isfinite(density).all():
        raise ValidationError("Welch density overflowed")
    return Spectrum(frequency, density, "power_density", "hann")


def detrend(
    values: ArrayLike,
    sample_rate: float,
    *,
    sample_times: ArrayLike | None = None,
    tolerance: float = 1e-6,
) -> NDArray[np.float64]:
    """Remove a fitted linear trend over uniformly sampled observations."""
    sample = _signal(values, sample_rate, sample_times, tolerance)
    scipy_signal = _optional("scipy.signal", "analysis")
    shifted, scale = normalized_deltas(sample)
    with np.errstate(over="ignore"):
        result = scipy_signal.detrend(shifted, type="linear") * scale
    if not np.isfinite(result).all():
        raise ValidationError("Detrending overflowed")
    return result


def moving_average(
    values: ArrayLike,
    sample_rate: float,
    *,
    window: int,
    sample_times: ArrayLike | None = None,
    tolerance: float = 1e-6,
) -> NDArray[np.float64]:
    """Return only full trailing windows. Index the result from sample window-1."""
    sample = _signal(values, sample_rate, sample_times, tolerance)
    if type(window) is not int or not 1 <= window <= len(sample):
        raise ValidationError("Moving-average window must fit the signal")
    scale = float(np.max(np.abs(sample))) or 1.0
    with np.errstate(over="ignore"):
        result = np.convolve(sample / scale, np.full(window, 1 / window), mode="valid") * scale
    if not np.isfinite(result).all():
        raise ValidationError("Moving average overflowed")
    return result
