"""Independent references, metamorphic properties, and boundary cases."""

import hashlib
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from scidataguard import (
    ColumnSpec,
    DatasetSchema,
    ScientificDataset,
    convert_units,
    profile,
    propagate,
    read_csv,
    validate,
)
from scidataguard.anomalies import flag_anomalies
from scidataguard.exceptions import (
    SchemaError,
    UncertaintyError,
    UnitConversionError,
    ValidationError,
)
from scidataguard.reporting import manifest
from scidataguard.signals import butterworth, detrend, fft_amplitude, moving_average, welch_psd
from scidataguard.stats import correlation, linear_regression, mean_interval
from scidataguard.timeseries import audit_time, interpolate, resample, rolling_mean
from scidataguard.uncertainty import propagate_covariance
from scidataguard.units import parse_unit


def test_temperature_and_compound_independent_reference():
    schema = DatasetSchema(
        columns=[
            ColumnSpec("T", "float", unit="K", uncertainty_column="u"),
            ColumnSpec("u", "float", unit="K"),
            ColumnSpec("speed", "float", unit="mm/s"),
        ]
    )
    ds = ScientificDataset(
        pd.DataFrame({"T": [273.15, 373.15], "u": [0.3, 0.5], "speed": [-10.0, 30.0]}), schema
    )
    temp = convert_units(ds, "T", "degF")
    assert temp.frame["T"].to_numpy(dtype=float) == pytest.approx([32, 212], abs=2e-12)
    assert temp.frame["u"].to_numpy(dtype=float) == pytest.approx([0.54, 0.90], rel=2e-15)
    assert convert_units(ds, "speed", "m/s").frame["speed"].tolist() == pytest.approx([-0.01, 0.03])
    assert validate(temp).passed and ds.frame["T"].tolist() == [273.15, 373.15]
    with pytest.raises(UnitConversionError):
        convert_units(ds, "T", "m/s")
    assert str(parse_unit("m**0.5")) == "meter ** 0.5"
    with pytest.raises(UnitConversionError):
        parse_unit("meter ** 101")


def test_exact_uncertainty_sensitivities_and_covariance():
    # y=x0*x1, evaluated at (3, 2) with SDs (0.5, 0.25).
    u_product = math.sqrt((2 * 0.5) ** 2 + (3 * 0.25) ** 2)
    result = propagate("product", 3, 0.5, 2, 0.25)
    assert (result.value.item(), result.uncertainty.item()) == pytest.approx(
        (6, u_product), rel=1e-15
    )
    # For covariance C=[[4, 1], [1, 9]], explicit matrix multiplication.
    result_cov = propagate_covariance([[1, 1], [2, -1]], [[4, 1], [1, 9]])
    assert np.allclose(result_cov, [[15, 0], [0, 21]], rtol=2e-15, atol=3e-15)
    for invalid in ([[1, 0.2], [0.3, 1]], [[0, 0.2], [0.2, 1]], [[1, 2], [2, 1]], [[1]]):
        with pytest.raises(UncertaintyError):
            propagate_covariance([[1, 1]], invalid)
    with pytest.raises(UncertaintyError):
        propagate("quotient", 1, 1, -0.0, 1)
    with pytest.raises(UncertaintyError, match="overflow"):
        propagate("sum", 1e308, 1, 1e308, 1)


def test_quantiles_ddof_and_confidence():
    ds = ScientificDataset(pd.DataFrame({"x": [-1e308, 1e308]}))
    report = profile(ds).columns[0]
    # Positions 1/4, 1/2, 3/4 span the only interval.
    assert report.quantiles == pytest.approx((-5e307, 0, 5e307), rel=1e-15, abs=0)
    assert report.sample_std == pytest.approx(math.sqrt(2) * 1e308, rel=2e-15)
    assert mean_interval([np.nan]).status == "insufficient_data"
    pytest.importorskip("scipy")
    interval = mean_interval([2, 4, 6, np.inf])
    # For df=2, F(t) = 1/2 + t / (2 sqrt(t^2 + 2)); invert at F(t)=.975.
    critical = 0.95 * math.sqrt(2 / (1 - 0.95**2))
    expected = 2 * critical / math.sqrt(3)
    assert interval.n == 3
    assert (interval.lower, interval.upper) == pytest.approx(
        (4 - expected, 4 + expected), rel=1e-10
    )


def test_manual_correlation_ranks_and_ols():
    assert correlation([1, 2, np.nan], [5, 3, 4]).coefficient == pytest.approx(-1.0)
    assert correlation([], []).status == "insufficient_data"
    assert linear_regression([1, 1], [3, 4]).status == "constant_predictor"
    # x=(0,1,2,3), y=(1,2,2,5), xbar=1.5 ybar=2.5, Sxx=5, Sxy=6, Syy=9.
    estimate = linear_regression([0, 1, 2, 3], [1, 2, 2, 5])
    assert (estimate.slope, estimate.intercept, estimate.r_squared) == pytest.approx(
        (1.2, 0.7, 0.8), rel=2e-15
    )
    pytest.importorskip("scipy")
    # x ranks (1,2.5,2.5,4), y ranks (4,1,2,3). Centered dot = -1.5.
    assert correlation([1, 2, 2, 4], [4, 1, 2, 3], method="spearman").coefficient == pytest.approx(
        -1.5 / math.sqrt(4.5 * 5), rel=2e-15
    )


def test_fft_matches_direct_dft_even_odd_and_nyquist():
    for sample in ([3.0, 1.0, 3.0, 1.0], [2.0, 3.0, -1.0, 5.0, 1.0]):
        n = len(sample)
        direct = []
        for k in range(n // 2 + 1):
            summation = sum(v * np.exp(-2j * np.pi * k * t / n) for t, v in enumerate(sample))
            direct.append(abs(summation) / n * (1 if k == 0 or k * 2 == n else 2))
        output = fft_amplitude(sample, 80)
        assert output.frequency_hz.tolist() == pytest.approx(
            [k * 80 / n for k in range(len(direct))]
        )
        assert output.values.tolist() == pytest.approx(direct, rel=5e-15, abs=2e-15)
    for sample, rate in (([1, 2], 0), ([1, np.nan], 4), ([1], 4)):
        with pytest.raises(ValidationError):
            fft_amplitude(sample, rate)
    assert moving_average([0, 2, 4, 6], 4, window=3).tolist() == pytest.approx([2, 4])


def test_filter_dc_gain_welch_bins_and_detrend():
    pytest.importorskip("scipy")
    seconds = np.arange(256) / 64
    wave = 2 * np.cos(2 * np.pi * 8 * seconds)
    density = welch_psd(wave, 64, segment_length=64)
    assert density.frequency_hz[np.argmax(density.values)] == 8
    assert density.values.sum() == pytest.approx(2.0, rel=1e-13)  # df = 1 Hz
    assert butterworth(np.ones(64), 64, cutoff=8, zero_phase=True) == pytest.approx(
        np.ones(64), abs=2e-14
    )
    assert np.max(np.abs(butterworth(np.ones(512), 64, cutoff=8, kind="highpass")[-30:])) < 1e-12
    assert detrend([1e16, 1e16 + 2, 1e16 + 4, 1e16 + 6], 1) == pytest.approx([0] * 4, abs=1e-13)


def test_synthetic_anomaly_rate_and_shift_invariance():
    values = np.random.default_rng(4).normal(size=10_000)
    flags = flag_anomalies(values)
    # Under a normal model, the population Tukey fences lie at +/-2.698 SD.
    # The broad interval accounts for random sample quartiles and tail counts.
    assert 30 <= len(flags.positions) <= 120
    impulse = np.array([0, 2, 4, 6, 8, 50])
    for method in ("iqr", "mad"):
        reference = flag_anomalies(impulse, method=method)
        shifted = flag_anomalies(1e16 + impulse, method=method)
        assert shifted.positions == reference.positions == (5,)
        assert shifted.scores == pytest.approx(reference.scores, rel=2e-15)


def test_time_bins_interpolation_and_centered_rolling():
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    axis = [t0 + timedelta(seconds=i) for i in [0, 1, 3, 4, 8, 9]]
    ds = ScientificDataset(pd.DataFrame({"t": axis, "x": [None, 2, None, 8, 14, None]}))
    assert audit_time(ds, "t", gap_factor=1.9).gaps == (2, 4)
    filled = interpolate(ds, "t", "x", max_gap_seconds=3)
    assert filled.imputed_rows == (2,)
    assert filled.dataset.frame["x"].iloc[2] == pytest.approx(6)
    assert filled.dataset.frame["x"].isna().iloc[[0, 5]].all()
    bins = resample(ds, "t", "x", frequency="3s", aggregation="mean", label="right")
    assert bins["observed_count"].tolist() == [1, 1, 1, 0]
    assert bins.index[0].second == 3
    np.testing.assert_allclose(
        rolling_mean(ds, "t", "x", window=3, center=True), [2, 2, 5, 11, 11, 14]
    )
    with pytest.raises(ValidationError, match="too many bins"):
        resample(ds, "t", "x", frequency="1ns", aggregation="mean", max_bins=20)


@given(st.lists(st.one_of(st.none(), st.sampled_from(["a", "b", "unknown"])), max_size=25))
def test_validation_counts_and_determinism(values):
    schema = DatasetSchema(
        columns=[ColumnSpec("category", "string", nullable=False, allowed_values=("a", "b"))]
    )
    dataset = ScientificDataset(
        pd.DataFrame({"category": values}, dtype=object, index=[0] * len(values)), schema
    )
    violations = validate(dataset)
    counts = violations.to_dict()["counts_by_rule"]
    assert counts.get("missing_value", 0) == values.count(None)
    assert counts.get("unexpected_category", 0) == values.count("unknown")
    assert violations == validate(dataset)


def test_provenance_source_bytes_and_positional_scope(tmp_path: Path):
    path = tmp_path / "p.csv"
    contents = b"id,x\r\n001,5\r\n002,6\r\n"
    path.write_bytes(contents)
    schema = DatasetSchema(columns=[ColumnSpec("id", "string"), ColumnSpec("x", "integer")])
    ds = read_csv(path, schema=schema)
    assert ds.source_digest == hashlib.sha256(contents).hexdigest()
    copy = ds.frame
    copy.index = ["new", "labels"]
    assert ScientificDataset(copy, schema).content_digest == ds.content_digest
    assert ScientificDataset(copy.iloc[::-1], schema).content_digest != ds.content_digest
    first = manifest(ds, config={"a": 1, "b": 2})
    assert first == manifest(ds, config={"b": 2, "a": 1})
    assert (
        first["content_fingerprint"] != manifest(ds, config={"b": 1, "a": 2})["content_fingerprint"]
    )
    with pytest.raises(SchemaError):
        DatasetSchema(columns=[ColumnSpec("x", "float"), ColumnSpec("x", "float")])
