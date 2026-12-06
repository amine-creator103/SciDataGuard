"""Regression evidence discovered through independent audit fixtures."""

from datetime import UTC, datetime
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest

from scidataguard import (
    ColumnSpec,
    CSVOptions,
    DatasetSchema,
    ScientificDataset,
    apply_missing,
    profile,
    propagate,
    read_csv,
    validate,
)
from scidataguard.exceptions import DataReadError, UncertaintyError
from scidataguard.signals import fft_amplitude
from scidataguard.stats import correlation, linear_regression
from scidataguard.timeseries import audit_time, resample, rolling_mean
from scidataguard.uncertainty import propagate_covariance


def test_near_constant_sample_sd_and_cancellation():
    offset = 1e16
    observed = profile(ScientificDataset(pd.DataFrame({"x": [offset, offset + 2]}))).columns[0]
    # Exact sample variance is ((-1)^2 + 1^2) / (2 - 1).
    assert observed.sample_std == pytest.approx(2**0.5, rel=2e-15)
    schema = DatasetSchema(columns=[ColumnSpec("x", "float")])
    ds = ScientificDataset(pd.DataFrame({"x": [1e308, 1.0, -1e308, None]}), schema)
    assert profile(ds).columns[0].mean == pytest.approx(1 / 3, rel=2e-15)
    assert apply_missing(ds, ["x"], "mean").frame.iloc[3, 0] == pytest.approx(1 / 3, rel=2e-15)


def test_affine_invariance_with_large_offset():
    pytest.importorskip("scipy")
    x = [1e16, 1e16 + 2, 1e16 + 4, 1e16 + 6]
    y = [-3, -1, 1, 3]
    # y = x - (1e16 + 3), exact slope 1. Intercept rounds at this scale.
    fit = linear_regression(x, y)
    assert fit.slope == pytest.approx(1.0, rel=2e-15)
    assert fit.r_squared == pytest.approx(1.0, abs=2e-15)
    assert correlation(x, y).coefficient == pytest.approx(1.0, abs=2e-15)


def test_covariance_preserves_small_variance_and_rejects_local_non_psd():
    projected = propagate_covariance([[0, 1]], [[1e300, 0], [0, 1e-300]])
    assert projected[0, 0] == pytest.approx(1e-300, rel=3e-15, abs=0)
    with pytest.raises(UncertaintyError):
        propagate_covariance([[0, 1]], [[1e300, 0], [0, -1e-300]])
    # With unit variances in the last block, correlation 1.5 is impossible.
    with pytest.raises(UncertaintyError):
        propagate_covariance([[0, 1, 0]], [[1e300, 0, 0], [0, 1, 1.5], [0, 1.5, 1]])


def test_covariance_orthogonal_to_rank_one_has_zero_uncertainty():
    assert propagate_covariance([[1, -1]], [[4, 4], [4, 4]])[0, 0] == 0


def test_smallest_subnormal_fft_dc():
    smallest = np.nextafter(0, 1)
    assert fft_amplitude([smallest] * 4, 4).values.tolist() == [smallest, 0, 0]


def test_nanosecond_csv_and_audit(tmp_path):
    path = tmp_path / "mesuré.csv"
    path.write_bytes(b"t\n2024-01-01T00:00:00.000000001Z\n2024-01-01T00:00:00.000000003Z\n")
    schema = DatasetSchema(
        columns=[ColumnSpec("t", "datetime")], timestamp_column="t", require_timezone=True
    )
    ds = read_csv(path, schema=schema)
    assert validate(ds).passed
    result = audit_time(ds, "t")
    assert result.duration_seconds == pytest.approx(2e-9, rel=1e-15, abs=0)
    assert result.duplicate_rows == ()


def test_zero_column_fingerprints_include_row_count():
    assert (
        ScientificDataset(pd.DataFrame(index=[0])).content_digest
        != ScientificDataset(pd.DataFrame(index=[0, 1])).content_digest
    )


def test_csv_allocation_limits(tmp_path):
    path = tmp_path / "bounded.csv"
    path.write_bytes(b"x,y\n1,2\n3,4\n")
    for options in (
        CSVOptions(max_columns=1),
        CSVOptions(max_cells=3),
        CSVOptions(max_record_chars=3),
    ):
        with pytest.raises(DataReadError, match="limit"):
            read_csv(path, options=options)


def test_large_finite_time_aggregates():
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    ds = ScientificDataset(pd.DataFrame({"t": [t0, t0.replace(second=1)], "x": [1e308, 1e308]}))
    assert resample(ds, "t", "x", frequency="2s", aggregation="mean").iloc[0, 0] == 1e308
    assert rolling_mean(ds, "t", "x", window=2).iloc[1] == 1e308


def test_quotient_uncertainty_matches_high_precision_derivative():
    x, ux, y, uy = 3e170, 4e168, 2e160, 1e159
    with localcontext() as context:
        context.prec = 90
        dx, dux, dy, duy = map(Decimal.from_float, (x, ux, y, uy))
        expected = ((dux / dy) ** 2 + (dx * duy / dy**2) ** 2).sqrt()
    assert propagate("quotient", x, ux, y, uy).uncertainty.item() == pytest.approx(
        float(expected), rel=2e-15
    )


def test_quoted_single_header_can_contain_alternate_delimiter(tmp_path):
    file = tmp_path / "single.csv"
    file.write_bytes(b'"x;y"\n001\n')
    frame = read_csv(file).frame
    assert frame.columns.tolist() == ["x;y"]
    assert frame.iloc[0, 0] == "001"


def test_excel_sheet_dimensions_do_not_discard_observations(tmp_path):
    from zipfile import ZipFile

    from scidataguard.adapters import read_excel

    openpyxl = pytest.importorskip("openpyxl")
    pytest.importorskip("defusedxml")
    path = tmp_path / "nominal.xlsx"
    wb = openpyxl.Workbook()
    wb.active.append(["measurement"])
    wb.active.append([17])
    wb.save(path)
    revised = tmp_path / "stale-dimensions.xlsx"
    with ZipFile(path) as original, ZipFile(revised, "w") as archive:
        for name in original.namelist():
            content = original.read(name)
            if name == "xl/worksheets/sheet1.xml":
                assert b"A1:A2" in content
                content = content.replace(b"A1:A2", b"A1:A1")
            archive.writestr(name, content)
    assert read_excel(revised, sheet="Sheet").frame["measurement"].tolist() == [17]


def test_parquet_refuses_nonempty_table_without_fields(tmp_path):
    from scidataguard.adapters import write_parquet
    from scidataguard.exceptions import ValidationError

    pytest.importorskip("pyarrow")
    table = ScientificDataset(pd.DataFrame(index=[0, 1]))
    path = tmp_path / "table.parquet"
    with pytest.raises(ValidationError, match="rows"):
        write_parquet(table, path)
    assert not path.exists()


def test_scaling_fallback_preserves_residual_after_partial_sum_overflows():
    sample = [1e308, 1e308, -1e308, -1e308, 1e-20]
    summary = profile(ScientificDataset(pd.DataFrame({"x": sample}))).columns[0]
    assert summary.mean == pytest.approx(2e-21, rel=2e-15, abs=0)


def test_timestamp_with_unsupported_precision_preserves_invalid_cell(tmp_path):
    path = tmp_path / "strict.csv"
    path.write_bytes(b"t\n2024-01-01T00:00:00.0000000001Z\n")
    dataset = read_csv(path, schema=DatasetSchema(columns=[ColumnSpec("t", "datetime")]))
    assert validate(dataset).issues[0].code == "dtype_mismatch"


@pytest.mark.parametrize("dtype", ["int64", "Int64", object])
def test_large_integer_bounds_preserve_exact_comparisons(dtype):
    limit = float(2**53)
    frame = pd.DataFrame({"x": pd.Series([2**53, 2**53 + 1], dtype=dtype)})
    schema = DatasetSchema(columns=[ColumnSpec("x", "integer", max_value=limit)])
    dataset = ScientificDataset(frame, schema)
    assert validate(dataset).issues[0].rows == (1,)
    assert profile(dataset).columns[0].status == "precision_limit"
    assert profile(dataset).columns[0].zero_variance is None


def test_float_comparison_does_not_round_large_integer_bound():
    frame = pd.DataFrame({"x": [float(2**53), float(2**53 + 2)]})
    schema = DatasetSchema(columns=[ColumnSpec("x", "float", min_value=2**53 + 1)])
    assert validate(ScientificDataset(frame, schema)).issues[0].rows == (0,)
