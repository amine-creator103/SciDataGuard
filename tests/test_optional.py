import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scidataguard import ColumnSpec, DatasetSchema, ScientificDataset, validate
from scidataguard.adapters import read_excel, read_json, read_parquet, write_parquet
from scidataguard.anomalies import flag_anomalies
from scidataguard.exceptions import (
    DataReadError,
    MissingOptionalDependencyError,
    PipelineError,
    UncertaintyError,
    ValidationError,
)
from scidataguard.pipeline import plan_pipeline, run_pipeline
from scidataguard.signals import butterworth, detrend, fft_amplitude, moving_average, welch_psd
from scidataguard.stats import correlation, linear_regression, mean_interval
from scidataguard.timeseries import audit_time, interpolate, resample, rolling_mean, sort_time
from scidataguard.uncertainty import propagate_covariance
from scidataguard.visuals import write_html_report, write_plot


def test_json_adapter(tmp_path):
    path = tmp_path / "x.json"
    schema = DatasetSchema(columns=[ColumnSpec("id", "string"), ColumnSpec("x", "float")])
    path.write_text('[{"id":"001","x":"1.5"},{"id":"002","x":null}]')
    ds = read_json(path, schema=schema)
    assert ds.frame.iloc[0].tolist() == ["001", 1.5]
    assert validate(ds).passed
    for bad in ('[{"x": []}]', '[{"x":1,"x":2}]', '[{"x":1e999}]', '[{"x":1},{"y":2}]', "{}"):
        path.write_text(bad)
        with pytest.raises(DataReadError):
            read_json(path)


def test_parquet_roundtrip(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "x.parquet"
    schema = DatasetSchema(columns=[ColumnSpec("x", "integer"), ColumnSpec("u", "float", unit="m")])
    ds = ScientificDataset(
        pd.DataFrame({"x": pd.Series([2, None], dtype="Int64"), "u": [1.0, None]}), schema
    )
    write_parquet(ds, path)
    out = read_parquet(path)
    assert out.schema == schema and validate(out).passed
    assert out.frame["x"].dtype == pd.Int64Dtype()
    assert out.frame["u"].isna().tolist() == [False, True]
    assert out.frame.iloc[0].tolist() == [2, 1.0]
    with pytest.raises(DataReadError):
        read_parquet(path, max_rows=1)
    with pytest.raises(FileExistsError):
        write_parquet(ds, path)


def test_dependency_absence(monkeypatch, tmp_path):
    from scidataguard import adapters

    def unavailable(module):
        raise ImportError(module)

    monkeypatch.setattr(adapters, "import_module", unavailable)
    with pytest.raises(MissingOptionalDependencyError, match="parquet"):
        read_parquet(tmp_path / "x.parquet")
    with pytest.raises(MissingOptionalDependencyError, match="excel"):
        read_excel(tmp_path / "x.xlsx", sheet="X")


def test_excel_reads_cached_formula_and_named_sheet(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    pytest.importorskip("defusedxml")
    workbook = openpyxl.Workbook()
    sheet = workbook.create_sheet("Measures")
    sheet.append(["id", "v"])
    sheet.append(["001", 1])
    sheet.append(["002", "=1+2"])
    file = tmp_path / "measurements.xlsx"
    workbook.save(file)
    ds = read_excel(file, sheet="Measures")
    assert ds.frame.iloc[0].tolist() == ["001", 1]
    assert pd.isna(ds.frame.iloc[1, 1])
    with pytest.raises(DataReadError, match="absent"):
        read_excel(file, sheet="Unknown")
    with pytest.raises(DataReadError):
        read_excel(file, sheet="Measures", max_uncompressed_bytes=20)


def _time_dataset():
    schema = DatasetSchema(columns=[ColumnSpec("x", "float"), ColumnSpec("t", "datetime")])
    return ScientificDataset(
        pd.DataFrame(
            {
                "t": [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:01+01:00",
                    "2024-01-01T00:00:02Z",
                    "2024-01-01T00:00:05Z",
                ],
                "x": [2.0, np.nan, 6.0, 10.0],
            }
        ),
        schema,
    )


def test_time_audit_and_transforms():
    ds = _time_dataset()
    result = audit_time(ds, "t")
    assert result.valid == 4 and result.gaps == (3,)
    assert result.duration_seconds == 5 and result.irregular
    refused = interpolate(ds, "t", "x", max_gap_seconds=1.99)
    assert refused.imputed_rows == ()
    filled = interpolate(ds, "t", "x", max_gap_seconds=2)
    assert filled.imputed_rows == (1,)
    assert filled.dataset.frame["x"].tolist() == [2, 4, 6, 10]
    assert pd.isna(ds.frame.iloc[1, 1])
    bins = resample(ds, "t", "x", frequency="2s", aggregation="mean")
    assert bins["value"].tolist() == [2, 6, 10]
    assert bins["observed_count"].tolist() == [1, 1, 1]
    right = resample(
        ds, "t", "x", frequency="2s", aggregation="count", closed="right", label="right"
    )
    assert right["value"].tolist() == [1, 1, 0, 1]
    assert rolling_mean(ds, "t", "x", window=2).tolist() == [2, 2, 6, 8]
    out_of_order = ScientificDataset(ds.frame.iloc[[2, 0, 0, 3]], ds.schema)
    disorder = audit_time(out_of_order, "t")
    assert disorder.reversals == (1,) and disorder.duplicate_rows == (1, 2)
    with pytest.raises(ValidationError):
        resample(out_of_order, "t", "x", frequency="2s", aggregation="min")
    assert sort_time(out_of_order, "t").history[-1].name == "sort_time"


def test_dst_requires_a_resolved_timestamp():
    ds = ScientificDataset(
        pd.DataFrame(
            {
                "t": [
                    "2024-03-10T02:30:00",
                    "2024-11-03T01:30:00",
                    "2024-01-01T01:00:00",
                    "bad",
                    None,
                ]
            }
        )
    )
    assert audit_time(ds, "t").valid == 0
    result = audit_time(ds, "t", timezone="America/New_York")
    assert (result.valid, result.naive, result.invalid, result.missing) == (1, 3, 3, 1)


def test_stats_and_covariance():
    pytest.importorskip("scipy")
    assert correlation([1, 2, 3, np.nan], [9, 8, 7, 0]).coefficient == pytest.approx(-1)
    assert correlation([1, 2, 3], [2, 8, 27], method="spearman").coefficient == pytest.approx(1)
    assert correlation([1, 1], [3, 4]).status == "constant"
    estimate = linear_regression([1, 2, 3], [3, 5, 7])
    assert (estimate.slope, estimate.intercept, estimate.r_squared) == pytest.approx((2, 1, 1))
    interval = mean_interval([1, 2, 3])
    # Standard error 1/sqrt(3), t critical quantile 4.3026527299 at df=2.
    assert (interval.mean, interval.upper) == pytest.approx((2, 2 + 4.3026527299 / np.sqrt(3)))
    for rho, expected in [(0.5, 3), (-0.5, 1), (-1, 0)]:
        assert propagate_covariance([[1, 1]], [[1, rho], [rho, 1]])[0, 0] == pytest.approx(expected)
    with pytest.raises(UncertaintyError):
        propagate_covariance([[1, 1]], [[1, 2], [2, 1]])


def test_signals():
    pytest.importorskip("scipy")
    n, rate = 256, 128
    time = np.arange(n) / rate
    values = 3 * np.cos(2 * np.pi * 8 * time)
    fft = fft_amplitude(values, rate, sample_times=time)
    peak = int(np.argmax(fft.values))
    assert fft.frequency_hz[peak] == 8
    assert fft.values[peak] == pytest.approx(3)
    density = welch_psd(values, rate, segment_length=128)
    assert density.values.sum() * (
        density.frequency_hz[1] - density.frequency_hz[0]
    ) == pytest.approx(4.5)
    assert butterworth(values, rate, cutoff=20, zero_phase=True)[64] == pytest.approx(3, rel=0.001)
    with pytest.raises(ValidationError, match="Nyquist"):
        butterworth(values, rate, cutoff=rate / 2)
    with pytest.raises(ValidationError, match="padding"):
        butterworth(values[:3], rate, cutoff=20, zero_phase=True)
    time[2] += 0.01
    with pytest.raises(ValidationError, match="uniform"):
        fft_amplitude(values, rate, sample_times=time)
    assert np.allclose(detrend([1, 2, 3, 4], rate), 0, atol=1e-14)
    assert moving_average([1, 3, 5], rate, window=2).tolist() == [2, 4]


def test_anomalies():
    for method in ("mad", "iqr"):
        flags = flag_anomalies([0, 1, 2, 3, 4, 80, np.inf], method=method)
        assert flags.positions == (5,) and flags.nonfinite_rows == (6,)
        assert flag_anomalies([1] * 10, method=method).status == "degenerate"
        assert flag_anomalies([1, 2]).status == "insufficient_data"


def _pipeline_fixture(root: Path):
    (root / "source.csv").write_text("x\n1\n2\n")
    config = {
        "version": 1,
        "input": "source.csv",
        "report": "audit.json",
        "schema": {"columns": [{"name": "x", "dtype": "float", "unit": "m"}]},
        "steps": [{"op": "convert_units", "column": "x", "target_unit": "cm"}],
    }
    path = root / "pipeline.json"
    path.write_text(json.dumps(config))
    return path, config


def test_pipeline_repeatability_halt_and_cleanup(tmp_path):
    path, config = _pipeline_fixture(tmp_path)
    plans = {"project_root": tmp_path, "output_root": tmp_path}
    plan = plan_pipeline(path, **plans)
    assert not plan.report_path.exists()
    outputs = []
    for name in ("first", "second", "changed"):
        out = tmp_path / name
        out.mkdir()
        if name == "changed":
            config["steps"][0]["target_unit"] = "mm"
            path.write_text(json.dumps(config))
        result = run_pipeline(path, project_root=tmp_path, output_root=out)
        assert result.status == "ok" and len(result.history) == 1
        outputs.append(
            json.loads(result.artifacts[0].read_text())["provenance"]["content_fingerprint"]
        )
    assert outputs[0] == outputs[1] != outputs[2]
    config["steps"][0]["target_unit"] = "s"
    path.write_text(json.dumps(config))
    outcome = run_pipeline(path, **plans)
    assert outcome.status == "failed"
    assert outcome.stages[-1].name == "transform_0_convert_units"
    assert not (tmp_path / "audit.json").exists()


def test_pipeline_unsafe_config(tmp_path):
    pytest.importorskip("yaml")
    path, config = _pipeline_fixture(tmp_path)
    plans = {"project_root": tmp_path, "output_root": tmp_path}
    for override in (
        {"report": "../outside.json"},
        {"input": "/source.csv"},
        {"steps": [{"op": "shell"}]},
    ):
        path.write_text(json.dumps(config | override))
        with pytest.raises(PipelineError):
            plan_pipeline(path, **plans)
    path = path.with_suffix(".yaml")
    for text in ("x: &alias 3\ny: *alias", "version: 1\nversion: 2", "x: !!python/name:os.system"):
        path.write_text(text)
        with pytest.raises(PipelineError):
            plan_pipeline(path, **plans)


def test_html_escaping_and_plots(tmp_path):
    ds = ScientificDataset(pd.DataFrame({"<script>alert(1)</script>": [1.0, 2.0]}))
    path = tmp_path / "audit.html"
    write_html_report(ds, path)
    assert "<script>" not in path.read_text() and "&lt;script&gt;" in path.read_text()
    pytest.importorskip("matplotlib")
    file = tmp_path / "image.png"
    write_plot(_time_dataset(), file, kind="time", column="x", timestamp="t", anomaly_rows=[3])
    assert file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for kind in ("missing", "histogram"):
        target = tmp_path / f"{kind}.svg"
        write_plot(_time_dataset(), target, kind=kind, column="x")
        assert b"<svg" in target.read_bytes()


def test_pipeline_parquet_export_and_reject_initial_errors(tmp_path):
    pytest.importorskip("pyarrow")
    path, config = _pipeline_fixture(tmp_path)
    plans = {"project_root": tmp_path, "output_root": tmp_path}
    config["parquet"] = "derived.parquet"
    config["schema"]["columns"][0]["min_value"] = 5
    path.write_text(json.dumps(config))
    blocked = run_pipeline(path, **plans)
    assert blocked.status == "failed" and blocked.stages[-1].name == "validate_initial"
    assert not (tmp_path / "audit.json").exists()
    assert not (tmp_path / "derived.parquet").exists()
    del config["schema"]["columns"][0]["min_value"]
    path.write_text(json.dumps(config))
    result = run_pipeline(path, **plans)
    assert result.status == "ok" and len(result.artifacts) == 2
    assert read_parquet(result.artifacts[1]).frame["x"].tolist() == [100, 200]


def test_pipeline_refuses_symlink_path(tmp_path):
    path, config = _pipeline_fixture(tmp_path)
    alias = tmp_path / "alias.csv"
    try:
        alias.symlink_to(tmp_path / "source.csv")
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    config["input"] = alias.name
    path.write_text(json.dumps(config))
    with pytest.raises(PipelineError, match="symbolic"):
        plan_pipeline(path, project_root=tmp_path, output_root=tmp_path)
