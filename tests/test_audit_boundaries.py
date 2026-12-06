"""Failure paths and protection of local input, output and metadata."""

import json
from pathlib import Path

import pandas as pd
import pytest

from scidataguard import (
    ColumnSpec,
    CSVOptions,
    DatasetSchema,
    ScientificDataset,
    apply_missing,
    read_csv,
)
from scidataguard.adapters import read_excel, read_json
from scidataguard.cli import main
from scidataguard.exceptions import DataReadError, PipelineError, SchemaError, ValidationError
from scidataguard.pipeline import plan_pipeline, run_pipeline
from scidataguard.reporting import write_json_report


def test_io_types_and_permission_errors(tmp_path, monkeypatch):
    import os

    file = tmp_path / "input.csv"
    file.write_bytes(b"x\n1\n")
    for args in (
        {"encoding": []},
        {"delimiter": '"'},
        {"max_rows": False},
        {"max_record_chars": 0},
        {"expected_columns": -1},
    ):
        with pytest.raises(SchemaError):
            CSVOptions(**args)

    def denied(*args, **kwargs):
        raise PermissionError("Test denial")

    monkeypatch.setattr(os, "open", denied)
    with pytest.raises(DataReadError, match="local input"):
        read_csv(file)
    with pytest.raises(DataReadError, match="positive"):
        read_json(file, max_bytes=0)


def test_atomic_report_fails_without_leaking_or_replacing(tmp_path, monkeypatch):
    import os

    file = tmp_path / "report.json"
    file.write_bytes(b"original")

    def denied(*args):
        raise PermissionError("Test denial")

    monkeypatch.setattr(os, "replace", denied)
    with pytest.raises(PermissionError):
        write_json_report({"test": True}, file, overwrite=True)
    assert file.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [file]


@pytest.mark.parametrize("file_contents", ["[{},{}]", '[{"x":1},{"x":2}]'])
def test_json_budget_and_shape(tmp_path, file_contents):
    file = tmp_path / "records.json"
    file.write_text(file_contents)
    assert len(read_json(file).frame) == 2
    with pytest.raises(DataReadError, match="row limit"):
        read_json(file, max_rows=1)
    if "x" in file_contents:
        with pytest.raises(DataReadError, match="cell limit"):
            read_json(file, max_cells=1)


def test_excel_parser_contract_and_actual_width(tmp_path, monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    pytest.importorskip("defusedxml")
    file = tmp_path / "workbook.xlsx"
    workbook = openpyxl.Workbook()
    workbook.active.append(["measurement"])
    workbook.active.append([5, 3])
    workbook.save(file)
    with pytest.raises(DataReadError):
        read_excel(file, sheet="Sheet")
    monkeypatch.setattr(openpyxl.xml, "DEFUSEDXML", False)
    with pytest.raises(DataReadError, match="hardened"):
        read_excel(file, sheet="Sheet")


def _pipeline(tmp_path: Path, **changes):
    src = tmp_path / "source.csv"
    src.write_text("x,y\n1,2\n,4\n")
    config = {
        "version": 1,
        "input": "source.csv",
        "report": "result.json",
        "schema": {"columns": [{"name": "x", "dtype": "float", "nullable": False}]},
        "steps": [{"op": "missing", "columns": ["x"], "policy": "constant", "value": 3.0}],
        "stop_on_validation_error": False,
    }
    file = tmp_path / "pipeline.json"
    file.write_text(json.dumps(config | changes))
    return file


def test_pipeline_repairs_and_atomic_rollback(tmp_path, monkeypatch):
    import os

    pytest.importorskip("pyarrow")
    config = _pipeline(tmp_path, parquet="result.parquet")
    real_link = os.link

    def fail_on_second_artifact(source, target):
        if Path(target) == tmp_path / "result.parquet":
            raise FileExistsError("Concurrent output")
        return real_link(source, target)

    monkeypatch.setattr(os, "link", fail_on_second_artifact)
    result = run_pipeline(config, project_root=tmp_path, output_root=tmp_path)
    assert [report.passed for report in result.validations] == [False, True]
    assert result.stages[-1].name == "export" and result.status == "failed"
    assert not (tmp_path / "result.json").exists()
    assert not (tmp_path / "result.parquet").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pipeline.json", "source.csv"]


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 4},
        {"strict": "false"},
        {"steps": "bad"},
        {"unused": False},
        {"steps": [{"op": "missing", "columns": [], "policy": "drop"}]},
        {"steps": [{"op": "missing", "columns": ["x", "x"], "policy": "drop"}]},
        {"steps": [{"op": "missing", "columns": ["x"], "policy": "constant"}]},
        {"steps": [{"op": "missing", "columns": ["x"], "policy": "leave", "value": 0}]},
        {"steps": [{"op": "convert_units", "column": [], "target_unit": "m"}]},
        {"steps": [{"op": "convert_units", "column": "x"}]},
    ],
)
def test_pipeline_rejects_invalid_settings(tmp_path, changes):
    config = _pipeline(tmp_path, **changes)
    with pytest.raises(PipelineError):
        plan_pipeline(config, project_root=tmp_path, output_root=tmp_path)
    assert not (tmp_path / "result.json").exists()


def test_pipeline_report_halts_when_final_validation_fails(tmp_path):
    config = _pipeline(tmp_path, steps=[{"op": "missing", "columns": ["x"], "policy": "leave"}])
    result = run_pipeline(config, project_root=tmp_path, output_root=tmp_path)
    assert result.status == "failed" and result.stages[-1].name == "validate_final"
    assert not (tmp_path / "result.json").exists()


def test_cli_error_channels_and_protected_output(tmp_path, capsys):
    path = tmp_path / "input.csv"
    path.write_text("x\n1\n")
    assert main(["audit", str(path), "--sample-limit", "-1"]) == 2
    invalid = capsys.readouterr()
    assert not invalid.out and "Invalid configuration" in invalid.err
    assert main(["profile", str(path), "--output", str(path), "--overwrite"]) == 3
    failed = capsys.readouterr()
    assert not failed.out and "collides" in failed.err
    assert main(["profile", str(path)]) == 0
    ok = capsys.readouterr()
    assert not ok.err and json.loads(ok.out)["rows"] == 1


@pytest.mark.parametrize("policy,value", [("constant", None), ("constant", "bad"), ("mean", None)])
def test_missing_rejects_invalid_fill_values(policy, value):
    schema = DatasetSchema(columns=[ColumnSpec("x", "integer")])
    dataset = ScientificDataset(pd.DataFrame({"x": [1, None]}, dtype=object), schema)
    with pytest.raises(ValidationError):
        apply_missing(dataset, ["x"], policy, value=value)
    assert dataset.frame["x"].tolist() == [1, None]


@pytest.mark.parametrize(
    "updates",
    [
        {"name": " "},
        {"description": 1},
        {"required": "true"},
        {"min_value": float("inf")},
        {"allowed_values": []},
        {"allowed_values": [float("nan")]},
        {"uncertainty_column": 1},
    ],
)
def test_column_schema_rejects_invalid_metadata(updates):
    with pytest.raises(SchemaError):
        ColumnSpec(**({"name": "x", "dtype": "float"} | updates))


@pytest.mark.parametrize(
    "updates",
    [
        {"extra_columns": "ignore"},
        {"missing_tokens": [3]},
        {"require_timezone": 1},
        {"timestamp_column": 5},
        {"timestamp_column": "x"},
    ],
)
def test_dataset_schema_rejects_invalid_metadata(updates):
    with pytest.raises(SchemaError):
        DatasetSchema(columns=[ColumnSpec("x", "float")], **updates)


def test_package_rejects_unsupported_types_and_missing_inputs():
    from scidataguard.anomalies import flag_anomalies
    from scidataguard.signals import butterworth, fft_amplitude, moving_average, welch_psd
    from scidataguard.stats import correlation, mean_interval
    from scidataguard.timeseries import audit_time, interpolate, rolling_mean

    empty = ScientificDataset(pd.DataFrame())
    for call in (
        lambda: flag_anomalies([0, 1], minimum=1),
        lambda: flag_anomalies([0, 1], threshold=-1),
        lambda: fft_amplitude([1, 2], 4, tolerance=2),
        lambda: butterworth([1, 2], 4, cutoff=1, order=-1),
        lambda: welch_psd([1, 2], 4, segment_length=4),
        lambda: moving_average([1, 2], 4, window=4),
        lambda: correlation([1, 2], [0]),
        lambda: correlation([1, 2], [0, 1], method="invalid"),
        lambda: mean_interval([1, 2], level=1),
        lambda: audit_time(empty, "t"),
        lambda: audit_time(empty, "t", gap_factor=1),
        lambda: interpolate(empty, "t", "x", max_gap_seconds=-1),
        lambda: rolling_mean(empty, "t", "x", window=0),
        lambda: ScientificDataset(pd.DataFrame([[1, 2]], columns=["x", "x"])),
        lambda: ScientificDataset(pd.DataFrame({"nested": [[1, 2]]})),
    ):
        with pytest.raises(ValidationError):
            call()


@pytest.mark.parametrize(
    "op,x,ux,y,uy",
    [
        ("unknown", 1, 1, 1, 1),
        ("sum", 1, 1, 1, None),
        ("sum", "nan", 1, 1, 1),
        ("scale", [1], [1], [2], None),
        ("sum", 1, 1, [1], [1]),
    ],
)
def test_uncertainty_rejects_incompatible_array_contracts(op, x, ux, y, uy):
    from scidataguard import propagate
    from scidataguard.exceptions import UncertaintyError

    with pytest.raises(UncertaintyError):
        propagate(op, x, ux, y, uy)


def test_conversion_rejects_rounding_of_integer_schema_bounds():
    from scidataguard import convert_units
    from scidataguard.exceptions import UnitConversionError

    schema = DatasetSchema(columns=[ColumnSpec("x", "integer", unit="m", max_value=2**53 + 1)])
    dataset = ScientificDataset(pd.DataFrame({"x": [2**53]}), schema)
    with pytest.raises(UnitConversionError, match="schema constraint"):
        convert_units(dataset, "x", "cm")
