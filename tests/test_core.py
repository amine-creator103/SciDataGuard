import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from scidataguard import (
    ColumnSpec,
    CSVOptions,
    DatasetSchema,
    ScientificDataset,
    apply_missing,
    audit,
    convert_units,
    profile,
    propagate,
    read_csv,
    validate,
)
from scidataguard.exceptions import (
    DataReadError,
    SchemaError,
    UncertaintyError,
    UnitConversionError,
    ValidationError,
)
from scidataguard.reporting import manifest, write_json_report


def test_csv_and_report(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text(
        "\ufeffid,x,t\n001,0,2024-01-01T00:00:00Z\n002,1,2024-01-01T00:00:00+01:00\n",
        encoding="utf-8",
    )
    schema = DatasetSchema(
        columns=[
            ColumnSpec("id", "string", nullable=False, unique=True),
            ColumnSpec("x", "float", min_value=0, max_value=1),
            ColumnSpec("t", "datetime"),
        ],
        timestamp_column="t",
        require_timezone=True,
    )
    ds = read_csv(source, schema=schema)
    assert ds.frame["id"].tolist() == ["001", "002"]
    assert validate(ds).passed
    report = audit(ds)
    assert report == audit(read_csv(source, schema=schema))
    assert report["provenance"]["source_digest"] == ds.source_digest
    target = tmp_path / "audit.json"
    write_json_report(report, target)
    output = target.read_text()
    assert "001" not in json.dumps(json.loads(output)["validation"])
    assert json.loads(output)["report_version"] == 1
    with pytest.raises(FileExistsError):
        write_json_report(report, target)
    with pytest.raises(ValidationError):
        write_json_report(report, source, overwrite=True, protected=(source,))
    source.write_text("id,x,t\n003,1,\n")
    assert ds.source_digest != read_csv(source, schema=schema).source_digest


@pytest.mark.parametrize(
    "raw",
    [b"", b"x,x\n1,2", b"x;y\n1;2", b"x,y\n1", b'x\n"bad', b'x\nb"ad', b"x\n\xff", b"x\ngood\x00"],
)
def test_invalid_csv(tmp_path, raw):
    source = tmp_path / "input.csv"
    source.write_bytes(raw)
    with pytest.raises(DataReadError):
        read_csv(source)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_csv_limits_and_multiline(tmp_path, newline):
    source = tmp_path / "input.csv"
    text = 'id;label\n01;"a;\nb""c"\n02;z\n'
    source.write_bytes(text.replace("\n", newline).encode("utf-8"))
    assert read_csv(source, options=CSVOptions(delimiter=";")).frame.iloc[0, 1] == f'a;{newline}b"c'
    for options in (
        CSVOptions(delimiter=";", max_bytes=4),
        CSVOptions(delimiter=";", max_rows=1),
        CSVOptions(delimiter=";", expected_columns=3),
    ):
        with pytest.raises(DataReadError):
            read_csv(source, options=options)


def test_validation_rules_and_positions():
    frame = pd.DataFrame(
        {
            "id": ["a", "a", None, "b", "c"],
            "x": [None, "private", float("inf"), 3, 1],
            "group": ["x", "x", "x", "b", None],
            "t": ["bad", None, pd.Timestamp("2024-01-01"), None, None],
        },
        index=[0, 0, 0, 1, 1],
        dtype=object,
    )
    schema = DatasetSchema(
        columns=[
            ColumnSpec("id", "string", unique=True),
            ColumnSpec("x", "float", nullable=False, min_value=1, max_value=2),
            ColumnSpec("group", "string", allowed_values=("x",)),
            ColumnSpec("t", "datetime"),
            ColumnSpec("absent", "string"),
        ],
        primary_key=("id",),
        require_timezone=True,
        timestamp_column="t",
    )
    report = validate(ScientificDataset(frame, schema), sample_limit=1)
    results = {(i.code, i.column): (i.count, i.rows) for i in report.issues}
    assert results["duplicate_value", "id"] == (2, (0,))
    assert results["duplicate_key", None] == (2, (0,))
    assert results["null_key", None] == (1, (2,))
    assert results["required_column", "absent"] == (1, ())
    assert results["non_finite", "x"] == (1, (2,))
    assert results["missing_value", "x"] == (1, (0,))
    assert results["dtype_mismatch", "x"] == (1, (1,))
    assert results["out_of_range", "x"] == (1, (3,))
    assert results["unexpected_category", "group"] == (1, (3,))
    assert results["timezone_required", "t"] == (1, (2,))
    assert report.to_dict()["partial"]
    assert "private" not in json.dumps(report.to_dict())


def test_nullable_categorical_and_duplicate_rows():
    frame = pd.DataFrame(
        {"x": pd.Series([0, 0, None], dtype="Int64"), "category": pd.Categorical(["a", "a", "b"])}
    )
    schema = DatasetSchema(
        columns=[ColumnSpec("x", "integer")], extra_columns="warn", duplicate_rows="warn"
    )
    ds = ScientificDataset(frame, schema)
    assert validate(ds).passed
    assert not validate(ds, strict=True).passed
    assert validate(ds).to_dict()["counts_by_rule"] == {"unexpected_column": 1, "duplicate_row": 2}
    assert not validate(ScientificDataset(pd.DataFrame(), schema)).passed


@pytest.mark.parametrize(
    "value",
    [
        {"unknown": 1},
        {"columns": [{"name": "x", "dtype": "complex"}]},
        {"columns": [{"name": "x", "dtype": "integer", "min_value": 2, "max_value": 1}]},
        {"columns": [{"name": "x", "dtype": "string", "unit": "km"}]},
        {"columns": [], "primary_key": ["x"]},
        {"schema_version": True},
        {"require_timezone": True},
    ],
)
def test_bad_schema(value):
    with pytest.raises(SchemaError):
        DatasetSchema.from_dict(value)


def test_profile_edges():
    ds = ScientificDataset(
        pd.DataFrame(
            {
                "mix": [None, "x", 1, math.inf],
                "constant": [1, 1, None, None],
                "overflow": [-1.7e308, 1.7e308, None, None],
                "missing": [None] * 4,
                "numeric": [1, 2, 3, None],
            }
        )
    )
    cols = {c.name: c for c in profile(ds).columns}
    assert cols["mix"].status == "mixed"
    assert cols["mix"].sample_std is None
    assert (cols["mix"].missing, cols["mix"].finite_numeric, cols["mix"].nonfinite) == (1, 1, 1)
    assert cols["overflow"].std_status == "overflow"
    assert cols["overflow"].mean == 0
    assert cols["constant"].zero_variance
    assert cols["missing"].status == "all_missing"
    assert cols["numeric"].sample_std == pytest.approx(1)
    assert cols["numeric"].quantiles == pytest.approx((1.5, 2, 2.5))
    assert profile(ScientificDataset(pd.DataFrame({"x": []}))).columns[0].missing_fraction is None
    json.dumps(audit(ds), allow_nan=False)


def test_pure_missing_and_history():
    schema = DatasetSchema(
        columns=[ColumnSpec("x", "float"), ColumnSpec("id", "string", unique=True)]
    )
    ds = ScientificDataset(pd.DataFrame({"x": [1.0, None, 3.0], "id": ["a", None, "c"]}), schema)
    assert pd.isna(ds.frame.iloc[1, 0])
    assert apply_missing(ds, ["x"], "mean").frame.iloc[1, 0] == 2.0
    assert apply_missing(ds, ["x"], "median").frame.iloc[1, 0] == 2.0
    assert len(apply_missing(ds, ["x"], "drop").frame) == 2
    assert len(apply_missing(ds, ["x"], "leave").frame) == 3
    first = apply_missing(ds, ["x"], "constant", value=4)
    second = apply_missing(first, ["x"], "leave")
    assert [item.index for item in second.history] == [0, 1]
    reversed_order = apply_missing(apply_missing(ds, ["x"], "leave"), ["x"], "constant", value=4)
    assert (
        manifest(second)["content_fingerprint"] != manifest(reversed_order)["content_fingerprint"]
    )
    assert manifest(first)["operations"][0]["parameters"]["value"] == "[redacted]"
    assert first.frame.iloc[1, 0] == 4
    assert pd.isna(ds.frame.iloc[1, 0])
    copy = ds.frame
    copy.iloc[0, 0] = 99
    assert ds.frame.iloc[0, 0] == 1
    with pytest.raises(ValidationError):
        apply_missing(ds, ["id"], "constant", value="z")
    with pytest.raises(ValidationError):
        apply_missing(ds, ["x"], "reject")
    with pytest.raises(ValidationError):
        apply_missing(ScientificDataset(pd.DataFrame({"x": [None]}), schema), ["x"], "median")


@pytest.mark.parametrize(
    ("src", "dst", "input_value", "expected"),
    [
        ("m", "cm", 1, 100),
        ("Pa", "kPa", 1000, 1),
        ("degC", "K", 0, 273.15),
        ("degF", "degC", 32, 0),
        ("min", "s", 1, 60),
        ("kg", "g", 1, 1000),
        ("km/h", "m/s", 36, 10),
        ("kJ", "J", 1, 1000),
        ("%", "dimensionless", 25, 0.25),
    ],
)
def test_units(src, dst, input_value, expected):
    ds = ScientificDataset(
        pd.DataFrame({"x": [float(input_value), None]}),
        DatasetSchema(columns=[ColumnSpec("x", "float", unit=src)]),
    )
    result = convert_units(ds, "x", dst)
    assert result.frame.iloc[0, 0] == pytest.approx(expected, abs=1e-12)
    assert pd.isna(result.frame.iloc[1, 0])


def test_uncertainty_companion_and_failures():
    schema = DatasetSchema(
        columns=[
            ColumnSpec("t", "float", unit="degC", min_value=0, uncertainty_column="u"),
            ColumnSpec("u", "float", unit="delta_degC"),
        ]
    )
    ds = ScientificDataset(pd.DataFrame({"t": [0.0], "u": [2.0]}), schema)
    assert validate(ds).passed
    output = convert_units(ds, "t", "degF")
    assert output.frame.iloc[0].tolist() == pytest.approx([32, 3.6])
    assert output.schema.columns[0].min_value == pytest.approx(32)
    assert validate(output).passed
    with pytest.raises(UnitConversionError):
        convert_units(ds, "t", "m")
    with pytest.raises(UnitConversionError):
        convert_units(ds, "t", "decibel")
    with pytest.raises(UnitConversionError):
        convert_units(ds, "u", "K")


def test_independent_uncertainty():
    assert propagate("sum", 2, 3, 4, 4).uncertainty.item() == 5
    assert propagate("difference", 2, 3, 4, 4).value.item() == -2
    assert propagate("product", 0, 3, 4, 4).uncertainty.item() == 12
    assert propagate("quotient", 0, 3, 4, 4).uncertainty.item() == 0.75
    assert propagate("scale", 7, 3, -2).uncertainty.item() == 6
    assert propagate("sum", 0, 1e300, 0, 1e300).uncertainty.item() == pytest.approx(
        math.sqrt(2) * 1e300
    )
    assert propagate("quotient", 1e300, 0, 1e300, 1e300).uncertainty.item() == pytest.approx(1)
    for args in [(0, 1, 0, 1), (1, -1, 3, 1), ([1], 1, 0, 1), (np.nan, 1, 1, 1)]:
        with pytest.raises(UncertaintyError):
            propagate("quotient", *args)


@given(
    st.floats(min_value=-1e100, max_value=1e100, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0, max_value=1e100, allow_nan=False, allow_infinity=False),
)
def test_roundtrip_and_independent_sum(x, u):
    ds = ScientificDataset(
        pd.DataFrame({"x": [x]}), DatasetSchema(columns=[ColumnSpec("x", "float", unit="m")])
    )
    back = convert_units(convert_units(ds, "x", "cm"), "x", "m")
    assert back.frame.iloc[0, 0] == pytest.approx(x, rel=1e-13, abs=1e-300)
    assert ds.frame.iloc[0, 0] == x
    assert propagate("sum", x, u, 3, 4).uncertainty == propagate("sum", 3, 4, x, u).uncertainty
    assert propagate("sum", x, u, 3, 4).uncertainty >= 0


@given(st.lists(st.one_of(st.none(), st.integers(min_value=-20, max_value=20))))
def test_profile_count_conservation(values):
    ds = ScientificDataset(pd.DataFrame({"x": pd.Series(values, dtype=object)}))
    summary = profile(ds).columns[0]
    assert summary.missing + summary.nonmissing == len(values)
    assert summary.finite_numeric == summary.nonmissing
    assert validate(ds) == validate(ds)


def test_cli(tmp_path):
    source, schema, output = [
        tmp_path / n for n in ("measurements.csv", "schema.json", "audit.json")
    ]
    source.write_text("x,extra\n1,a\n")
    schema.write_text('{"columns":[{"name":"x","dtype":"integer"}],"extra_columns":"warn"}')

    def invoke(*args):
        return subprocess.run(
            [sys.executable, "-m", "scidataguard", *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
        )

    for command in ("--help", "--version"):
        assert invoke(command).returncode == 0
    good = invoke("audit", source, "--schema", schema)
    assert good.returncode == 0 and json.loads(good.stdout)["validation"]["passed"]
    strict = invoke("validate", source, "--schema", schema, "--strict")
    assert strict.returncode == 1 and not json.loads(strict.stdout)["passed"]
    assert invoke("profile", source, "--output", output).returncode == 0
    assert invoke("profile", source, "--output", output).returncode == 3
    assert invoke("profile", source, "--output", source, "--overwrite").returncode == 3
    assert invoke("validate", source, "--schema", schema, "--sample-limit", -1).returncode == 2
    schema.write_text('{"columns":[],"columns":[]}')
    assert invoke("validate", source, "--schema", schema).returncode == 2
    source.write_text("x,y\n0")
    assert invoke("validate", source).returncode == 3


def test_unit_validation_and_invalid_measurements():
    schema = DatasetSchema(
        columns=[
            ColumnSpec("x", "float", unit="degC", uncertainty_column="u"),
            ColumnSpec("u", "float", unit="degC"),
        ]
    )
    ds = ScientificDataset(pd.DataFrame({"x": [np.nan, 20.0], "u": [1.0, -1.0]}), schema)
    assert validate(ds).to_dict()["counts_by_rule"] == {
        "negative_uncertainty": 1,
        "uncertainty_unit": 1,
        "uncertainty_alignment": 1,
    }
    with pytest.raises(UnitConversionError):
        convert_units(ds, "x", "K")
    wrong = ScientificDataset(
        pd.DataFrame({"x": ["oops"]}), DatasetSchema(columns=[ColumnSpec("x", "float", unit="m")])
    )
    with pytest.raises(UnitConversionError, match="finite"):
        convert_units(wrong, "x", "cm")
    assert (
        validate(
            ScientificDataset(
                pd.DataFrame({"x": [1]}),
                DatasetSchema(columns=[ColumnSpec("x", "float", unit="nonsense")]),
            )
        )
        .issues[0]
        .code
        == "invalid_unit"
    )


def test_hardlink_alias_and_symlink(tmp_path):
    import os

    source, target, link = (tmp_path / name for name in ("source.csv", "target.csv", "link.csv"))
    source.write_text("value\n1\n")
    os.link(source, target)
    with pytest.raises(ValidationError, match="aliases"):
        write_json_report({"report": True}, target, overwrite=True, protected=(source,))
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    with pytest.raises(DataReadError, match="regular"):
        read_csv(link)
    with pytest.raises(ValidationError, match="symbolic"):
        write_json_report({"report": True}, link, overwrite=True)
    assert source.read_text() == "value\n1\n"
