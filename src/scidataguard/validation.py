"""Deterministic validation of scientific table constraints."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from .dataset import ScientificDataset
from .exceptions import SchemaError, UnitConversionError

Severity = Literal["warning", "error"]


@dataclass(frozen=True, slots=True)
class Issue:
    code: str
    severity: Severity
    column: str | None
    count: int
    rows: tuple[int, ...]
    message: str


@dataclass(frozen=True, slots=True)
class ValidationReport:
    row_count: int
    issues: tuple[Issue, ...]
    skipped: tuple[str, ...]
    schema_version: int
    source_digest: str | None
    strict: bool

    @property
    def passed(self) -> bool:
        return not any(issue.severity == "error" or self.strict for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize issues with issue counts and total violations by rule."""
        by_rule: dict[str, int] = {}
        for issue in self.issues:
            by_rule[issue.code] = by_rule.get(issue.code, 0) + issue.count
        return {
            **asdict(self),
            "passed": self.passed,
            "partial": bool(self.skipped),
            "counts_by_rule": by_rule,
            "counts_by_severity": {
                severity: sum(i.severity == severity for i in self.issues)
                for severity in ("warning", "error")
            },
        }


def matches(value: Any, dtype: str) -> bool:
    if dtype == "string":
        return isinstance(value, str)
    if dtype == "boolean":
        return isinstance(value, (bool, np.bool_))
    if dtype == "datetime":
        return isinstance(value, datetime)
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, np.integer)) or (
        dtype == "float" and isinstance(value, (float, np.floating))
    )


def finite(value: Any) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _outside_bound(values: pd.Series, bound: float, *, lower: bool) -> pd.Series:
    # NumPy may promote an integral operand to binary64 before comparison.
    # Use exact Python int/float comparison near and above the 53-bit boundary.
    if abs(bound) >= 2**53:

        def compare(value: Any) -> bool:
            native = int(value) if isinstance(value, (int, np.integer)) else float(value)
            return native < bound if lower else native > bound

        return values.map(compare).astype(bool)
    return values < bound if lower else values > bound


def validate(
    dataset: ScientificDataset, *, strict: bool = False, sample_limit: int = 10
) -> ValidationReport:
    """Count violations and retain up to sample_limit zero-based positions per issue."""
    from .units import difference_unit, parse_unit

    if type(sample_limit) is not int or sample_limit < 0:
        raise SchemaError("Sample limit must be a nonnegative integer")
    frame, schema = dataset._frame, dataset.schema
    issues: list[Issue] = []
    skipped: list[str] = []

    def add(
        code: str,
        message: str,
        column: str | None = None,
        mask: pd.Series | None = None,
        severity: Severity = "error",
    ) -> None:
        if mask is None:
            issues.append(Issue(code, severity, column, 1, (), message))
        else:
            count = int(mask.sum())
            if count:
                positions = np.flatnonzero(mask.to_numpy(dtype=bool))[:sample_limit]
                issues.append(
                    Issue(code, severity, column, count, tuple(map(int, positions)), message)
                )

    declared = {spec.name: spec for spec in schema.columns}
    companions = {spec.uncertainty_column for spec in schema.columns if spec.uncertainty_column}
    valid: dict[str, pd.Series] = {}
    for name, spec in declared.items():
        if spec.unit is not None:
            try:
                parse_unit(spec.unit)
            except UnitConversionError:
                add("invalid_unit", "Unit cannot be used in a supported conversion", name)
        if name not in frame:
            if spec.required:
                add("required_column", "Required column is absent", name)
            skipped.append(f"Column checks skipped for absent column {name}")
            continue
        series = frame[name]
        present = series.notna()
        kind = series.dtype.kind
        native_numeric = kind in "iuf" and (
            spec.dtype == "float" or (spec.dtype == "integer" and kind in "iu")
        )
        if native_numeric:
            typed = present
        else:
            typed = (
                series.map(lambda value, dtype=spec.dtype: matches(value, dtype)).astype(bool)
                & present
            )
        if not spec.nullable:
            add("missing_value", "Missing value is forbidden", name, ~present)
        add("dtype_mismatch", "Cell does not match its declared dtype", name, present & ~typed)
        eligible = typed.copy()
        if spec.dtype in ("float", "integer"):
            if native_numeric:
                eligible &= np.isfinite(series.to_numpy(dtype=float, na_value=np.nan))
            else:
                good = series[typed].map(finite).astype(bool)
                eligible.loc[typed] = good.to_numpy()
            add(
                "non_finite",
                "Number is nonfinite or outside floating-point range",
                name,
                typed & ~eligible,
            )
            selected = series[eligible]
            if spec.min_value is not None or spec.max_value is not None:
                bad = pd.Series(False, index=selected.index)
                if spec.min_value is not None:
                    bad |= _outside_bound(selected, spec.min_value, lower=True)
                if spec.max_value is not None:
                    bad |= _outside_bound(selected, spec.max_value, lower=False)
                mask = eligible.copy()
                mask.loc[eligible] = bad.to_numpy()
                add("out_of_range", "Value lies outside the inclusive bounds", name, mask)
            if name in companions:
                mask = eligible.copy()
                mask.loc[eligible] = (selected < 0).to_numpy()
                add("negative_uncertainty", "Standard uncertainty must be nonnegative", name, mask)
        if spec.allowed_values is not None:
            add(
                "unexpected_category",
                "Value is outside the allowed categories",
                name,
                eligible & ~series.isin(spec.allowed_values),
            )
        if spec.unique:
            mask = eligible.copy()
            mask.loc[eligible] = series[eligible].duplicated(keep=False).to_numpy()
            add("duplicate_value", "Column requires unique values", name, mask)
        if name == schema.timestamp_column and schema.require_timezone:
            mask = eligible.copy()
            mask.loc[eligible] = series[eligible].map(lambda v: v.utcoffset() is None).to_numpy()
            add("timezone_required", "Timestamp requires a UTC offset", name, mask)
        valid[name] = eligible

    if schema.extra_columns != "allow":
        for name in frame.columns:
            if name not in declared:
                add(
                    "unexpected_column",
                    "Column has no declaration",
                    name,
                    severity="warning" if schema.extra_columns == "warn" else "error",
                )
    if schema.primary_key:
        if any(name not in valid for name in schema.primary_key):
            skipped.append("Primary key check skipped because a component column is absent")
        else:
            keys = frame[list(schema.primary_key)]
            add(
                "null_key", "Primary key contains a missing component", mask=keys.isna().any(axis=1)
            )
            good = pd.Series(True, index=frame.index)
            for name in schema.primary_key:
                good &= valid[name]
            mask = good.copy()
            mask.loc[good] = keys[good].duplicated(keep=False).to_numpy()
            add("duplicate_key", "Primary key is duplicated", mask=mask)
    if schema.duplicate_rows != "allow" and len(frame.columns):
        add(
            "duplicate_row",
            "Full row is duplicated",
            mask=frame.duplicated(keep=False),
            severity="warning" if schema.duplicate_rows == "warn" else "error",
        )
    for spec in schema.columns:
        other_name = spec.uncertainty_column
        if other_name is None:
            continue
        other = declared[other_name]
        if spec.name not in frame or other_name not in frame:
            skipped.append(f"Uncertainty alignment skipped for {spec.name}")
            continue
        if (spec.unit is None) != (other.unit is None):
            add("uncertainty_unit", "Both measurement and companion need units", other_name)
        elif spec.unit is not None and other.unit is not None:
            try:
                if not difference_unit(spec.unit).is_compatible_with(
                    parse_unit(other.unit, delta=True)
                ):
                    add("uncertainty_unit", "Companion dimensions are incompatible", other_name)
            except UnitConversionError:
                add(
                    "uncertainty_unit", "Companion requires a supported difference unit", other_name
                )
        add(
            "uncertainty_alignment",
            "Uncertainty has no corresponding measurement",
            other_name,
            frame[spec.name].isna() & frame[other_name].notna(),
        )

    return ValidationReport(
        len(frame),
        tuple(issues),
        tuple(skipped),
        schema.schema_version,
        dataset.source_digest,
        strict,
    )
