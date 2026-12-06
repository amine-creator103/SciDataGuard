"""Versioned table schema and strict JSON configuration."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .exceptions import SchemaError

DType = Literal["string", "float", "integer", "boolean", "datetime"]


def strict_json(text: str) -> Any:
    """Decode finite JSON with unique mapping keys."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise SchemaError("Duplicate JSON key")
            result[key] = value
        return result

    def number(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise SchemaError("Nonfinite JSON number")
        return result

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_float=number, parse_constant=number)
    except (ValueError, RecursionError) as exc:
        raise SchemaError("Invalid JSON") from exc


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """A declared column, with inclusive bounds and optional standard uncertainty."""

    name: str
    dtype: DType
    required: bool = True
    nullable: bool = True
    unit: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: tuple[str | int | float | bool, ...] | None = None
    unique: bool = False
    description: str = ""
    uncertainty_column: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError("Column names must be nonempty strings")
        if self.dtype not in ("string", "float", "integer", "boolean", "datetime"):
            raise SchemaError("Unsupported dtype")
        if any(type(v) is not bool for v in (self.required, self.nullable, self.unique)):
            raise SchemaError("Column flags must be booleans")
        if not isinstance(self.description, str):
            raise SchemaError("Description must be text")
        numeric = self.dtype in ("float", "integer")
        for bound in (self.min_value, self.max_value):
            if bound is not None and (
                not numeric
                or type(bound) not in (int, float)
                or abs(bound) > float.fromhex("0x1.fffffffffffffp+1023")
                or not math.isfinite(bound)
            ):
                raise SchemaError("Bounds require finite numeric values and a numeric dtype")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise SchemaError("Minimum exceeds maximum")
        if self.unit is not None and (
            not numeric or not isinstance(self.unit, str) or not self.unit.strip()
        ):
            raise SchemaError("Units require a numeric column and nonempty unit text")
        if self.uncertainty_column is not None and (
            not numeric or not isinstance(self.uncertainty_column, str)
        ):
            raise SchemaError("Uncertainty companions require numeric measurements")
        if self.allowed_values is not None:
            if not isinstance(self.allowed_values, (tuple, list)) or not self.allowed_values:
                raise SchemaError("Allowed values must be a nonempty sequence")
            types = {
                "float": (int, float),
                "integer": (int,),
                "string": (str,),
                "boolean": (bool,),
                "datetime": (),
            }[self.dtype]
            if any(
                type(v) not in types or (type(v) is float and not math.isfinite(v))
                for v in self.allowed_values
            ):
                raise SchemaError("Allowed values must match the column dtype")
            object.__setattr__(self, "allowed_values", tuple(self.allowed_values))


@dataclass(frozen=True, slots=True)
class DatasetSchema:
    """Ordered column declarations and explicit parsing and validation policies."""

    columns: tuple[ColumnSpec, ...] = ()
    schema_version: int = 1
    extra_columns: Literal["allow", "warn", "error"] = "allow"
    primary_key: tuple[str, ...] = ()
    timestamp_column: str | None = None
    require_timezone: bool = False
    missing_tokens: tuple[str, ...] = ("",)
    duplicate_rows: Literal["allow", "warn", "error"] = "allow"

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise SchemaError("Only schema version 1 is supported")
        if any(
            p not in ("allow", "warn", "error") for p in (self.extra_columns, self.duplicate_rows)
        ):
            raise SchemaError("Policies must be allow, warn, or error")
        for field, item_type in (
            ("columns", ColumnSpec),
            ("primary_key", str),
            ("missing_tokens", str),
        ):
            values = getattr(self, field)
            if not isinstance(values, (list, tuple)) or not all(
                isinstance(v, item_type) for v in values
            ):
                raise SchemaError(f"Invalid {field} sequence")
            object.__setattr__(self, field, tuple(values))
        columns = {c.name: c for c in self.columns}
        if len(columns) != len(self.columns):
            raise SchemaError("Duplicate column specification")
        if (
            len(set(self.primary_key)) != len(self.primary_key)
            or not set(self.primary_key) <= columns.keys()
        ):
            raise SchemaError("Primary key requires unique, declared columns")
        if type(self.require_timezone) is not bool:
            raise SchemaError("require_timezone must be boolean")
        if self.timestamp_column is not None:
            if not isinstance(self.timestamp_column, str):
                raise SchemaError("Invalid timestamp column")
            timestamp = columns.get(self.timestamp_column)
            if timestamp is None or timestamp.dtype != "datetime":
                raise SchemaError("Timestamp column requires a datetime declaration")
        elif self.require_timezone:
            raise SchemaError("Timezone requirement needs a timestamp column")
        companions: set[str] = set()
        for spec in self.columns:
            if spec.uncertainty_column is None:
                continue
            other = columns.get(spec.uncertainty_column)
            if (
                other is None
                or other is spec
                or other.dtype not in ("float", "integer")
                or other.uncertainty_column is not None
                or other.name in companions
            ):
                raise SchemaError(
                    "Uncertainty companion must be a separate, unshared numeric column"
                )
            companions.add(other.name)

    def to_dict(self) -> dict[str, Any]:
        """Return schema fields in a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> DatasetSchema:
        """Reject unknown fields and invalid declarations."""
        if not isinstance(value, dict):
            raise SchemaError("Expected a schema object")
        columns = value.get("columns", [])
        if not isinstance(columns, (tuple, list)) or not all(
            isinstance(col, dict) for col in columns
        ):
            raise SchemaError("Expected an array of column objects")
        try:
            return cls(**{**value, "columns": tuple(ColumnSpec(**col) for col in columns)})
        except TypeError as exc:
            raise SchemaError("Unknown or missing schema fields") from exc

    @classmethod
    def from_json(cls, path: str | Path) -> DatasetSchema:
        """Read a local, bounded, strict JSON schema."""
        from .io import read_local

        return cls.from_dict(strict_json(read_local(path, 1024**2).decode("utf-8-sig")))
