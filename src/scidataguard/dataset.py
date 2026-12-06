"""Data ownership and ordered, deterministic transformation records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .exceptions import ValidationError
from .provenance import VERSION, canonical, digest, table_digest
from .schema import DatasetSchema


@dataclass(frozen=True, slots=True)
class OperationRecord:
    """Immutable operation record. Parameters are stored as canonical JSON."""

    name: str
    index: int
    parameters_json: str
    input_digest: str
    output_digest: str
    input_schema_digest: str
    output_schema_digest: str
    version: str = VERSION


class ScientificDataset:
    """An owned pandas table with schema and deterministic operation history."""

    def __init__(
        self,
        frame: pd.DataFrame,
        schema: DatasetSchema | None = None,
        *,
        source_digest: str | None = None,
        source_options: str = "{}",
        history: tuple[OperationRecord, ...] = (),
    ) -> None:
        if not frame.columns.is_unique or not all(
            isinstance(col, str) and col.strip() for col in frame.columns
        ):
            raise ValidationError("Table requires unique nonempty string column names")
        self._frame = frame.copy(deep=True)
        self._schema = schema or DatasetSchema()
        self._source_digest = source_digest
        self._source_options = source_options
        self._history = history
        self._table_digest = table_digest(self._frame)

    @property
    def frame(self) -> pd.DataFrame:
        """Return a copy of the underlying data."""
        return self._frame.copy(deep=True)

    @property
    def schema(self) -> DatasetSchema:
        return self._schema

    @property
    def source_digest(self) -> str | None:
        return self._source_digest

    @property
    def history(self) -> tuple[OperationRecord, ...]:
        return self._history

    @property
    def content_digest(self) -> str:
        return self._table_digest

    def derive(
        self, frame: pd.DataFrame, schema: DatasetSchema, name: str, parameters: dict[str, Any]
    ) -> ScientificDataset:
        """Create an owned result with a record linked to its input."""
        result = ScientificDataset(
            frame,
            schema,
            source_digest=self._source_digest,
            source_options=self._source_options,
        )
        record = OperationRecord(
            name,
            len(self.history),
            canonical(parameters),
            self.content_digest,
            result.content_digest,
            digest(self.schema.to_dict()),
            digest(schema.to_dict()),
        )
        result._history = (*self.history, record)
        return result
