"""Local JSON, Parquet and named-sheet Excel adapters."""

from __future__ import annotations

import io
import zipfile
from importlib import import_module
from pathlib import Path
from typing import Any

import pandas as pd

from .dataset import ScientificDataset
from .exceptions import DataReadError, MissingOptionalDependencyError, SchemaError, ValidationError
from .io import _read, parse_cell
from .provenance import canonical
from .reporting import atomic_write
from .schema import DatasetSchema, strict_json

_SCHEMA_KEY = b"scidataguard.schema.v1"
_LIMIT = 64 * 1024**2


def _optional(module: str, extra: str) -> Any:
    try:
        return import_module(module)
    except ImportError as exc:
        raise MissingOptionalDependencyError(
            f"Install scidataguard[{extra}] to use this feature"
        ) from exc


def _table(rows: list[dict[str, Any]], schema: DatasetSchema) -> pd.DataFrame:
    columns = {col.name: col.dtype for col in schema.columns}
    parsed = [
        {
            name: (
                None
                if value in schema.missing_tokens
                else parse_cell(value, columns.get(name, "string"))
            )
            if isinstance(value, str)
            else value
            for name, value in row.items()
        }
        for row in rows
    ]
    return pd.DataFrame(parsed, columns=None if rows else pd.Index(columns), dtype=object)


def read_json(
    path: str | Path,
    *,
    schema: DatasetSchema | None = None,
    max_bytes: int = _LIMIT,
    max_rows: int = 1_000_000,
    max_cells: int = 2_000_000,
) -> ScientificDataset:
    """Read a JSON array of flat records with a common field set."""
    content, source = _read(path, max_bytes)
    try:
        rows = strict_json(content.decode("utf-8-sig"))
    except (SchemaError, UnicodeError) as exc:
        raise DataReadError("Invalid record-oriented JSON") from exc
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise DataReadError("JSON input must be an array of objects")
    if len(rows) > max_rows:
        raise DataReadError("JSON exceeds the row limit")
    if rows:
        keys = rows[0].keys()
        if len(rows) * len(keys) > max_cells:
            raise DataReadError("JSON exceeds the cell limit")
        if any(
            row.keys() != keys or any(isinstance(v, (list, dict)) for v in row.values())
            for row in rows
        ):
            raise DataReadError("JSON records must have identical keys and scalar values")
    spec = schema or DatasetSchema()
    try:
        return ScientificDataset(
            _table(rows, spec),
            spec,
            source_digest=source,
            source_options=canonical({"format": "json"}),
        )
    except ValidationError as exc:
        raise DataReadError("Unsupported JSON table") from exc


def read_parquet(
    path: str | Path,
    *,
    schema: DatasetSchema | None = None,
    max_bytes: int = _LIMIT,
    max_rows: int = 1_000_000,
    max_uncompressed_bytes: int = 256 * 1024**2,
) -> ScientificDataset:
    """Read bounded Parquet with optional embedded SciDataGuard schema."""
    arrow = _optional("pyarrow", "parquet")
    parquet = _optional("pyarrow.parquet", "parquet")
    content, source = _read(path, max_bytes)
    try:
        file = parquet.ParquetFile(
            io.BytesIO(content),
            thrift_string_size_limit=4 * 1024**2,
            thrift_container_size_limit=100_000,
        )
        metadata = file.metadata
        if (
            metadata.num_rows > max_rows
            or sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))
            > max_uncompressed_bytes
        ):
            raise DataReadError("Parquet metadata exceeds the decode limits")
        embedded = (file.schema_arrow.metadata or {}).get(_SCHEMA_KEY)
        if schema is None and embedded is not None:
            schema = DatasetSchema.from_dict(strict_json(embedded.decode()))
        nullable = {
            arrow.int8(): pd.Int8Dtype(),
            arrow.int16(): pd.Int16Dtype(),
            arrow.int32(): pd.Int32Dtype(),
            arrow.int64(): pd.Int64Dtype(),
            arrow.uint8(): pd.UInt8Dtype(),
            arrow.uint16(): pd.UInt16Dtype(),
            arrow.uint32(): pd.UInt32Dtype(),
            arrow.uint64(): pd.UInt64Dtype(),
            arrow.bool_(): pd.BooleanDtype(),
            arrow.string(): pd.StringDtype(),
            arrow.large_string(): pd.StringDtype(),
        }
        frame = file.read().to_pandas(ignore_metadata=True, types_mapper=nullable.get)
        return ScientificDataset(
            frame, schema, source_digest=source, source_options=canonical({"format": "parquet"})
        )
    except (arrow.ArrowException, OSError, ValueError, SchemaError, ValidationError) as exc:
        raise DataReadError("Invalid or unsupported Parquet table") from exc


def write_parquet(
    dataset: ScientificDataset,
    path: str | Path,
    *,
    overwrite: bool = False,
    protected: tuple[str | Path, ...] = (),
) -> None:
    """Write a table without its index, with versioned schema metadata."""
    arrow = _optional("pyarrow", "parquet")
    parquet = _optional("pyarrow.parquet", "parquet")
    if len(dataset._frame) and not len(dataset._frame.columns):
        raise ValidationError("Parquet cannot preserve rows in a table without fields")
    try:
        table = arrow.Table.from_pandas(dataset._frame, preserve_index=False)
        table = table.replace_schema_metadata(
            {_SCHEMA_KEY: canonical(dataset.schema.to_dict()).encode()}
        )
        stream = io.BytesIO()
        parquet.write_table(table, stream)
    except (arrow.ArrowException, ValueError, OverflowError) as exc:
        raise ValidationError("Table contains values unsupported by Parquet") from exc
    atomic_write(path, stream.getvalue(), overwrite=overwrite, protected=protected)


def read_excel(
    path: str | Path,
    *,
    sheet: str,
    schema: DatasetSchema | None = None,
    max_bytes: int = _LIMIT,
    max_uncompressed_bytes: int = 256 * 1024**2,
    max_cells: int = 2_000_000,
) -> ScientificDataset:
    """Read cached values from one named OOXML sheet without evaluating formulas."""
    openpyxl = _optional("openpyxl", "excel")
    xml = _optional("defusedxml.ElementTree", "excel")
    xml_common = _optional("defusedxml.common", "excel")
    if not openpyxl.xml.DEFUSEDXML:
        raise DataReadError("Excel requires openpyxl's hardened XML parser")
    xml_errors: tuple[type[Exception], ...] = (xml.ParseError, xml_common.DefusedXmlException)
    if openpyxl.xml.LXML:
        xml_errors += (_optional("lxml.etree", "excel").XMLSyntaxError,)
    content, source = _read(path, max_bytes)
    spec = schema or DatasetSchema()
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if (
                len(members) > 10_000
                or len({member.filename for member in members}) != len(members)
                or sum(member.file_size for member in members) > max_uncompressed_bytes
            ):
                raise DataReadError("Excel archive exceeds limits or has duplicate entries")
        workbook = openpyxl.load_workbook(
            io.BytesIO(content), read_only=True, data_only=True, keep_links=False, keep_vba=False
        )
        try:
            if sheet not in workbook.sheetnames:
                raise DataReadError("Named Excel sheet is absent")
            page = workbook[sheet]
            if page.max_row and page.max_column and page.max_row * page.max_column > max_cells:
                raise DataReadError("Excel sheet has oversized dimensions")
            # Worksheet dimensions are advisory. Stream and bound actual cells.
            page.reset_dimensions()
            values = page.iter_rows(values_only=True)
            header = next(values, ())
            if not header or any(not isinstance(v, str) or not v.strip() for v in header):
                raise DataReadError("Excel sheet requires nonempty text headers")
            if len(set(header)) != len(header):
                raise DataReadError("Excel sheet has duplicate headers")
            width = len(header)
            if width > max_cells:
                raise DataReadError("Excel sheet exceeds the cell limit")
            rows = []
            for index, row in enumerate(values, start=2):
                if index * width > max_cells:
                    raise DataReadError("Excel sheet exceeds the cell limit")
                if any(value is not None for value in row[width:]):
                    raise DataReadError("Excel has populated cells beyond the header")
                rows.append(
                    dict(
                        zip(
                            header, (*row[:width], *(None,) * max(0, width - len(row))), strict=True
                        )
                    )
                )
        finally:
            workbook.close()
        frame = _table(rows, spec) if rows else pd.DataFrame(columns=pd.Index(header))
        return ScientificDataset(
            frame,
            spec,
            source_digest=source,
            source_options=canonical({"format": "excel", "sheet": sheet}),
        )
    except (
        OSError,
        ValueError,
        KeyError,
        zipfile.BadZipFile,
        openpyxl.utils.exceptions.InvalidFileException,
        ValidationError,
        *xml_errors,
    ) as exc:
        raise DataReadError("Invalid or unsupported Excel workbook") from exc
