"""Bounded local CSV ingestion with explicit cell parsing."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .dataset import ScientificDataset
from .exceptions import DataReadError, SchemaError
from .provenance import canonical
from .schema import DatasetSchema

_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_FRACTIONAL_SECONDS = re.compile(r"(?:[Tt ]\d{2}:?\d{2}:?\d{2})[.,]([0-9]+)")
_INT = re.compile(r"[+-]?[0-9]+")
_INFINITY = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


@dataclass(frozen=True, slots=True)
class CSVOptions:
    """CSV dialect and file limits. A header is required."""

    encoding: str = "utf-8-sig"
    delimiter: str = ","
    quotechar: str = '"'
    max_bytes: int = 64 * 1024**2
    max_rows: int = 1_000_000
    expected_columns: int | None = None
    max_columns: int = 4096
    max_cells: int = 2_000_000
    max_record_chars: int = 1024**2

    def __post_init__(self) -> None:
        if (
            any(
                not isinstance(c, str) or len(c) != 1 or c in "\r\n\x00"
                for c in (self.delimiter, self.quotechar)
            )
            or self.delimiter == self.quotechar
        ):
            raise SchemaError("Delimiter and quote must be distinct single characters")
        if not isinstance(self.encoding, str):
            raise SchemaError("Encoding must be text")
        if any(
            type(n) is not int or n <= 0
            for n in (
                self.max_bytes,
                self.max_rows,
                self.max_columns,
                self.max_cells,
                self.max_record_chars,
            )
        ):
            raise SchemaError("CSV limits must be positive integers")
        if self.expected_columns is not None and (
            type(self.expected_columns) is not int or self.expected_columns <= 0
        ):
            raise SchemaError("Expected column count must be positive")


def _read(path: str | Path, max_bytes: int) -> tuple[bytes, str]:
    if type(max_bytes) is not int or max_bytes <= 0:
        raise DataReadError("Byte limit must be a positive integer")
    try:
        local = Path(path)
        if not stat.S_ISREG(local.lstat().st_mode):
            raise DataReadError("Input must be a regular local file")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(local, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
                raise DataReadError("Input is not a regular file within the byte limit")
            chunks = bytearray()
            hasher = hashlib.sha256()
            while chunk := stream.read(min(1024**2, max_bytes - len(chunks) + 1)):
                if len(chunks) + len(chunk) > max_bytes:
                    raise DataReadError("Input exceeds the byte limit")
                hasher.update(chunk)
                chunks.extend(chunk)
        return bytes(chunks), hasher.hexdigest()
    except (OSError, ValueError) as exc:
        raise DataReadError("Could not read local input") from exc


def read_local(path: str | Path, max_bytes: int) -> bytes:
    """Read bytes from a bounded local regular file."""
    return _read(path, max_bytes)[0]


def parse_cell(value: str, dtype: str) -> Any:
    """Convert supported lexical values, preserving invalid strings for validation."""
    token = value.strip()
    try:
        if dtype == "float" and (_FLOAT.fullmatch(token) or token.lower() in _INFINITY):
            return float(token)
        if dtype == "integer" and _INT.fullmatch(token):
            return int(token)
        if dtype == "boolean" and token.lower() in ("true", "false"):
            return token.lower() == "true"
        if dtype == "datetime":
            parsed = datetime.fromisoformat(token)
            fraction = _FRACTIONAL_SECONDS.search(token)
            if fraction is not None and len(fraction[1]) > 6:
                if len(fraction[1]) > 9:
                    return value
                return pd.Timestamp(token.replace(",", ".", 1))
            return parsed
    except (ValueError, OverflowError):
        pass
    return value


def _records(text: str, opts: CSVOptions) -> Iterator[list[str]]:
    # csv's strict mode still permits quote characters inside unquoted fields.
    # Match the original logical record as well, including multiline quoted fields.
    quote, delim = map(re.escape, (opts.quotechar, opts.delimiter))
    plain = f"[^{quote}{delim}\\r\\n]*"
    quoted = f"{quote}(?:[^{quote}]|{quote}{quote})*{quote}"
    field = f"(?:{plain}|{quoted})"
    pattern = re.compile(f"{field}(?:{delim}{field})*(?:\\r\\n|\\r|\\n)?")
    lines: list[str] = []

    record_chars = 0

    def observed() -> Iterator[str]:
        nonlocal record_chars
        stream = io.StringIO(text, newline="")
        while line := stream.readline(opts.max_record_chars + 1):
            record_chars += len(line)
            if record_chars > opts.max_record_chars:
                raise DataReadError("CSV exceeds the logical record character limit")
            lines.append(line)
            yield line

    reader = csv.reader(observed(), delimiter=opts.delimiter, quotechar=opts.quotechar, strict=True)
    for row in reader:
        raw = "".join(lines)
        lines.clear()
        record_chars = 0
        if len(row) > opts.max_columns:
            raise DataReadError("CSV exceeds the column limit")
        if not pattern.fullmatch(raw):
            raise DataReadError(f"Invalid CSV quoting ending at line {reader.line_num}")
        yield row


def read_csv(
    path: str | Path, *, schema: DatasetSchema | None = None, options: CSVOptions | None = None
) -> ScientificDataset:
    """Read a local CSV preserving undeclared columns and unparseable cells as text."""
    opts, spec = options or CSVOptions(), schema or DatasetSchema()
    content, source = _read(path, opts.max_bytes)
    try:
        text = content.decode(opts.encoding)
        if "\x00" in text:
            raise DataReadError("CSV contains NUL characters")
        records = _records(text, opts)
        header = next(records, [])
        if (
            not header
            or not all(name.strip() for name in header)
            or len(set(header)) != len(header)
        ):
            raise DataReadError("CSV requires unique, nonempty column headers")
        if opts.expected_columns is not None and len(header) != opts.expected_columns:
            raise DataReadError("CSV header does not match expected column count")
        if (
            len(header) == 1
            and not text.startswith(opts.quotechar)
            and header[0] not in {c.name for c in spec.columns}
            and any(sep in header[0] for sep in (",", ";", "\t", "|") if sep != opts.delimiter)
        ):
            raise DataReadError("CSV header suggests a different delimiter")
        types = {col.name: col.dtype for col in spec.columns}
        tokens = set(spec.missing_tokens)
        rows = []
        for index, row in enumerate(records, start=1):
            if index > opts.max_rows:
                raise DataReadError("CSV exceeds the row limit")
            if len(row) != len(header):
                raise DataReadError(f"Inconsistent CSV width in data record {index}")
            if index * len(header) > opts.max_cells:
                raise DataReadError("CSV exceeds the cell limit")
            rows.append(
                [
                    None if value in tokens else parse_cell(value, types.get(name, "string"))
                    for name, value in zip(header, row, strict=True)
                ]
            )
    except (UnicodeError, LookupError, csv.Error, RecursionError) as exc:
        raise DataReadError("Invalid CSV encoding or syntax") from exc
    frame = pd.DataFrame(rows, columns=pd.Index(header), dtype=object)
    return ScientificDataset(
        frame, spec, source_digest=source, source_options=canonical(asdict(opts))
    )
