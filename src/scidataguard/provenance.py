"""Canonical content digests and reproducibility metadata."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import date, datetime
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import ValidationError

VERSION = version("scidataguard")


def canonical(value: Any) -> str:
    """Serialize deterministic, finite JSON."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest(value: Any) -> str:
    """SHA-256 of canonical JSON encoded as UTF-8."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def scalar(value: Any) -> Any:
    """Encode supported table cells without relying on arbitrary object repr."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return {"int": str(int(value))}
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if math.isnan(number) else {"float": number.hex()}
    if isinstance(value, (datetime, date)):
        return {"datetime": value.isoformat()}
    if isinstance(value, str):
        return value
    raise ValidationError("Unsupported table cell type")


def table_digest(frame: pd.DataFrame) -> str:
    """Digest ordered columns, dtype names, and canonical rows. Index is excluded."""
    hasher = hashlib.sha256()
    header = [1, list(frame.columns), [str(dtype) for dtype in frame.dtypes]]
    hasher.update(canonical(header).encode())
    for row in frame.itertuples(index=False, name=None):
        hasher.update(b"\n")
        hasher.update(canonical([scalar(value) for value in row]).encode())
    return hasher.hexdigest()


def software_metadata() -> dict[str, str]:
    """Collect package and interpreter versions without machine identifiers."""
    return {
        "scidataguard": VERSION,
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "pandas", "pint")},
    }
