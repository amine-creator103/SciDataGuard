"""Measurement-aware quality audits for scientific tables."""

from .dataset import ScientificDataset
from .io import CSVOptions, read_csv
from .provenance import VERSION as __version__
from .quality import apply_missing, profile
from .reporting import audit
from .schema import ColumnSpec, DatasetSchema
from .uncertainty import propagate
from .units import convert_units
from .validation import validate

__all__ = [
    "CSVOptions",
    "ColumnSpec",
    "DatasetSchema",
    "ScientificDataset",
    "__version__",
    "apply_missing",
    "audit",
    "convert_units",
    "profile",
    "propagate",
    "read_csv",
    "validate",
]
