"""Strict JSON audits and atomic local output."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .dataset import ScientificDataset
from .exceptions import ValidationError
from .provenance import digest, software_metadata
from .quality import profile
from .validation import validate


def manifest(dataset: ScientificDataset, *, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return versioned provenance, redacting explicit fill values from operation parameters."""
    operations = []
    for op in dataset.history:
        record = asdict(op)
        parameters = json.loads(record.pop("parameters_json"))
        record["parameters_digest"] = digest(parameters)
        if "value" in parameters:
            parameters["value"] = "[redacted]"
        operations.append({**record, "parameters": parameters})
    config_digest = digest(
        {"ingestion": json.loads(dataset._source_options), "audit": config or {}}
    )
    content = {
        "manifest_version": 1,
        "source_digest": dataset.source_digest,
        "schema_digest": digest(dataset.schema.to_dict()),
        "config_digest": config_digest,
        "dataset_digest": dataset.content_digest,
        "operations": operations,
    }
    return {**content, "content_fingerprint": digest(content), "software": software_metadata()}


def audit(
    dataset: ScientificDataset, *, strict: bool = False, sample_limit: int = 10
) -> dict[str, Any]:
    """Compose validation, profile, and reproducibility metadata."""
    return {
        "report_version": 1,
        "validation": validate(dataset, strict=strict, sample_limit=sample_limit).to_dict(),
        "profile": profile(dataset).to_dict(),
        "provenance": manifest(dataset, config={"strict": strict, "sample_limit": sample_limit}),
        "limitations": [
            "Numeric summaries use finite binary64 numbers and sample standard deviation.",
            "Issue samples use zero-based row positions. Column labels may contain sensitive metadata.",
        ],
    }


def atomic_write(
    path: str | Path,
    payload: bytes,
    *,
    overwrite: bool = False,
    protected: tuple[str | Path, ...] = (),
) -> None:
    """Write in the destination directory, atomically installing or replacing a file."""
    target = Path(path)
    absolute = target.resolve()
    if target.is_symlink() or any(absolute == Path(item).resolve() for item in protected):
        raise ValidationError("Output collides with an input or symbolic link")
    if target.exists() and any(Path(item).exists() and target.samefile(item) for item in protected):
        raise ValidationError("Output aliases an input file")
    artifact: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            artifact = Path(temporary.name)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        if overwrite:
            os.replace(artifact, target)
        else:
            os.link(artifact, target)
    finally:
        if artifact is not None:
            artifact.unlink(missing_ok=True)


def json_text(report: dict[str, Any]) -> str:
    """Serialize a strict, pretty JSON document."""
    return json.dumps(report, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2) + "\n"


def write_json_report(
    report: dict[str, Any],
    path: str | Path,
    *,
    overwrite: bool = False,
    protected: tuple[str | Path, ...] = (),
) -> None:
    """Write a strict JSON report to an explicit local path."""
    atomic_write(path, json_text(report).encode(), overwrite=overwrite, protected=protected)
