"""Versioned local pipelines with a closed set of operations."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .adapters import _optional, write_parquet
from .dataset import OperationRecord, ScientificDataset
from .exceptions import MissingOptionalDependencyError, PipelineError, SciDataGuardError
from .io import read_csv, read_local
from .provenance import canonical
from .quality import apply_missing, profile
from .reporting import audit, manifest, write_json_report
from .schema import DatasetSchema, strict_json
from .units import convert_units, parse_unit
from .validation import ValidationReport, validate

_CONFIG_LIMIT = 256 * 1024
_STEP_FIELDS = {
    "convert_units": ({"op", "column", "target_unit"}, set()),
    "missing": ({"op", "columns", "policy"}, {"value"}),
}


@dataclass(frozen=True, slots=True)
class PipelinePlan:
    """Validated pipeline settings. Configuration text is canonical strict JSON."""

    input_path: Path
    report_path: Path
    parquet_path: Path | None
    config_json: str


@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    status: Literal["ok", "failed"]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PipelineResult:
    status: Literal["ok", "failed"]
    stages: tuple[Stage, ...]
    dataset: ScientificDataset | None
    validations: tuple[ValidationReport, ...]
    artifacts: tuple[Path, ...]

    @property
    def history(self) -> tuple[OperationRecord, ...]:
        return () if self.dataset is None else self.dataset.history


def _yaml(text: str) -> Any:
    yaml = _optional("yaml", "pipeline")
    # Inspect the event stream first so aliases cannot expand into a large tree.
    depth = 0
    try:
        for index, event in enumerate(yaml.parse(text, Loader=yaml.SafeLoader), start=1):
            if index > 10_000 or getattr(event, "anchor", None) or getattr(event, "tag", None):
                raise PipelineError("YAML exceeds event limits or uses anchors or explicit tags")
            if isinstance(event, (yaml.SequenceStartEvent, yaml.MappingStartEvent)):
                depth += 1
            if isinstance(event, (yaml.SequenceEndEvent, yaml.MappingEndEvent)):
                depth -= 1
            if depth > 20:
                raise PipelineError("YAML exceeds the nesting limit")

        unique_loader = type("UniqueLoader", (yaml.SafeLoader,), {})

        def mapping(loader: Any, node: Any) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node)
                if not isinstance(key, str) or key in result:
                    raise PipelineError("YAML keys must be unique strings")
                result[key] = loader.construct_object(value_node, deep=True)
            return result

        yaml.add_constructor("tag:yaml.org,2002:map", mapping, Loader=unique_loader)
        return yaml.load(text, Loader=unique_loader)
    except yaml.YAMLError as exc:
        raise PipelineError("Invalid YAML configuration") from exc


def _within(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value or any(ch in value for ch in "\\:\0"):
        raise PipelineError("Pipeline paths must be portable relative paths")
    path = Path(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise PipelineError("Pipeline paths must remain within their explicit root")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise PipelineError("Pipeline paths cannot include symbolic links")
    if not current.resolve().is_relative_to(root):
        raise PipelineError("Pipeline path escapes its root")
    return current


def _step(step: Any) -> None:
    if (
        not isinstance(step, dict)
        or not isinstance(step.get("op"), str)
        or step["op"] not in _STEP_FIELDS
    ):
        raise PipelineError("Unknown pipeline operation")
    required, optional = _STEP_FIELDS[step["op"]]
    if not required <= step.keys() <= required | optional:
        raise PipelineError("Pipeline operation has missing or unknown fields")
    if step["op"] == "convert_units":
        if not isinstance(step["column"], str) or not step["column"]:
            raise PipelineError("Unit conversion requires a column name")
        parse_unit(step["target_unit"])
    else:
        columns, policy = step["columns"], step["policy"]
        if (
            not isinstance(columns, list)
            or not columns
            or any(not isinstance(col, str) or not col for col in columns)
        ):
            raise PipelineError("Missing-data operation needs a list of columns")
        if len(set(columns)) != len(columns) or policy not in (
            "leave",
            "reject",
            "drop",
            "constant",
            "mean",
            "median",
        ):
            raise PipelineError("Invalid missing-data policy or duplicate column")
        if ("value" in step) != (policy == "constant") or (
            "value" in step and type(step["value"]) not in (str, int, float, bool)
        ):
            raise PipelineError("A scalar fill value is required only for constant imputation")


def plan_pipeline(
    path: str | Path, *, project_root: str | Path, output_root: str | Path
) -> PipelinePlan:
    """Check configuration, path policy and dependency availability without writing."""
    root, output = Path(project_root).resolve(), Path(output_root).resolve()
    if not root.is_dir() or not output.is_dir():
        raise PipelineError("Project and output roots must be existing directories")
    try:
        text = read_local(path, _CONFIG_LIMIT).decode("utf-8-sig")
        suffix = Path(path).suffix.lower()
        if suffix not in (".json", ".yaml", ".yml"):
            raise PipelineError("Pipeline configuration must be JSON or YAML")
        config = strict_json(text) if suffix == ".json" else _yaml(text)
        required = {"version", "input", "schema", "steps", "report"}
        if not isinstance(config, dict) or not required <= config.keys() <= required | {
            "strict",
            "stop_on_validation_error",
            "parquet",
        }:
            raise PipelineError("Pipeline has missing or unknown fields")
        if type(config["version"]) is not int or config["version"] != 1:
            raise PipelineError("Only pipeline version 1 is supported")
        if any(
            type(config.get(key, True)) is not bool
            for key in ("strict", "stop_on_validation_error")
        ):
            raise PipelineError("Validation policies must be boolean")
        DatasetSchema.from_dict(config["schema"])
        steps = config["steps"]
        if not isinstance(steps, list) or len(steps) > 100:
            raise PipelineError("Pipeline steps must be a list of at most 100 operations")
        for step in steps:
            _step(step)
        source = _within(root, config["input"])
        report = _within(output, config["report"])
        parquet = _within(output, config["parquet"]) if "parquet" in config else None
        if parquet is not None:
            _optional("pyarrow.parquet", "parquet")
        targets = (report,) if parquet is None else (report, parquet)
        if (
            not source.is_file()
            or len(set(targets)) != len(targets)
            or any(
                target in (source, Path(path).resolve())
                or target.exists()
                or not target.parent.is_dir()
                for target in targets
            )
        ):
            raise PipelineError("Input must exist and output files must be new and distinct")
        return PipelinePlan(source, report, parquet, canonical(config))
    except (PipelineError, MissingOptionalDependencyError):
        raise
    except (SciDataGuardError, OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise PipelineError("Invalid pipeline configuration or path") from exc


def _publish(
    plan: PipelinePlan, dataset: ScientificDataset, report: dict[str, Any]
) -> tuple[Path, ...]:
    # Prepare every artifact before installing any of them. Roll back links
    # created by this process if a later publication races an existing file.
    linked: list[tuple[Path, Path]] = []
    targets = [plan.report_path]
    if plan.parquet_path is not None:
        targets.append(plan.parquet_path)
    with tempfile.TemporaryDirectory(dir=plan.report_path.parent) as temporary:
        directory = Path(temporary)
        staged = [directory / "report.json"]
        write_json_report(report, staged[0])
        if plan.parquet_path is not None:
            staged.append(directory / "processed.parquet")
            write_parquet(dataset, staged[1])
        try:
            for source, target in zip(staged, targets, strict=True):
                os.link(source, target)
                linked.append((source, target))
        except OSError:
            for source, target in reversed(linked):
                if target.exists() and target.samefile(source):
                    target.unlink()
            raise
    return tuple(targets)


def run_pipeline(
    path: str | Path, *, project_root: str | Path, output_root: str | Path
) -> PipelineResult:
    """Run local stages, halting on errors and retaining structured stage outcomes."""
    plan = plan_pipeline(path, project_root=project_root, output_root=output_root)
    config = json.loads(plan.config_json)
    dataset = None
    validations: list[ValidationReport] = []
    stages: list[Stage] = []
    stage = "ingest"
    try:
        dataset = read_csv(plan.input_path, schema=DatasetSchema.from_dict(config["schema"]))
        stages.append(Stage(stage, "ok"))
        stage = "validate_initial"
        strict = config.get("strict", False)
        validations.append(validate(dataset, strict=strict))
        if not validations[-1].passed and config.get("stop_on_validation_error", True):
            raise PipelineError("Initial validation failed")
        stages.append(Stage(stage, "ok"))
        stage = "profile_initial"
        initial = profile(dataset).to_dict()
        stages.append(Stage(stage, "ok"))
        for index, step in enumerate(config["steps"]):
            stage = f"transform_{index}_{step['op']}"
            if step["op"] == "convert_units":
                dataset = convert_units(dataset, step["column"], step["target_unit"])
            else:
                dataset = apply_missing(
                    dataset, step["columns"], step["policy"], value=step.get("value")
                )
            stages.append(Stage(stage, "ok"))
        stage = "validate_final"
        validations.append(validate(dataset, strict=strict))
        if not validations[-1].passed:
            raise PipelineError("Final validation failed")
        stages.append(Stage(stage, "ok"))
        stage = "report"
        report = audit(dataset, strict=strict)
        report["provenance"] = manifest(dataset, config=config)
        report["initial_profile"] = initial
        report["pipeline_stages"] = [asdict(result) for result in stages]
        stages.append(Stage(stage, "ok"))
        stage = "export"
        artifacts = _publish(plan, dataset, report)
        stages.append(Stage(stage, "ok"))
    except (SciDataGuardError, OSError) as exc:
        message = (
            str(exc) if isinstance(exc, SciDataGuardError) else "Could not install output artifacts"
        )
        return PipelineResult(
            "failed", (*stages, Stage(stage, "failed", message)), dataset, tuple(validations), ()
        )
    return PipelineResult("ok", tuple(stages), dataset, tuple(validations), artifacts)
