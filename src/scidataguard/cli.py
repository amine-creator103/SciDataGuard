"""Command line interface for local measurement audits."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from .exceptions import SchemaError, SciDataGuardError
from .io import CSVOptions, read_csv
from .provenance import VERSION
from .quality import profile
from .reporting import audit, json_text, write_json_report
from .schema import DatasetSchema
from .validation import validate


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its process exit code."""
    parser = argparse.ArgumentParser(description="Audit local scientific measurement CSV files.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("validate", "Check the dataset against a schema"),
        ("profile", "Summarize missingness and numeric measurements"),
        ("audit", "Produce validation, profile and provenance"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("input", help="Local CSV file")
        command.add_argument("--schema", help="Local JSON schema")
        command.add_argument("--delimiter", default=",", help="One-character CSV delimiter")
        command.add_argument(
            "--output", metavar="PATH", help="Write JSON to a file instead of stdout"
        )
        command.add_argument(
            "--overwrite", action="store_true", help="Permit replacing an existing output"
        )
        if name != "profile":
            command.add_argument(
                "--strict", action="store_true", help="Fail validation on warnings"
            )
            command.add_argument(
                "--sample-limit", type=int, default=10, help="Maximum sample rows per issue"
            )
    args = parser.parse_args(argv)
    try:
        schema = DatasetSchema.from_json(args.schema) if args.schema else None
        dataset = read_csv(args.input, schema=schema, options=CSVOptions(delimiter=args.delimiter))
        report: dict[str, Any]
        status = 0
        if args.command == "profile":
            report = profile(dataset).to_dict()
        elif args.command == "validate":
            report = validate(dataset, strict=args.strict, sample_limit=args.sample_limit).to_dict()
            status = int(not report["passed"])
        else:
            report = audit(dataset, strict=args.strict, sample_limit=args.sample_limit)
            status = int(not report["validation"]["passed"])
        if args.output:
            protected = (args.input, args.schema) if args.schema else (args.input,)
            write_json_report(report, args.output, overwrite=args.overwrite, protected=protected)
        else:
            sys.stdout.write(json_text(report))
        return status
    except (SchemaError, UnicodeError) as exc:
        print(f"Invalid configuration: {exc}", file=sys.stderr)
        return 2
    except SciDataGuardError as exc:
        print(f"SciDataGuard failed: {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError):
        print("SciDataGuard encountered an output or runtime error", file=sys.stderr)
        return 3
