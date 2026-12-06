# API and CLI

| Python interface | Result |
| --- | --- |
| `DatasetSchema`, `ColumnSpec`, `CSVOptions` | Immutable configuration |
| `ScientificDataset(frame, schema)`, `read_csv(path, schema=...)` | Owned table. `dataset.frame` returns a copy |
| `validate(dataset, strict=False, sample_limit=10)` | Structured validation result |
| `profile(dataset)` | Per-column quality profile |
| `convert_units(dataset, column, target_unit)` | Derived dataset and operation record |
| `apply_missing(dataset, columns, policy, value=...)` | Derived dataset and operation record |
| `propagate(operation, x, ux, y, uy)` | Value and standard uncertainty arrays |
| `audit(dataset)` | Versioned JSON-ready report |
| `reporting.manifest(dataset)`, `reporting.write_json_report(report, path)` | Provenance and atomic output |

Use `scidataguard` or `python -m scidataguard`. Each command takes a local CSV
path, optional `--schema PATH`, `--delimiter CHAR`, and `--output PATH`.
Output is JSON on stdout when a file is not selected. Supply `--overwrite`
to replace an existing output. `validate` and `audit` accept `--strict`
and `--sample-limit N`. Check installed help with `scidataguard --help`.

Exit codes are 0 for success, 1 for reportable validation failures, 2 for bad
usage or invalid configuration, and 3 for input, output or runtime failure.
Errors use stderr. Check the file format and delimiter after a read error and
confirm that the output is a writable location distinct from the inputs.
