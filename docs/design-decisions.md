# Design decisions

Use pandas for a single tabular representation, NumPy for numerical kernels, Pint for physical units, and the Python standard library for schema serialization, CSV parsing and the CLI. Use strict typed dataclasses for schema options so callers need no validation framework. CSV fields preserve their spelling until a schema requests conversion. Separate malformed file errors from scientific violations so one bad measurement does not erase the source evidence.

| Priority | Public interfaces | Initial checks |
| --- | --- | --- |
| P0 | DatasetSchema, ColumnSpec, ScientificDataset, read_csv, validate, profile, convert_units, apply_missing, propagate, audit | Parsing, validation masks, numerical reference cases, subprocess CLI, provenance properties |
| P1 | Optional adapters, time-series, statistical and signal functions, anomalies, pipelines and reports | Independent numerical fixtures, adapter isolation, config/path safeguards |
| P2 | Experimental interoperability and scaling | Deferred pending verified stable features |

Keep reports versioned, use positional row references, and keep raw measurements out of report payloads. Copy data at public dataset boundaries to keep provenance tied to the data that was transformed. Fingerprints express integrity and reproducibility within the documented representation.
