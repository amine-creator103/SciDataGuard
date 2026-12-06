# Provenance and reports

Source SHA-256 covers the bytes read from the input descriptor. Schema and
configuration digests cover compact, sorted-key JSON. Table digest version 1
covers an ordered header of column names and pandas dtype names and an ordered
sequence of row arrays. It ignores the index. Cells use tagged decimal
integers, hexadecimal floating point, ISO dates/timestamps, booleans,
strings and null for missing values. Unsupported Python objects fail early.
Digest equivalence is scoped to the supported serialization and software
environment. Timezone and dtype canonicalization may differ across backends.

The manifest records ordered operation indices, input and output table/schema
hashes, and canonical parameters. Known sensitive explicit constant fills are
redacted in reports. The parameter digest remains sensitive to their value.
Package and Python versions appear separately from the content fingerprint,
except an operation records the package version responsible for it.
Run timestamps and paths are omitted from the report.

Audit format 1 includes validation, profile, provenance and limits.
Serialization disallows NaN and Infinity literals. Reports omit data rows;
column labels, summaries and fingerprints still warrant review before sharing.
Reports use an explicit destination and a temporary sibling file. The default
publish step uses an atomic hard link, which requires filesystem support.
