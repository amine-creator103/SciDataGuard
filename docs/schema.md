# Schema and ingestion

`DatasetSchema.from_json(path)` accepts a UTF-8 version-1 schema. Unknown keys
and duplicate JSON keys are errors. For a runnable schema see
`data/lab-schema.json` in the repository.

| Field | Meaning |
| --- | --- |
| `columns` | Ordered declarations with unique names |
| `extra_columns`, `duplicate_rows` | `allow`, `warn`, or `error` |
| `primary_key` | Sequence of declared columns. Missing key components fail |
| `timestamp_column`, `require_timezone` | Select a datetime column and require explicit UTC offset when enabled |
| `missing_tokens` | Exact string matches before parsing. Default is the empty string |

Each `ColumnSpec` has a name and dtype (`string`, `float`, `integer`, `boolean`,
or `datetime`). `required` controls column presence. `nullable` controls
missing cells. `unique` checks all eligible, nonmissing values.
`min_value` and `max_value` are inclusive. `allowed_values` constrains
typed categories. `unit` records measurement units. `uncertainty_column`
links one distinct numeric companion. `description` is optional metadata.

CSV reads regular local files with one header, UTF-8 with optional BOM, comma
delimiter, double quotes and doubled internal quotes by default. Supply
`CSVOptions` for dialect, encoding, byte and record limits, or an exact
expected column count. Default limits are 64 MiB, one million records, 4,096 columns, two million
data cells, and 1,048,576 characters per logical record. The standard CSV
parser also imposes its field-size limit. Malformed
quoting, duplicate headers and incorrect widths fail the read. A single-field
header containing a common alternate delimiter can be rejected as ambiguous.
An explicitly declared header name overrides this heuristic. Quoted multiline
fields retain their original LF or CRLF line endings.

Without a schema, fields remain strings. With a schema, numbers use decimal
lexical syntax, booleans use true/false, and datetimes use ISO parsing with up to nine fractional second digits. Longer
fractional precision remains text and fails datetime validation.
Unparseable tokens remain strings for validation. NaN spelled as text stays
text unless configured as a missing token. Infinity parses as a nonfinite
number in float columns. Whitespace is preserved in strings and identifiers.
