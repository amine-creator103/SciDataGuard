# Limitations and threat model

Core processing is in memory. CSV byte and row limits constrain input, while
decoded data and pandas objects can use more memory. Hashing, validation and
profiling scan cells. Exact distinct counts and quantiles can be expensive.
Use a smaller source for controlled experiments. Numeric summaries and unit
conversions use binary64. Rounding and underflow are possible.

The CLI assumes a trusted local execution environment and trusted parent
directories. It rejects ordinary input symlinks, special files and direct
output aliases. A hostile process with write access to the same directories
can race path checks. The CSV adapter avoids compressed input. Optional
compressed formats require additional resource isolation with hostile files.
No code evaluation, network I/O or plugin discovery runs during ordinary
audits. Configuration and column labels are treated as data.

Results describe explicit constraints and model assumptions. Measurement
uncertainty may reflect correlations, bias, nonlinear behavior, drift and
sampling effects beyond the independent first-order model. Validation has
no universal quality score. Audit summaries can disclose outliers and other
statistical information about confidential datasets. Review them before release.
