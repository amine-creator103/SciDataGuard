# Optional adapters and analysis

Install the features you use in the project virtual environment.

```sh
python -m pip install '.[analysis,parquet,excel,pipeline,plots]'
```

| Module | Features |
| --- | --- |
| `adapters` | Flat JSON records, Parquet read and write with embedded schema, Excel named-sheet read |
| `timeseries` | UTC audit, explicit stable sort, fixed-width resampling, bounded interpolation, rolling mean |
| `stats` | Pearson and Spearman paired correlations, ordinary least squares, Student t interval |
| `signals` | FFT amplitude, Welch density, Butterworth filtering, linear detrending, moving average |
| `anomalies` | IQR and MAD flags with row-aligned information |
| `uncertainty` | Covariance propagation using an explicit Jacobian |
| `pipeline` | Versioned local YAML or JSON workflow dry run and execution |
| `visuals` | Standalone HTML and PNG/SVG plots |

## Adapters

JSON requires an array of records with the same field set and scalar finite
values or null. The default JSON limits are one million records and two million cells. Parquet supports scalar Arrow types representable by the table
model. The optional schema metadata is versioned. A supplied schema takes
precedence. Parquet excludes the pandas index, original Arrow/pandas backend
details and operation history. Nullable integers and booleans retain their
type, including nulls. A table with rows and no fields cannot be exported. Excel streams a single named OOXML sheet using a hardened XML parser.
Limits apply to actual rows and columns even when advisory dimensions are stale. Formulas are never evaluated and may appear as missing or stale cached
values. Macros and workbook links are not kept. File limits and metadata
checks reduce resource risks. Native decoders require trusted input or
external resource isolation for hostile files.

## Time, signals, and inference

Time-series operations accept an explicit source timezone for naive timestamps
or require each measurement timestamp to carry an offset. Ambiguous and
nonexistent local times remain unresolved. Audit steps compare adjacent valid
timestamps in original order. Relative irregularity and gaps use the median
positive interval. Resampling uses UTC, fixed widths and epoch origin. Users
specify closed side and label side. Bins report observed counts. Interpolation
is linear in time, never extrapolates, and accepts a maximum span between
observations. Its result exposes the imputed positions. It does not recover
unobserved high-frequency content. Sample-count rolling windows are trailing
by default. Centered windows can use future observations.

FFT and filters assume uniform sampling. If sample times are supplied in
seconds, steps are checked against the declared sample rate and relative
tolerance. If omitted, the caller must verify cadence. FFT output uses a
rectangular window, one-sided amplitude, and doubles interior bins only.
Welch uses Hann segments, half overlap, and constant detrending, with density
in measurement squared per Hz. Butterworth filters use second-order sections.
Causal filtering has startup transients. Offline zero-phase filtering can
distort boundaries and rejects inadequate padding. Frequencies use Hz.

Paired statistics omit pairs containing nonfinite values and expose sample
counts. Regression coefficients have units of response divided by predictor
and response, respectively. Associations alone do not establish causality.
The t interval assumes independent observations from a normal distribution
with a common unknown variance. The IQR score is distance outside the two
quartiles divided by their difference. MAD scores scale absolute deviations
by MAD divided by the normal consistency constant. Degenerate spread yields
no flags. These flags can identify valid discoveries as well as measurement
errors.

For `propagate_covariance(J, C)`, supply a Jacobian with one row per output
and one column per input, and a covariance matrix in compatible numerical units.
The function estimates output covariance as J C Jᵀ. It treats variances
individually and evaluates tolerance on the corresponding correlation matrix.
Negative variances and nonzero covariances for zero-variance inputs are rejected.
Roundoff-size negative correlation eigenvalues are clipped to zero. Output
standard uncertainties are square roots of diagonal entries.

## Local pipelines and reporting

See `examples/pipeline.yaml` for the version-1 syntax. The input is CSV. The
schema is inline, with the same fields as a standalone schema. Steps support
unit conversion and explicit missingness. `strict` treats warnings as
failures. Initial validation halts by default. Set
`stop_on_validation_error: false` to allow explicit repairs and revalidation.
Final validation must pass before export. Dry run inspects types, local paths,
and optional dependencies without reading input measurements or writing.
Pipeline paths are relative to explicit project and output roots. Output
parents must exist. Report export is required and Parquet export is optional.
No overwrite is permitted. When writing both outputs, the paths need a
filesystem that supports hard links between their directories. Failed
installation rolls back the artifacts already linked by that run.

HTML has local styles and escaped labels. Plots are bounded and use a
noninteractive canvas. Histogram bins are explicit, and time plots draw
individual points so gaps do not appear as connected observations.

## Experimental Monte Carlo

`scidataguard.experimental.monte_carlo_normal` samples independent normal
inputs from explicit means and standard deviations with a required seed.
Supply a trusted vectorized Python callable returning one real output per
draw. The result reports sample SD (`ddof=1`), empirical linear quantiles,
and requested and retained draw counts. By default any invalid draw fails
the operation. Drop mode conditions the distribution on retained draws.
Quantiles depend on the input model and Monte Carlo sampling error. Compare
results across sample counts and seeds before interpreting precision.
