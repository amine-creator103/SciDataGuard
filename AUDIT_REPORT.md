# SciDataGuard independent audit

**Verdict — READY WITH DOCUMENTED LIMITATIONS** for the source repository and tested artifacts.
The audit started at `84533388136a86b123b28d425508957817141161` on `main`.
This verdict concerns the supported inputs and scientific models exercised
here. The repository and artifact change history remain separate from
distribution-registry publication.

## Scope and environment

The inventory covered the Python API, CLI, all declared extras, case fixtures,
examples, package metadata, dependency lock, CI, and documentation. The
[scientific validation matrix](docs/scientific-validation.md) connects each
feature to a definition, reference, test and observed result. Weighted
statistics, exclusive bounds, distributed processing and streaming analysis
remain outside the supported feature set. Seeded Monte Carlo is experimental.

The full run used CPython 3.14.6, uv 0.13.13, NumPy 2.5.5, pandas 3.1.2,
Pint 0.26.2, SciPy 1.18.1, PyArrow 26.0.1, openpyxl 3.1.5,
PyYAML 6.0.4 and matplotlib 3.11.2. Verification used Linux x86-64 on an
Intel Core i5-4300U with four logical CPUs and 7.7 GiB memory. The baseline
core suite and the clean wheel core suite used CPython 3.12.3. Local platform
tests were confined to Linux. The CI matrix adds Ubuntu Python 3.11–3.14
and Windows Python 3.12 core.

## Findings and repairs

| ID | Severity | Reproduced evidence and impact | Repair and verification |
| --- | --- | --- | --- |
| F1 | High | Near-constant sample SD and large-offset regression were inaccurate. The mean could lose a representable residual during cancellation, including when the intermediate sum overflowed. | Translate before scaling, use compensated or exact accumulation as required, and evaluate linear quantiles without subtracting opposite-sign extremes. Regression evidence in `test_near_constant_sample_sd_and_cancellation`, `test_scaling_fallback_preserves_residual_after_partial_sum_overflows`, and `test_affine_invariance_with_large_offset`. |
| F2 | High | A projection onto the 1e-300 variance of a 1e300 / 1e-300 diagonal covariance returned zero. Global scaling also hid an invalid low-scale covariance block. | Normalize by each input SD, enforce PSD and symmetry in correlation coordinates, then project. `test_covariance_preserves_small_variance_and_rejects_local_non_psd` and the analytic two-output example pass. |
| F3 | High | Native pandas numeric comparisons could accept values on the wrong side of a bound near 2⁵³. A related profile could report zero variance for distinct large integers. | Use exact comparisons at large boundaries. Report `precision_limit` when the binary64 sample collapses distinct observations. Tests cover NumPy integers, nullable integers, object-backed values and large integral bounds on float columns. |
| F4 | High | Two distinct nanosecond observations collapsed during CSV timestamp parsing, altering duration and duplicate decisions. | Preserve fractional seconds through nanoseconds and keep unsupported precision as an invalid cell. `test_nanosecond_csv_and_audit` verifies the 2 ns interval. |
| F5 | High | Spreadsheet dimensions could hide actual observations. Parquet export could silently lose row count for a populated table with no fields. | Count Excel observations from the bounded stream and reject unrepresentable Parquet shapes before output. Both use real-file regressions. |
| F6 | Medium | The smallest binary64 subnormal signal lost its FFT DC component, and an aggregate of two 1e308 samples could fail despite a representable mean. | Normalize FFT inputs before the transform and use stable mean fallback for affected time bins and rolling windows. |
| F7 | Medium | Original CSV limits bounded bytes and rows, leaving width and cell-allocation amplification weakly controlled. | Add configurable record, column, and cell limits for CSV, row and cell limits for JSON, and safeguards for XML parser configuration and actual Excel cells. Confirmed with small local fixtures. |
| F8 | Medium | Unit conversion could round an integral schema constraint independently of the measurement. A delimiter heuristic also rejected explicitly quoted single-field headers. | Reject lossy integral metadata conversion, bound unit-expression powers, and honor explicit CSV quoting. |

All eight findings are resolved by locally verified tests. The first ten
independent regression probes returned seven failures on the original
implementation and three passes. Three supplemental checks reproduced adapter
and intermediate-sum defects. Four additional checks exposed the integer-bound
and zero-variance problems. Two draft scientific oracles were corrected during
the audit after checking the exact df=2 distribution and allowing causal
filter startup to settle. The final filter tolerances were unchanged.

Source inspection found no stubbed public features. The lexical parser
intentionally preserves invalid tokens as text for later validation.
Numerical warning suppression was reviewed where the caller explicitly
handles nonfinite output. Public feature coverage is established by tests
and the matrix. It does not certify every possible input.

## Executed checks

| Check | Baseline | Corrected |
| --- | --- | --- |
| Full suite with extras | PASS, 57 passed, 0 failed, 0 skipped in 27.34 s | PASS, 126 passed, 0 failed, 0 skipped in 20.36 s |
| Core suite | PASS, 49 passed and 8 optional skips in 10.83 s | PASS, 110 passed and 16 optional skips in 14.39 s, against the installed wheel |
| Statement and branch coverage | 90.44% lines and 75.26% branches | PASS, 94.62% lines (1,722/1,820) and 87.30% branches (550/630) |
| Ruff lint and formatting, mypy, strict MkDocs | PASS | PASS |
| Isolated build and Twine check | PASS for wheel and sdist | PASS for wheel and sdist |
| Artifact inspection and external clean install | Corrected artifacts selected for this check | PASS. 28 wheel and 64 source archive entries. Both expose version 0.1.0 and the expected CLI. Wheel import was verified from site-packages, and the laboratory example ran on both installs |
| Dependency consistency | PASS, `pip check` in locked development environment | PASS, 17 wheel environment packages checked by `uv pip check` |
| Dependency vulnerabilities | Scan used the installed audited dependency set | PASS, pip-audit 2.10.1 reported zero known vulnerabilities in 92 third-party packages. SKIPPED, local SciDataGuard was absent from the registry database |
| Static application security | Inspection of input, transformation, and output boundaries | PASS, Bandit 1.9.4 reported zero findings in the corrected source, examples, scripts and benchmarks |
| Secret indicators | Local Git history checked | PASS, tracked candidate and reachable commit blobs scanned with no match for selected credential and private-key formats |
| Focused mutation checks | Applied only in disposable copies of repaired source | PASS, independent tests detected wrong SD degrees of freedom, the wrong product sensitivity, and omitted FFT one-sided doubling |
| GitHub Actions | PASS, all six jobs on the exact starting commit | The audit commit has its own post-push run. Inspect the commit-specific check on `main` |

The selected secret patterns detect common credential formats, including
GitHub and cloud keys, URL credentials, and private-key markers. The check
does not establish the absence of every private value. No verified critical,
high, or low security vulnerability was identified in the audited scope.
F7 is a medium-severity local resource/control finding. GitHub Actions uses
read-only repository permissions, pinned actions, and no untrusted
write-token job. Direct dependencies retain their upstream licenses.
SciDataGuard source and synthetic fixtures retain their existing MIT license.

[Baseline GitHub Actions run](https://github.com/amine-creator103/SciDataGuard/actions/runs/47678043829) ·
[Audit commit checks on main](https://github.com/amine-creator103/SciDataGuard/actions/workflows/ci.yml?query=branch%3Amain)

### Reproduction commands

Run these in the isolated environment created by `uv sync --locked --all-extras`.
Use a separate clean environment for the built wheel and source archive.

```sh
python --version
python -m pip check
python -m pytest -ra --cov=scidataguard --cov-branch --cov-report=term-missing --cov-report=xml
python -m ruff check .
python -m ruff format --check .
python -m mypy src/scidataguard
python -m mkdocs build --strict
python -m build --installer uv
python -m twine check dist/*
python -m pip_audit --progress-spinner off
bandit -q -r src/scidataguard scripts examples benchmarks
python benchmarks/benchmark_audit.py --rows 1000 10000 100000 --columns 4 --repeat 5 --seed 42
```

The independent laboratory workflow reported one missing value and one
out-of-range pressure. The engineering example reported 20.000 W and
0.539 W standard uncertainty.

## Comparative measurements

Both versions used the same locked interpreter and packages, four synthetic
numeric columns, seed 42, and five wall-clock repetitions. A separate
`tracemalloc` pass recorded peak Python allocation bytes. Input creation and
output writes were outside the timed region. The baseline cProfile run
identified repeated pandas per-cell mapping as the largest measured cost.
The repair uses vectorized native numeric classification and preserves the
mixed/object path.

| Rows | Baseline median [min–max], seconds | Corrected median [min–max], seconds | Baseline / corrected peak Python bytes |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.0224 [0.0201–0.2637] | 0.0103 [0.0099–0.2702] | 216,089 / 214,633 |
| 10,000 | 0.0900 [0.0870–0.0917] | 0.0174 [0.0169–0.0216] | 1,290,563 / 851,372 |
| 100,000 | 0.7609 [0.7460–0.7895] | 0.1474 [0.1261–0.1551] | 12,695,584 / 6,268,077 |

First-run initialization contributes to the 1,000-row variation. The timing
comparison applies to this synthetic numeric workload on one machine.
The memory measurement excludes process RSS and some native allocations.

## Remaining limitations

- Core processing is in memory. The comparative benchmark covers native
  numeric workloads through 100,000 rows. Big files and hostile compressed
  formats need external resource isolation.
- Descriptive and propagation results use binary64. Ill-conditioned fits,
  unresolvable differences, and extreme magnitudes remain limited by the
  available precision. Uncertainty claims require the documented model.
- Independent and covariance propagation are first-order approximations.
  Experimental Monte Carlo assumes independent normal inputs.
- Reports can expose column labels and summary statistics. Run local
  workflows in trusted directories, especially when other processes may
  modify output paths concurrently.
- Optional features were tested on Linux. The Windows CI job uses the
  core environment. An all-extras Windows run remains open.
