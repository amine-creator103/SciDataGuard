# Changelog

## Unreleased

- Preserve nanosecond timestamp precision and exact ordering at large schema bounds.
- Correct descriptive reductions, large-offset regression and correlation, spectral scaling,
  covariance propagation, and overflowing finite time-series averages.
- Bound record, field and table allocation, and guard against silent data loss in Excel and Parquet.
- Add an independent audit report, scientific validation matrix, and regression coverage.
- Document copyright and private vulnerability reporting, and scan source and dependencies in CI.

## 0.1.0

- Add local CSV ingestion, versioned schema validation, and quality profiles.
- Add physical unit conversion, independent uncertainty, and explicit missing-data policies.
- Add deterministic provenance, JSON reporting, and the audit CLI.
- Add flat JSON, Parquet and Excel adapters, time-series operations, and scientific analysis.
- Add anomaly flags, covariance propagation, safe local pipelines, HTML audits and plots.
- Add experimental seeded Monte Carlo propagation for independent normal inputs.
