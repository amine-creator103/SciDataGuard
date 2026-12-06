# Implementation status

| Phase | Status | Scope |
| --- | --- | --- |
| A Discovery | Verified | New src-layout repository. PyPI JSON endpoint returned 404 for the provisional distribution name at the time checked |
| B Core ingestion and validation | Verified | Bounded CSV, typed schemas, positional rule results, validate CLI |
| C Measurement audit | Verified | Profiling, explicit missingness, affine units and uncertainty, independent propagation, JSON and provenance |
| D Build and documentation | Verified locally | Wheel, sdist, strict MkDocs and CI workflow |
| E Stable expansion | Verified locally | Flat JSON, Parquet, Excel, time-series, statistics/signals, anomalies, covariance, YAML/JSON pipeline, HTML and plots |
| F Experimental | Verified locally | Seeded Monte Carlo for independent normal inputs and one vectorized scalar output per draw |
| G Release audit | Verified locally | Dependency audit, local verification, reviewed public candidate |

The experimental roadmap still includes Polars and xarray interoperability,
chunked mergeable statistics, plugin discovery, and benchmark scaling beyond
the sizes measured here.

## Performance measurements

`python benchmarks/benchmark_audit.py` measured in-memory audit only,
including validation, profiling and provenance assembly. Input construction
and report writing were outside the timed region. The run used Linux x86_64,
CPython 3.14.6, NumPy 2.5.5, pandas 3.1.2, Pint 0.26.2, four numeric columns,
seed 42 and three wall-clock repetitions per size. A separate traced pass
measured peak Python allocations rather than process RSS.

| Rows | Median time | Peak Python allocation |
| ---: | ---: | ---: |
| 1,000 | 0.0239 s | 215,188 bytes |
| 100,000 | 0.7581 s | 12,695,236 bytes |
