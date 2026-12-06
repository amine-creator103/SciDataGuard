# SciDataGuard

SciDataGuard audits tabular scientific measurements. It validates schema
constraints, summarizes missingness, converts physical units with standard
uncertainties, and writes reproducible JSON audits.

## Install from source

Use Python 3.11 or newer in an isolated environment.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
```

On Windows use `py -m venv .venv` and `.venv\Scripts\python.exe` for the Python commands below.

## Quickstart

Run the synthetic laboratory example from the repository root.

```sh
.venv/bin/python examples/lab_measurements.py lab-audit.json
.venv/bin/python examples/uncertainty_propagation.py
```

The first command converts pressure from kPa to Pa, including its standard
uncertainty. The output records one missing temperature and one pressure below
the configured lower bound. The second reports 20.000 W with a standard
uncertainty of 0.539 W for independent voltage and current.

```sh
.venv/bin/python -m scidataguard audit data/synthetic_measurements.csv --schema data/lab-schema.json
```

The CLI emits JSON and exits with code 1 for this deliberately invalid fixture.
Use `--help` to see `validate`, `profile` and `audit` options.

```python
from scidataguard import DatasetSchema, audit, convert_units, read_csv

schema = DatasetSchema.from_json("data/lab-schema.json")
dataset = read_csv("data/synthetic_measurements.csv", schema=schema)
converted = convert_units(dataset, "pressure", "Pa")
assert audit(converted)["validation"]["counts_by_rule"] == {
    "missing_value": 1,
    "out_of_range": 1,
}
```

See the [user guide](docs/index.md), [limitations](docs/limitations.md),
[contribution guide](CONTRIBUTING.md), [security policy](SECURITY.md), and
[MIT license](LICENSE).

Optional features include Parquet and Excel adapters, time-series analysis,
statistics and signals, anomaly flags, pipelines, HTML, and plots.
See the [optional features guide](docs/optional.md) for dependency groups
and scientific assumptions.
