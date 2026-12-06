# Contributing

Create a virtual environment and install `.[dev]` from the repository root.
Run `python -m pytest`, `python -m ruff check .`,
`python -m ruff format --check .` and `python -m mypy src/scidataguard`.
Activate the virtual environment first or use its interpreter directly.

A bug report should include the package and Python versions, operating system,
a minimal synthetic input and schema, reproduction steps, expected behavior
and observed output. Remove confidential metadata. A scientific change should
include its assumptions, units, and an independently computed reference case.
