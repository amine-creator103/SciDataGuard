# Release checks

Install the development extra in a virtual environment, then use its Python.

```sh
python -m ruff check .
python -m ruff format --check .
python -m mypy src/scidataguard
python -m pytest --cov=scidataguard --cov-branch --cov-report=term
python -m build
python -m twine check dist/*
python -m mkdocs build --strict
```

Inspect the wheel and sdist. Install the wheel into a fresh environment and
run imports, both CLI entry points, and the synthetic example. Review the
candidate git diff for credentials, generated output and private inputs.
Verify rights and owner metadata before package-registry publication.

With uv, `uv sync --locked --all-extras` recreates the developer dependency
set for the selected supported interpreter. The lock uses PyPI artifacts.
The MIT project license covers original code and synthetic data. Runtime
libraries remain separate packages and retain their own licenses. Installed
direct dependency metadata identifies BSD-family licenses for pandas, Pint,
NumPy and SciPy, Apache-2.0 for PyArrow, MIT for openpyxl and PyYAML, and
PSF-family terms for defusedxml and matplotlib. NumPy also lists bundled
component licenses. The wheel does not redistribute those third-party binaries.
