# Security policy

## Report a vulnerability privately

Sign in to GitHub, open the repository's [Security advisories](https://github.com/amine-creator103/SciDataGuard/security/advisories)
page, and select **Report a vulnerability**. Use the private report for
suspected security issues. Use public issues for ordinary bugs.

Include the affected SciDataGuard version or commit, Python and dependency
versions, a minimal synthetic reproduction, and the impact you observed.
Remove credentials, identifiable information, and private datasets from any
attachments. Coordinate public disclosure through the private report so a
fix or workaround can be prepared.

## Handle inputs and reports safely

- Run audits in a trusted local environment, and choose input and output
  directories that other processes cannot modify unexpectedly.
- Process untrusted compressed files in a separate environment with resource
  limits. See the [threat model](docs/limitations.md) for parser and file
  boundary details.
- Review reports before sharing them. Column labels, aggregate statistics,
  and anomaly results can reveal sensitive information even when an audit
  omits original rows.

## Security checks

GitHub Actions runs Bandit on the Python source and pip-audit against the
installed development and optional dependencies. GitHub secret scanning
and push protection are enabled on this repository.

To reproduce the Python checks locally, install the development and optional
dependencies using the project lockfile:

```sh
uv sync --locked --all-extras
uv run --locked --all-extras python -m bandit -q -r src/scidataguard scripts examples benchmarks
uv run --locked --all-extras python -m pip_audit --skip-editable --progress-spinner off
```

The dependency check queries the advisory database for known vulnerabilities.
The editable SciDataGuard package is checked by the source scan and test
suite. The independent audit report describes the broader review and its
scope. [Independent audit report](https://github.com/amine-creator103/SciDataGuard/blob/main/AUDIT_REPORT.md)
