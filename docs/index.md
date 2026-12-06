# SciDataGuard

Use SciDataGuard to validate tabular scientific measurements and trace how data
changed during an audit.

Install from the project root with `python -m pip install .` inside a virtual
environment. Run `python examples/lab_measurements.py lab-audit.json` for the
end-to-end laboratory audit. The input has four synthetic rows and two deliberate
violations. Each output path must be new unless the CLI's `--overwrite` is given.

- [Schema and ingestion](schema.md)
- [Validation and quality](validation.md)
- [Scientific validation matrix](scientific-validation.md)
- [Units and uncertainty](measurements.md)
- [Provenance and reporting](provenance.md)
- [API and CLI](api.md)
- [Optional adapters, analysis, and pipelines](optional.md)
- [Limitations and security boundaries](limitations.md)
- [Implementation status](implementation-status.md)
- [Related work](landscape.md)
- [Design decisions](design-decisions.md)
- [Release checks](release-process.md)
- [Roadmap](roadmap.md)
