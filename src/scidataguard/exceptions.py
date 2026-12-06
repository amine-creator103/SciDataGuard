"""Public exception hierarchy."""


class SciDataGuardError(Exception):
    """Base for expected library failures."""


class SchemaError(SciDataGuardError):
    """Invalid schema or configuration."""


class DataReadError(SciDataGuardError):
    """Input could not be read as the declared format."""


class ValidationError(SciDataGuardError):
    """An operation cannot proceed with the available data."""


class UnitConversionError(ValidationError):
    """Unit semantics or conversion failed."""


class UncertaintyError(ValidationError):
    """Uncertainty propagation is undefined for the inputs."""


class PipelineError(SciDataGuardError):
    """Pipeline configuration or execution failed."""


class MissingOptionalDependencyError(SciDataGuardError):
    """An optional feature requires an additional dependency."""
