"""Physical unit conversion with separate absolute and difference semantics."""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import pint

from .dataset import ScientificDataset
from .exceptions import UnitConversionError

_ABSOLUTE = {"degree_Celsius": "delta_degC", "degree_Fahrenheit": "delta_degF"}
_DELTA = {"delta_degree_Celsius", "delta_degree_Fahrenheit"}
_SIMPLE = re.compile(r"[A-Za-z_µμ°%][A-Za-z_µμ°%0-9]*")


@lru_cache(maxsize=1)
def _registry() -> pint.UnitRegistry:
    return pint.UnitRegistry()


def parse_unit(text: str, *, delta: bool = False) -> Any:
    """Parse bounded Pint syntax, rejecting logarithmic and ambiguous affine units."""
    if (
        not isinstance(text, str)
        or len(text) > 120
        or not re.fullmatch(r"[A-Za-z_µμ°%0-9*/().+ \-]+", text)
    ):
        raise UnitConversionError("Unsupported unit syntax")
    # Limit exponent size before handing expressions to Pint.
    if any(int(token) > 100 for token in re.findall(r"[0-9]+", text)):
        raise UnitConversionError("Unit exponent or numeric token exceeds limit")
    registry = _registry()
    try:
        unit = registry.parse_units(text, as_delta=False)
        names = unit._units
        for name in names:
            converter = registry._units[name].converter
            if converter is None or not converter.is_multiplicative:
                if name not in _ABSOLUTE or len(names) != 1 or names[name] != 1:
                    raise UnitConversionError("Unsupported nonmultiplicative unit")
                if delta or not _SIMPLE.fullmatch(text.strip()):
                    raise UnitConversionError(
                        "Use explicit delta units for temperature differences"
                    )
    except (pint.PintError, TypeError, ValueError, ArithmeticError) as exc:
        raise UnitConversionError("Invalid or unsupported unit") from exc
    return unit


def difference_unit(text: str) -> Any:
    """Return the unit for one standard deviation of a measurement."""
    unit = parse_unit(text)
    return parse_unit(_ABSOLUTE[str(unit)], delta=True) if str(unit) in _ABSOLUTE else unit


def _apply(values: Any, source: Any, target: Any) -> Any:
    try:
        with np.errstate(all="ignore"):
            result = _registry().Quantity(values, source).to(target).magnitude
    except (pint.PintError, ArithmeticError) as exc:
        raise UnitConversionError("Source and target units cannot be converted") from exc
    if not np.all(np.isfinite(result)):
        raise UnitConversionError("Conversion produced a nonfinite result")
    return result


def convert_units(dataset: ScientificDataset, column: str, target_unit: str) -> ScientificDataset:
    """Convert one numeric measurement and any declared uncertainty companion."""
    from .validation import finite, matches

    specs = {spec.name: spec for spec in dataset.schema.columns}
    spec = specs.get(column)
    if spec is None or spec.unit is None or column not in dataset._frame:
        raise UnitConversionError("Conversion requires a present column with declared units")
    if any(other.uncertainty_column == column for other in specs.values()):
        raise UnitConversionError("Convert uncertainty together with its measurement")
    source, target = parse_unit(spec.unit), parse_unit(target_unit)
    source_delta, target_delta = str(source) in _DELTA, str(target) in _DELTA
    if source_delta != target_delta:
        other = target if source_delta else source
        if str(other) in _ABSOLUTE or str(other) == "kelvin":
            raise UnitConversionError("Ambiguous conversion between absolute and delta temperature")
    frame = dataset.frame

    def transform(name: str, from_unit: Any, to_unit: Any, *, uncertainty: bool = False) -> None:
        original = specs[name]
        series = frame[name]
        present = series.notna()
        for value in series[present]:
            if not matches(value, original.dtype) or not finite(value):
                raise UnitConversionError(
                    "Conversion requires finite, correctly typed measurements"
                )
            if isinstance(value, (int, np.integer)) and int(float(value)) != int(value):
                raise UnitConversionError(
                    "Integer measurement cannot be represented exactly as binary64"
                )
            if uncertainty and value < 0:
                raise UnitConversionError("Standard uncertainty must be nonnegative")
        result = pd.Series(pd.NA, index=series.index, dtype="Float64")
        result.loc[present] = _apply(series[present].to_numpy(dtype=float), from_unit, to_unit)
        frame[name] = result

        def bound(value: float | None) -> float | None:
            return None if value is None else float(_apply(float(value), from_unit, to_unit))

        specs[name] = replace(
            original,
            dtype="float",
            unit=str(to_unit),
            min_value=bound(original.min_value),
            max_value=bound(original.max_value),
            allowed_values=None
            if original.allowed_values is None
            else tuple(
                float(_apply(float(value), from_unit, to_unit)) for value in original.allowed_values
            ),
        )

    transform(column, source, target)
    if spec.uncertainty_column is not None:
        companion = specs[spec.uncertainty_column]
        if companion.unit is None or companion.name not in frame:
            raise UnitConversionError("Conversion requires a present companion with declared units")
        if (frame[column].isna() & frame[companion.name].notna()).any():
            raise UnitConversionError("Uncertainty has no corresponding measurement")
        transform(
            companion.name,
            parse_unit(companion.unit, delta=True),
            difference_unit(target_unit),
            uncertainty=True,
        )
    return dataset.derive(
        frame,
        replace(dataset.schema, columns=tuple(specs.values())),
        "convert_units",
        {"column": column, "target_unit": str(target)},
    )
