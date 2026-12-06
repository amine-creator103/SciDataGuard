# Units and uncertainty

Units are schema metadata interpreted by the built-in Pint registry.
Use compound unit expressions such as `m/s**2` with bounded literal powers.
Conversions preserve row order and missingness. They update the declared unit,
bounds, and numeric categories. Use `degC` or `degF` for absolute temperatures
and `delta_degC` or `delta_degF` for their differences. For example, 0 °C is
273.15 K, while a standard uncertainty of 2 °C corresponds to 2 K or 3.6
delta degrees Fahrenheit. A companion needs explicitly declared compatible
units. Percent is a scaled dimensionless unit. Logarithmic units are rejected.

`propagate(operation, x, ux, y, uy)` performs first-order independent
propagation with identical input shapes. For exact scaling, use the scalar
factor as `y` and omit `uy`. Values and uncertainties must be finite.
Uncertainties are nonnegative and use the same units as their associated
values. Sum and difference require compatible units converted by the caller.
Product and quotient yield the product and quotient units, respectively.

| Operation | Standard uncertainty |
| --- | --- |
| Sum, difference | hypot(ux, uy) |
| Product | hypot(y × ux, x × uy) |
| Quotient | hypot(ux / y, x × uy / y²) |
| Exact scale | abs(y) × ux |

The model assumes independent inputs and locally linear error propagation.
Repeated use of a random variable may violate independence. One standard
deviation does not imply a specific coverage probability without a model.
Zero denominators, shape mismatches and overflow raise `UncertaintyError`.

See the [JCGM publications](https://www.bipm.org/en/committees/jc/jcgm/publications)
for metrology guidance on measurement uncertainty.
