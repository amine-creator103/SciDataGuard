"""First-order propagation of independent standard uncertainties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .exceptions import UncertaintyError


@dataclass(frozen=True, slots=True)
class UncertainResult:
    value: NDArray[np.float64]
    uncertainty: NDArray[np.float64]
    method: str = "first-order independent standard uncertainty"


def _input(value: ArrayLike) -> NDArray[np.float64]:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise UncertaintyError("Inputs must be real numbers")
        array = raw.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise UncertaintyError("Inputs must be real numbers") from exc
    if not np.isfinite(array).all():
        raise UncertaintyError("Missing and nonfinite inputs are forbidden")
    return array


def propagate(
    operation: Literal["sum", "difference", "product", "quotient", "scale"],
    x: ArrayLike,
    ux: ArrayLike,
    y: ArrayLike,
    uy: ArrayLike | None = None,
) -> UncertainResult:
    """Propagate independent one-SD uncertainties for identically shaped inputs.

    For scale, y is one exact scalar and uy must be omitted. Other operations
    require both value/uncertainty pairs. Units must be consistent at the caller.
    """
    if operation not in ("sum", "difference", "product", "quotient", "scale"):
        raise UncertaintyError("Unknown propagation operation")
    left, left_u, right = map(_input, (x, ux, y))
    if left.shape != left_u.shape or (left_u < 0).any():
        raise UncertaintyError("Value and nonnegative uncertainty shapes must match")
    with np.errstate(all="ignore"):
        if operation == "scale":
            if right.ndim or uy is not None:
                raise UncertaintyError("Scale requires an exact scalar")
            result, error = left * right, left_u * abs(right)
        else:
            if uy is None:
                raise UncertaintyError("Second standard uncertainty is required")
            right_u = _input(uy)
            if left.shape != right.shape or left.shape != right_u.shape or (right_u < 0).any():
                raise UncertaintyError(
                    "All shapes must match and uncertainties must be nonnegative"
                )
            if operation in ("sum", "difference"):
                result = left + right if operation == "sum" else left - right
                error = np.hypot(left_u, right_u)
            elif operation == "product":
                result, error = left * right, np.hypot(right * left_u, left * right_u)
            else:
                if (right == 0).any():
                    raise UncertaintyError("Quotient denominator must be nonzero")
                result = left / right
                # Keep the derivative product in mantissa/exponent form until final rounding.
                lm, le = np.frexp(left)
                um, ue = np.frexp(right_u)
                rm, re = np.frexp(right)
                term = np.ldexp((lm * um) / (rm * rm), le + ue - 2 * re)
                error = np.hypot(left_u / right, term)
    if not np.all(np.isfinite(result)) or not np.all(np.isfinite(error)):
        raise UncertaintyError("Propagation overflowed")
    return UncertainResult(np.asarray(result), np.asarray(error))


def propagate_covariance(
    jacobian: ArrayLike, covariance: ArrayLike, *, tolerance: float = 1e-12
) -> NDArray[np.float64]:
    """Return output covariance J C Jᵀ for a caller-supplied first-order Jacobian.

    Tolerance is applied to normalized correlations, for symmetry and
    positive semidefiniteness. Zero variances require zero cross-covariances.
    Input representations must use coherent units.
    """
    jac, cov = _input(jacobian), _input(covariance)
    if (
        jac.ndim != 2
        or not all(jac.shape)
        or cov.shape != (jac.shape[1], jac.shape[1])
        or not 0 <= tolerance <= 1e-3
    ):
        raise UncertaintyError("Invalid covariance or Jacobian shape or tolerance")
    variances = np.diag(cov)
    if np.any(variances < 0):
        raise UncertaintyError("Covariance variances must be nonnegative")
    zero = variances == 0
    if np.any(cov[zero] != 0) or np.any(cov[:, zero] != 0):
        raise UncertaintyError("Zero-variance variables cannot have nonzero covariance")
    deviations = np.sqrt(variances)
    scales = np.where(zero, 1.0, deviations)
    # Divide by the larger scale first. For a valid covariance this quotient
    # is bounded by the smaller scale even for very unequal variances.
    larger = np.maximum(scales[:, None], scales[None, :])
    smaller = np.minimum(scales[:, None], scales[None, :])
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (cov / larger) / smaller
    if not np.isfinite(normalized).all() or np.any(np.abs(normalized) > 1 + tolerance):
        raise UncertaintyError("Covariance must be positive semidefinite")
    if np.max(np.abs(normalized - normalized.T)) > tolerance:
        raise UncertaintyError("Covariance must be symmetric")
    try:
        eigenvalues, vectors = np.linalg.eigh((normalized + normalized.T) / 2)
    except np.linalg.LinAlgError as exc:
        raise UncertaintyError("Covariance decomposition did not converge") from exc
    if np.min(eigenvalues) < -tolerance:
        raise UncertaintyError("Covariance must be positive semidefinite")
    factor = vectors * np.sqrt(np.maximum(eigenvalues, 0))
    with np.errstate(over="ignore", invalid="ignore"):
        projection = (jac * deviations) @ factor
        output = projection @ projection.T
    if not np.isfinite(output).all():
        raise UncertaintyError("Covariance propagation overflowed")
    return output
