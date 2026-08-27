from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_1d_float_array(
    values: ArrayLike,
    *,
    name: str,
    allow_empty: bool = False,
    require_finite: bool = True,
    require_nonnegative: bool = False,
) -> NDArray[np.float64]:
    """
    Convert an array-like input into a validated 1D float NumPy array.
    """

    arr = np.asarray(values, dtype=float)

    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; got shape {arr.shape}."
        )

    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must not be empty.")

    if require_finite and not np.all(np.isfinite(arr)):
        bad_positions = np.flatnonzero(~np.isfinite(arr))[:5].tolist()

        raise ValueError(
            f"{name} contains non-finite values at positions "
            f"{bad_positions}."
        )

    if require_nonnegative and np.any(arr < 0):
        bad_positions = np.flatnonzero(arr < 0)[:5].tolist()

        raise ValueError(
            f"{name} must be nonnegative; negative values found "
            f"at positions {bad_positions}."
        )

    return arr


def as_1d_bool_array(
    values: ArrayLike,
    *,
    name: str,
) -> NDArray[np.bool_]:
    """
    Validate binary coverage indicators.

    Accepted values are:
        True / False
        1 / 0
    """

    arr = np.asarray(values)

    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; got shape {arr.shape}."
        )

    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")

    valid = np.isin(
        arr,
        [0, 1, False, True],
    )

    if not np.all(valid):
        bad_positions = np.flatnonzero(~valid)[:5].tolist()

        raise ValueError(
            f"{name} must contain only True/False or 1/0 values; "
            f"invalid values at positions {bad_positions}."
        )

    return arr.astype(bool, copy=False)


def validate_probability(
    value: Real,
    *,
    name: str,
    allow_endpoints: bool = False,
) -> float:
    """
    Validate a scalar probability.
    """

    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar.")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    if allow_endpoints:
        valid = 0 <= value <= 1
        interval = "[0, 1]"
    else:
        valid = 0 < value < 1
        interval = "(0, 1)"

    if not valid:
        raise ValueError(
            f"{name} must lie in {interval}; got {value}."
        )

    return value


def validate_positive_real(
    value: Real,
    *,
    name: str,
    allow_zero: bool = False,
) -> float:
    """
    Validate a positive finite real number.
    """

    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar.")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    if allow_zero:
        if value < 0:
            raise ValueError(
                f"{name} must be nonnegative; got {value}."
            )

    elif value <= 0:
        raise ValueError(
            f"{name} must be positive; got {value}."
        )

    return value


def validate_positive_int(
    value: Any,
    *,
    name: str,
    allow_none: bool = False,
) -> int | None:
    """
    Validate a positive integer.
    """

    if value is None and allow_none:
        return None

    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(
            f"{name} must be a positive integer."
        )

    value = int(value)

    if value < 1:
        raise ValueError(
            f"{name} must be at least 1; got {value}."
        )

    return value


def validate_same_length(**arrays) -> int:
    """
    Require all supplied arrays to have the same length.
    """

    lengths = {
        name: arr.size
        for name, arr in arrays.items()
    }

    if len(set(lengths.values())) > 1:
        formatted = ", ".join(
            f"{name}={length}"
            for name, length in lengths.items()
        )

        raise ValueError(
            f"Arrays must have the same length; got {formatted}."
        )

    return next(iter(lengths.values())) if lengths else 0