from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._validation import (
    as_1d_bool_array,
    as_1d_float_array,
    validate_positive_int,
    validate_probability,
)


def make_lambda_grid(
    target_miscoverage: float,
    *,
    grid_size: int = 50,
    alternative_min: float | None = None,
    alternative_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct betting parameters from interpretable
    alternative miss probabilities.

    For null miss probability p0 and alternative q:

        lambda =
        (q - p0) /
        (p0 * (1 - p0))

    The resulting betting factor is equivalent to the
    Bernoulli likelihood ratio for q versus p0.
    """

    p0 = validate_probability(
        target_miscoverage,
        name="target_miscoverage",
    )

    grid_size = validate_positive_int(
        grid_size,
        name="grid_size",
    )

    headroom = 1 - p0

    if alternative_min is None:

        step = min(
            max(
                0.01,
                0.10 * p0,
            ),
            0.25 * headroom,
        )

        alternative_min = (
            p0 + step
        )

    else:
        alternative_min = validate_probability(
            alternative_min,
            name="alternative_min",
        )

    if alternative_max is None:

        alternative_max = (
            p0
            + 0.75 * headroom
        )

    else:
        alternative_max = validate_probability(
            alternative_max,
            name="alternative_max",
        )

    if not (
        p0
        < alternative_min
        <= alternative_max
        < 1
    ):
        raise ValueError(
            "Require target_miscoverage "
            "< alternative_min "
            "<= alternative_max < 1."
        )

    alternative_grid = np.linspace(
        alternative_min,
        alternative_max,
        grid_size,
        dtype=float,
    )

    lambda_grid = (
        alternative_grid - p0
    ) / (
        p0 * (1 - p0)
    )

    if (
        np.any(lambda_grid < 0)
        or np.any(
            lambda_grid
            >= 1 / p0
        )
    ):
        raise RuntimeError(
            "Constructed an invalid lambda grid."
        )

    return (
        lambda_grid,
        alternative_grid,
    )


def compute_savi_betting_factors(
    error_t: int | bool,
    lambda_grid: ArrayLike,
    target_miscoverage: float,
) -> np.ndarray:
    """
    Calculate one-step SAVI betting factors.
    """

    p0 = validate_probability(
        target_miscoverage,
        name="target_miscoverage",
    )

    if error_t not in (
        0,
        1,
        False,
        True,
    ):
        raise ValueError(
            "error_t must be "
            "0/1 or False/True."
        )

    error_t = int(
        error_t
    )

    lambda_grid = (
        as_1d_float_array(
            lambda_grid,
            name="lambda_grid",
        )
    )

    if np.any(
        lambda_grid < 0
    ):
        raise ValueError(
            "lambda_grid must contain "
            "nonnegative values."
        )

    if np.any(
        lambda_grid >= 1 / p0
    ):
        raise ValueError(
            "Every lambda must be "
            "strictly smaller than "
            "1 / target_miscoverage."
        )

    factors = (
        1
        + lambda_grid
        * (
            error_t
            - p0
        )
    )

    if (
        np.any(factors <= 0)
        or not np.all(
            np.isfinite(factors)
        )
    ):
        raise FloatingPointError(
            "Invalid betting factor. "
            "Check lambda_grid and "
            "target_miscoverage."
        )

    return factors


def _normalize_mixture_weights(
    mixture_weights: ArrayLike | None,
    size: int,
) -> np.ndarray:
    """
    Validate and normalize mixture weights.
    """

    if size < 1:
        raise ValueError(
            "Mixture must contain "
            "at least one component."
        )

    if mixture_weights is None:

        return np.full(
            size,
            1 / size,
            dtype=float,
        )

    weights = as_1d_float_array(
        mixture_weights,
        name="mixture_weights",
    )

    if weights.size != size:
        raise ValueError(
            f"mixture_weights must have "
            f"length {size}; "
            f"got {weights.size}."
        )

    if np.any(
        weights < 0
    ):
        raise ValueError(
            "mixture_weights must "
            "be nonnegative."
        )

    total = float(
        weights.sum()
    )

    if (
        not np.isfinite(total)
        or total <= 0
    ):
        raise ValueError(
            "mixture_weights must "
            "have a positive finite sum."
        )

    return weights / total


def compute_log_mixture_e_value(
    log_wealths: ArrayLike,
    mixture_weights: ArrayLike | None = None,
) -> float:
    """
    Calculate a weighted mixture log e-value.

    Uses the log-sum-exp trick to prevent numerical overflow.
    """

    log_wealths = (
        as_1d_float_array(
            log_wealths,
            name="log_wealths",
            require_finite=False,
        )
    )

    if (
        np.any(
            np.isnan(log_wealths)
        )
        or np.any(
            np.isposinf(log_wealths)
        )
    ):
        raise ValueError(
            "log_wealths may contain "
            "finite values or -inf, "
            "but not NaN or +inf."
        )

    weights = (
        _normalize_mixture_weights(
            mixture_weights,
            log_wealths.size,
        )
    )

    # Zero mixture weights are allowed.
    positive = weights > 0

    log_wealths = (
        log_wealths[positive]
    )

    weights = (
        weights[positive]
    )

    with np.errstate(
        divide="ignore"
    ):
        log_terms = (
            log_wealths
            + np.log(weights)
        )

    max_term = float(
        np.max(log_terms)
    )

    if np.isneginf(
        max_term
    ):
        return float("-inf")

    return float(
        max_term
        + np.log(
            np.sum(
                np.exp(
                    log_terms
                    - max_term
                )
            )
        )
    )


def safe_exponentiate(
    log_value: float,
) -> float:
    """
    Convert a log e-value to raw scale without overflow.
    """

    value = float(
        log_value
    )

    if np.isnan(value):
        raise ValueError(
            "log_value must not be NaN."
        )

    if np.isneginf(value):
        return 0.0

    if (
        np.isposinf(value)
        or value
        > np.log(
            np.finfo(float).max
        )
    ):
        return float("inf")

    return float(
        np.exp(value)
    )


def savi_undercoverage_monitor(
    covered: ArrayLike,
    *,
    target_miscoverage: float = 0.10,
    alpha_test: float = 0.05,
    lambda_grid: ArrayLike | None = None,
    mixture_weights: ArrayLike | None = None,
    grid_size: int = 50,
    alternative_min: float | None = None,
    alternative_max: float | None = None,
    stop_on_reject: bool = False,
    time_index: Sequence[object] | None = None,
) -> pd.DataFrame:
    """
    Run a one-sided mixture e-process for interval undercoverage.

    Formal null
    -----------
    The formal anytime-valid interpretation requires:

        P(error_t = 1 | information before time t)
            <= target_miscoverage

    This is stronger than merely requiring the final empirical
    miscoverage rate to be below the target.

    Parameters
    ----------
    covered:
        Sequential coverage indicators.

        True  = interval covered
        False = interval missed

    target_miscoverage:
        Null upper bound on conditional miss probability.

    alpha_test:
        Anytime-valid false-alarm level.

    lambda_grid:
        Optional researcher-supplied fixed lambda values.

    mixture_weights:
        Optional fixed mixture weights.

    grid_size:
        Number of betting strategies when the lambda grid
        is generated automatically.

    alternative_min, alternative_max:
        Range of alternative miss probabilities used to
        construct lambda values.

    stop_on_reject:
        If True, terminate as soon as the e-process crosses
        its threshold.

    time_index:
        Optional dates/timestamps/labels.

    Returns
    -------
    pandas.DataFrame
        Full sequential e-process path.
    """

    p0 = validate_probability(
        target_miscoverage,
        name="target_miscoverage",
    )

    alpha_test = (
        validate_probability(
            alpha_test,
            name="alpha_test",
        )
    )

    covered = (
        as_1d_bool_array(
            covered,
            name="covered",
        )
    )

    n = covered.size

    if not isinstance(
        stop_on_reject,
        (bool, np.bool_),
    ):
        raise TypeError(
            "stop_on_reject must be "
            "True or False."
        )

    if time_index is not None:

        if len(time_index) != n:
            raise ValueError(
                f"time_index must have "
                f"length {n}; "
                f"got {len(time_index)}."
            )

        time_values = list(
            time_index
        )

    else:
        time_values = list(
            range(1, n + 1)
        )

    if lambda_grid is None:

        lambda_grid, alternative_grid = (
            make_lambda_grid(
                p0,
                grid_size=grid_size,
                alternative_min=alternative_min,
                alternative_max=alternative_max,
            )
        )

    else:

        lambda_grid = (
            as_1d_float_array(
                lambda_grid,
                name="lambda_grid",
            )
        )

        if np.any(
            lambda_grid < 0
        ):
            raise ValueError(
                "lambda_grid must "
                "be nonnegative."
            )

        if np.any(
            lambda_grid
            >= 1 / p0
        ):
            raise ValueError(
                "Every lambda must be "
                "strictly smaller than "
                "1 / target_miscoverage."
            )

        alternative_grid = (
            p0
            + lambda_grid
            * p0
            * (1 - p0)
        )

        if (
            np.any(
                alternative_grid < p0
            )
            or np.any(
                alternative_grid >= 1
            )
        ):
            raise ValueError(
                "lambda_grid implies "
                "invalid alternative "
                "miss probabilities."
            )

    weights = (
        _normalize_mixture_weights(
            mixture_weights,
            lambda_grid.size,
        )
    )

    if np.all(
        lambda_grid == 0
    ):
        warnings.warn(
            "All lambda values are zero. "
            "The e-process will remain 1.",
            RuntimeWarning,
        )

    errors = (
        1
        - covered.astype(int)
    )

    log_wealths = np.zeros(
        lambda_grid.size,
        dtype=float,
    )

    threshold = (
        1 / alpha_test
    )

    log_threshold = float(
        np.log(threshold)
    )

    rejected_once = False

    cumulative_errors = 0

    records = []

    for i, error_t in enumerate(
        errors
    ):

        factors = (
            compute_savi_betting_factors(
                error_t,
                lambda_grid,
                p0,
            )
        )

        log_wealths += np.log(
            factors
        )

        log_e_value = (
            compute_log_mixture_e_value(
                log_wealths,
                weights,
            )
        )

        e_value = (
            safe_exponentiate(
                log_e_value
            )
        )

        crossed_now = bool(
            log_e_value
            >= log_threshold
        )

        rejected_once = (
            rejected_once
            or crossed_now
        )

        cumulative_errors += int(
            error_t
        )

        records.append({
            "time": time_values[i],
            "step": i + 1,
            "covered": bool(
                covered[i]
            ),
            "error": int(
                error_t
            ),
            "cumulative_miscoverage":
                cumulative_errors
                / (i + 1),
            "e_value": e_value,
            "log_e_value":
                log_e_value,
            "crossed_threshold":
                crossed_now,
            "rejected":
                rejected_once,
            "threshold":
                threshold,
            "log_threshold":
                log_threshold,
        })

        if (
            rejected_once
            and stop_on_reject
        ):
            break

    results = (
        pd.DataFrame.from_records(
            records
        )
    )

    results.attrs.update({
        "method":
            "bernoulli_mixture_undercoverage_e_process",
        "target_miscoverage":
            p0,
        "alpha_test":
            alpha_test,
        "lambda_grid":
            lambda_grid.tolist(),
        "alternative_miscoverage_grid":
            alternative_grid.tolist(),
        "mixture_weights":
            weights.tolist(),
        "stop_on_reject":
            bool(stop_on_reject),
    })

    return results