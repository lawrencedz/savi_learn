from __future__ import annotations

import warnings
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._validation import (
    as_1d_float_array,
    validate_positive_int,
    validate_positive_real,
    validate_probability,
    validate_same_length,
)


UnattainablePolicy = Literal[
    "raise",
    "infinite",
    "max",
]


def absolute_residual_scores(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> np.ndarray:
    """
    Calculate absolute residual nonconformity scores.

    score_i = |y_i - yhat_i|
    """

    y_true = as_1d_float_array(
        y_true,
        name="y_true",
    )

    y_pred = as_1d_float_array(
        y_pred,
        name="y_pred",
    )

    validate_same_length(
        y_true=y_true,
        y_pred=y_pred,
    )

    return np.abs(y_true - y_pred)


def finite_sample_conformal_quantile(
    scores: ArrayLike,
    alpha: float,
    *,
    on_unattainable: UnattainablePolicy = "raise",
) -> float:
    """
    Calculate the finite-sample split-conformal quantile.

    The order-statistic rank is:

        ceil((n + 1) * (1 - alpha))

    Parameters
    ----------
    scores:
        Calibration nonconformity scores.

    alpha:
        Target miscoverage rate.

        alpha = 0.10 corresponds to 90% target coverage.

    on_unattainable:
        Controls what happens when the requested coverage cannot be
        achieved with the available number of calibration observations.

        "raise":
            Raise an error.

        "infinite":
            Return infinity, creating a conservative infinite interval.

        "max":
            Use the largest calibration score and issue a warning.

    Returns
    -------
    float
        The conformal quantile.
    """

    scores = as_1d_float_array(
        scores,
        name="scores",
        require_nonnegative=True,
    )

    alpha = validate_probability(
        alpha,
        name="alpha",
    )

    if on_unattainable not in {
        "raise",
        "infinite",
        "max",
    }:
        raise ValueError(
            "on_unattainable must be one of "
            "{'raise', 'infinite', 'max'}."
        )

    n = scores.size

    rank = int(
        np.ceil(
            (n + 1) * (1 - alpha)
        )
    )

    # If rank > n, the requested coverage is too high
    # for the calibration sample size.
    if rank > n:

        message = (
            f"Requested coverage {1-alpha:.6g} cannot be "
            f"achieved with only {n} calibration scores "
            f"using a finite order statistic. "
            f"Required rank={rank}."
        )

        if on_unattainable == "raise":
            raise ValueError(message)

        if on_unattainable == "infinite":
            return float("inf")

        warnings.warn(
            message
            + " Using the maximum observed score instead.",
            RuntimeWarning,
        )

        rank = n

    rank = max(rank, 1)

    quantile = np.partition(
        scores,
        rank - 1,
    )[rank - 1]

    return float(quantile)


def fixed_conformal_interval(
    y_pred: ArrayLike,
    calibration_scores: ArrayLike,
    *,
    alpha: float = 0.10,
    on_unattainable: UnattainablePolicy = "raise",
) -> pd.DataFrame:
    """
    Construct symmetric fixed split-conformal intervals.

    Returns
    -------
    pandas.DataFrame
        Columns:
            y_pred
            lower
            upper
            q
            width
    """

    y_pred = as_1d_float_array(
        y_pred,
        name="y_pred",
    )

    q = finite_sample_conformal_quantile(
        calibration_scores,
        alpha,
        on_unattainable=on_unattainable,
    )

    lower = y_pred - q
    upper = y_pred + q

    return pd.DataFrame({
        "y_pred": y_pred,
        "lower": lower,
        "upper": upper,
        "q": np.full(
            y_pred.size,
            q,
            dtype=float,
        ),
        "width": upper - lower,
    })


def run_adaptive_conformal(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    initial_scores: ArrayLike,
    *,
    alpha: float = 0.10,
    gamma: float = 0.005,
    initial_alpha: float | None = None,
    window: int | None = None,
    alpha_min: float = 0.001,
    alpha_max: float = 0.999,
    update_scores: bool = True,
    on_unattainable: UnattainablePolicy = "infinite",
    time_index: Sequence[object] | None = None,
) -> pd.DataFrame:
    """
    Run practical clipped Adaptive Conformal Inference.

    This implementation uses absolute residual scores and symmetric
    prediction intervals.

    The update is:

        alpha_(t+1)
        =
        alpha_t
        + gamma * (alpha - error_t)

    where:

        error_t = 1  -> interval missed
        error_t = 0  -> interval covered

    Parameters
    ----------
    y_true:
        Sequential realized outcomes.

    y_pred:
        Sequential point predictions.

    initial_scores:
        Calibration absolute residual scores.

    alpha:
        Long-run target miscoverage level.

    gamma:
        ACI learning rate.

    initial_alpha:
        Optional starting alpha_t.
        Defaults to alpha.

    window:
        Number of most recent residual scores to use.
        None uses all available scores.

    alpha_min, alpha_max:
        Practical clipping bounds.

    update_scores:
        If True, add each newly observed absolute residual
        to the future calibration pool.

    on_unattainable:
        Behavior when the conformal rank is unavailable.

    time_index:
        Optional timestamps, dates, or researcher-defined labels
        corresponding to each test observation.

    Returns
    -------
    pandas.DataFrame
        Full sequential ACI path.
    """

    y_true = as_1d_float_array(
        y_true,
        name="y_true",
    )

    y_pred = as_1d_float_array(
        y_pred,
        name="y_pred",
    )

    initial_scores = as_1d_float_array(
        initial_scores,
        name="initial_scores",
        require_nonnegative=True,
    )

    n = validate_same_length(
        y_true=y_true,
        y_pred=y_pred,
    )

    alpha = validate_probability(
        alpha,
        name="alpha",
    )

    gamma = validate_positive_real(
        gamma,
        name="gamma",
    )

    alpha_min = validate_probability(
        alpha_min,
        name="alpha_min",
    )

    alpha_max = validate_probability(
        alpha_max,
        name="alpha_max",
    )

    if alpha_min >= alpha_max:
        raise ValueError(
            "Require alpha_min < alpha_max."
        )

    if not alpha_min <= alpha <= alpha_max:
        raise ValueError(
            "alpha must lie inside "
            "[alpha_min, alpha_max]."
        )

    window = validate_positive_int(
        window,
        name="window",
        allow_none=True,
    )

    if initial_alpha is None:
        alpha_t = alpha

    else:
        alpha_t = validate_probability(
            initial_alpha,
            name="initial_alpha",
        )

        if not alpha_min <= alpha_t <= alpha_max:
            raise ValueError(
                "initial_alpha must lie inside "
                "[alpha_min, alpha_max]."
            )

    if not isinstance(
        update_scores,
        (bool, np.bool_),
    ):
        raise TypeError(
            "update_scores must be True or False."
        )

    if time_index is not None:

        if len(time_index) != n:
            raise ValueError(
                f"time_index must have length {n}; "
                f"got {len(time_index)}."
            )

        time_values = list(time_index)

    else:
        time_values = list(
            range(1, n + 1)
        )

    scores = initial_scores.tolist()

    records = []

    for t in range(n):

        # Only use information available before observing y_true[t].
        current_scores = np.asarray(
            scores
            if window is None
            else scores[-window:],
            dtype=float,
        )

        if current_scores.size == 0:
            raise RuntimeError(
                "No calibration scores are available."
            )

        alpha_used = float(alpha_t)

        q_t = finite_sample_conformal_quantile(
            current_scores,
            alpha_used,
            on_unattainable=on_unattainable,
        )

        lower_t = float(
            y_pred[t] - q_t
        )

        upper_t = float(
            y_pred[t] + q_t
        )

        covered_t = bool(
            lower_t
            <= y_true[t]
            <= upper_t
        )

        error_t = int(
            not covered_t
        )

        alpha_next = float(
            np.clip(
                alpha_used
                + gamma
                * (alpha - error_t),
                alpha_min,
                alpha_max,
            )
        )

        new_score = float(
            abs(
                y_true[t]
                - y_pred[t]
            )
        )

        # Add the new observation only AFTER evaluating
        # the current interval.
        if update_scores:
            scores.append(
                new_score
            )

        records.append({
            "time": time_values[t],
            "step": t + 1,
            "y_true": float(y_true[t]),
            "y_pred": float(y_pred[t]),
            "lower": lower_t,
            "upper": upper_t,
            "alpha_t": alpha_used,
            "alpha_next": alpha_next,
            "q_t": float(q_t),
            "score": new_score,
            "error": error_t,
            "covered": covered_t,
            "width": upper_t - lower_t,
            "calibration_size": int(
                current_scores.size
            ),
        })

        alpha_t = alpha_next

    results = pd.DataFrame.from_records(
        records
    )

    results[
        "cumulative_coverage"
    ] = (
        results["covered"]
        .expanding()
        .mean()
    )

    results[
        "cumulative_miscoverage"
    ] = (
        results["error"]
        .expanding()
        .mean()
    )

    results.attrs.update({
        "method": "clipped_aci_absolute_residual",
        "target_alpha": alpha,
        "target_coverage": 1 - alpha,
        "gamma": gamma,
        "window": window,
        "alpha_min": alpha_min,
        "alpha_max": alpha_max,
        "update_scores": bool(
            update_scores
        ),
        "on_unattainable": on_unattainable,
    })

    return results