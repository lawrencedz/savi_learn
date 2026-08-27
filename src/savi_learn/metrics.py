from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._validation import (
    as_1d_bool_array,
    as_1d_float_array,
    validate_positive_int,
    validate_probability,
    validate_same_length,
)


def coverage_rate(
    covered: ArrayLike,
) -> float:
    """
    Calculate empirical coverage.
    """

    covered = (
        as_1d_bool_array(
            covered,
            name="covered",
        )
    )

    return float(
        covered.mean()
    )


def interval_widths(
    lower: ArrayLike,
    upper: ArrayLike,
) -> np.ndarray:
    """
    Calculate individual interval widths.
    """

    lower = as_1d_float_array(
        lower,
        name="lower",
    )

    upper = as_1d_float_array(
        upper,
        name="upper",
    )

    validate_same_length(
        lower=lower,
        upper=upper,
    )

    if np.any(
        lower > upper
    ):

        bad_positions = (
            np.flatnonzero(
                lower > upper
            )[:5]
            .tolist()
        )

        raise ValueError(
            "lower exceeds upper at "
            f"positions {bad_positions}."
        )

    return upper - lower


def average_interval_width(
    lower: ArrayLike,
    upper: ArrayLike,
) -> float:
    """
    Calculate average interval width.
    """

    return float(
        interval_widths(
            lower,
            upper,
        ).mean()
    )


def rolling_coverage(
    covered: ArrayLike,
    *,
    window: int,
) -> pd.Series:
    """
    Calculate rolling empirical coverage.
    """

    covered = (
        as_1d_bool_array(
            covered,
            name="covered",
        )
    )

    window = (
        validate_positive_int(
            window,
            name="window",
        )
    )

    return (
        pd.Series(
            covered,
            dtype=float,
        )
        .rolling(
            window=window,
            min_periods=window,
        )
        .mean()
    )


def interval_score(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    alpha: float = 0.10,
) -> np.ndarray:
    """
    Calculate the central prediction interval score.

    Lower scores are better.

    The metric rewards narrow intervals while penalizing
    intervals that fail to cover the true value.
    """

    y_true = (
        as_1d_float_array(
            y_true,
            name="y_true",
        )
    )

    lower = (
        as_1d_float_array(
            lower,
            name="lower",
        )
    )

    upper = (
        as_1d_float_array(
            upper,
            name="upper",
        )
    )

    validate_same_length(
        y_true=y_true,
        lower=lower,
        upper=upper,
    )

    widths = interval_widths(
        lower,
        upper,
    )

    alpha = validate_probability(
        alpha,
        name="alpha",
    )

    below = y_true < lower
    above = y_true > upper

    penalty_below = (
        (2 / alpha)
        * (lower - y_true)
        * below
    )

    penalty_above = (
        (2 / alpha)
        * (y_true - upper)
        * above
    )

    return (
        widths
        + penalty_below
        + penalty_above
    )


def summarize_method(
    name: str,
    *,
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    target_coverage: float = 0.90,
    savi_results: pd.DataFrame | None = None,
) -> dict[str, object]:
    """
    Summarize interval calibration and efficiency.

    Optionally includes SAVI monitoring results.
    """

    if (
        not isinstance(name, str)
        or not name.strip()
    ):
        raise ValueError(
            "name must be a non-empty string."
        )

    target_coverage = (
        validate_probability(
            target_coverage,
            name="target_coverage",
        )
    )

    alpha = (
        1 - target_coverage
    )

    y_true = (
        as_1d_float_array(
            y_true,
            name="y_true",
        )
    )

    lower = (
        as_1d_float_array(
            lower,
            name="lower",
        )
    )

    upper = (
        as_1d_float_array(
            upper,
            name="upper",
        )
    )

    validate_same_length(
        y_true=y_true,
        lower=lower,
        upper=upper,
    )

    widths = interval_widths(
        lower,
        upper,
    )

    covered = (
        (y_true >= lower)
        & (y_true <= upper)
    )

    scores = interval_score(
        y_true,
        lower,
        upper,
        alpha=alpha,
    )

    output = {
        "Method":
            name,

        "Target Coverage":
            target_coverage,

        "Empirical Coverage":
            float(
                covered.mean()
            ),

        "Empirical Miscoverage":
            float(
                1
                - covered.mean()
            ),

        "Average Width":
            float(
                widths.mean()
            ),

        "Median Width":
            float(
                np.median(widths)
            ),

        "Mean Interval Score":
            float(
                scores.mean()
            ),
    }

    if savi_results is not None:

        required_columns = {
            "rejected",
            "time",
            "log_e_value",
            "log_threshold",
        }

        missing = (
            required_columns
            - set(
                savi_results.columns
            )
        )

        if missing:
            raise ValueError(
                "savi_results is missing "
                f"columns: {sorted(missing)}"
            )

        if savi_results.empty:
            raise ValueError(
                "savi_results must not be empty."
            )

        ever_rejected = bool(
            savi_results[
                "rejected"
            ].iloc[-1]
        )

        if ever_rejected:

            first_flag = (
                savi_results.loc[
                    savi_results[
                        "rejected"
                    ],
                    "time",
                ]
                .iloc[0]
            )

        else:
            first_flag = None

        output.update({
            "Final SAVI Log E-value":
                float(
                    savi_results[
                        "log_e_value"
                    ].iloc[-1]
                ),

            "Maximum SAVI Log E-value":
                float(
                    savi_results[
                        "log_e_value"
                    ].max()
                ),

            "SAVI Log Threshold":
                float(
                    savi_results[
                        "log_threshold"
                    ].iloc[0]
                ),

            "SAVI Flagged Undercoverage":
                ever_rejected,

            "First SAVI Flag Time":
                first_flag,
        })

    return output


def comparison_table(
    *summaries: Mapping[str, object],
) -> pd.DataFrame:
    """
    Combine multiple method summaries.
    """

    if not summaries:
        raise ValueError(
            "Provide at least one summary."
        )

    return pd.DataFrame(
        [
            dict(summary)
            for summary
            in summaries
        ]
    )