from __future__ import annotations

from numbers import Integral
from typing import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ._validation import (
    as_1d_float_array,
    validate_positive_int,
    validate_probability,
)

from .savi import (
    make_lambda_grid,
)


def _rng_from_state(
    random_state:
        int
        | np.random.Generator
        | None,
) -> np.random.Generator:
    """
    Convert random_state into a NumPy Generator.
    """

    if isinstance(
        random_state,
        np.random.Generator,
    ):
        return random_state

    if (
        random_state is not None
        and (
            not isinstance(
                random_state,
                Integral,
            )
            or isinstance(
                random_state,
                bool,
            )
        )
    ):
        raise TypeError(
            "random_state must be None, "
            "an integer, or "
            "np.random.Generator."
        )

    return np.random.default_rng(
        None
        if random_state is None
        else int(random_state)
    )


def simulate_savi_operating_characteristics(
    miss_probability: float,
    *,
    target_miscoverage: float = 0.10,
    alpha_test: float = 0.05,
    n_simulations: int = 1000,
    horizon: int = 500,
    grid_size: int = 50,
    lambda_grid: ArrayLike | None = None,
    mixture_weights: ArrayLike | None = None,
    alternative_min: float | None = None,
    alternative_max: float | None = None,
    random_state:
        int
        | np.random.Generator
        | None = 42,
) -> dict[str, float]:
    """
    Estimate finite-horizon SAVI behavior under iid Bernoulli misses.

    Important
    ---------
    This is an implementation and operating-characteristic simulation.

    It does NOT replace the theoretical anytime-valid guarantee and
    does NOT model dependence or distribution shift.
    """

    miss_probability = (
        validate_probability(
            miss_probability,
            name="miss_probability",
            allow_endpoints=True,
        )
    )

    target_miscoverage = (
        validate_probability(
            target_miscoverage,
            name="target_miscoverage",
        )
    )

    alpha_test = (
        validate_probability(
            alpha_test,
            name="alpha_test",
        )
    )

    n_simulations = (
        validate_positive_int(
            n_simulations,
            name="n_simulations",
        )
    )

    horizon = (
        validate_positive_int(
            horizon,
            name="horizon",
        )
    )

    grid_size = (
        validate_positive_int(
            grid_size,
            name="grid_size",
        )
    )

    rng = _rng_from_state(
        random_state
    )

    if lambda_grid is None:

        lambda_grid, _ = (
            make_lambda_grid(
                target_miscoverage,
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

        if (
            np.any(
                lambda_grid < 0
            )
            or np.any(
                lambda_grid
                >= 1
                / target_miscoverage
            )
        ):
            raise ValueError(
                "lambda_grid must satisfy "
                "0 <= lambda "
                "< 1 / target_miscoverage."
            )

    if mixture_weights is None:

        weights = np.full(
            lambda_grid.size,
            1 / lambda_grid.size,
        )

    else:

        weights = (
            as_1d_float_array(
                mixture_weights,
                name="mixture_weights",
            )
        )

        if (
            weights.size
            != lambda_grid.size
        ):
            raise ValueError(
                "mixture_weights must match "
                "lambda_grid length."
            )

        if (
            np.any(weights < 0)
            or weights.sum() <= 0
        ):
            raise ValueError(
                "mixture_weights must be "
                "nonnegative with positive sum."
            )

        weights = (
            weights
            / weights.sum()
        )

    # Ignore zero-weight components.
    positive = (
        weights > 0
    )

    lambda_grid = (
        lambda_grid[positive]
    )

    weights = (
        weights[positive]
    )

    log_weights = np.log(
        weights
    )

    errors = rng.binomial(
        n=1,
        p=miss_probability,
        size=(
            n_simulations,
            horizon,
        ),
    )

    log_wealths = np.zeros(
        (
            n_simulations,
            lambda_grid.size,
        )
    )

    rejected = np.zeros(
        n_simulations,
        dtype=bool,
    )

    first_flag = np.full(
        n_simulations,
        np.nan,
    )

    log_threshold = np.log(
        1 / alpha_test
    )

    for t in range(
        horizon
    ):

        factors = (
            1
            + lambda_grid[
                None, :
            ]
            * (
                errors[
                    :, t, None
                ]
                - target_miscoverage
            )
        )

        if np.any(
            factors <= 0
        ):
            raise FloatingPointError(
                "Invalid betting factor "
                "during simulation."
            )

        log_wealths += np.log(
            factors
        )

        log_terms = (
            log_wealths
            + log_weights[
                None, :
            ]
        )

        row_max = np.max(
            log_terms,
            axis=1,
        )

        log_e_values = (
            row_max
            + np.log(
                np.sum(
                    np.exp(
                        log_terms
                        - row_max[:, None]
                    ),
                    axis=1,
                )
            )
        )

        newly_rejected = (
            (~rejected)
            & (
                log_e_values
                >= log_threshold
            )
        )

        first_flag[
            newly_rejected
        ] = (
            t + 1
        )

        rejected |= (
            newly_rejected
        )

    flag_times = (
        first_flag[
            rejected
        ]
    )

    return {
        "True Miss Probability":
            float(
                miss_probability
            ),

        "Target Miss Probability":
            float(
                target_miscoverage
            ),

        "SAVI Test Level":
            float(
                alpha_test
            ),

        "Number of Simulations":
            float(
                n_simulations
            ),

        "Horizon":
            float(
                horizon
            ),

        "Ever-Flag Rate":
            float(
                rejected.mean()
            ),

        "Mean First Flag Time":
            (
                float(
                    np.mean(
                        flag_times
                    )
                )
                if flag_times.size
                else np.nan
            ),

        "Median First Flag Time":
            (
                float(
                    np.median(
                        flag_times
                    )
                )
                if flag_times.size
                else np.nan
            ),
    }


def simulate_savi_grid(
    miss_probabilities: Sequence[float],
    **kwargs,
) -> pd.DataFrame:
    """
    Run the Bernoulli simulation over several true miss rates.
    """

    probabilities = list(
        miss_probabilities
    )

    if not probabilities:
        raise ValueError(
            "miss_probabilities "
            "must not be empty."
        )

    results = [
        simulate_savi_operating_characteristics(
            probability,
            **kwargs,
        )
        for probability
        in probabilities
    ]

    return pd.DataFrame(
        results
    )