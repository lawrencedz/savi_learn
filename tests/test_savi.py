import numpy as np
import pytest

from savi_learn import (
    make_lambda_grid,
    compute_savi_betting_factors,
    compute_log_mixture_e_value,
    safe_exponentiate,
    savi_undercoverage_monitor,
)


# ============================================================
# Lambda construction
# ============================================================


def test_lambda_grid_has_correct_size():
    lambdas, alternatives = make_lambda_grid(
        target_miscoverage=0.10,
        grid_size=25,
    )

    assert len(lambdas) == 25
    assert len(alternatives) == 25


def test_lambda_grid_represents_undercoverage_alternatives():
    p0 = 0.10

    lambdas, alternatives = make_lambda_grid(
        target_miscoverage=p0,
        grid_size=25,
    )

    assert np.all(alternatives > p0)
    assert np.all(lambdas > 0)


def test_lambda_grid_stays_inside_valid_boundary():
    p0 = 0.10

    lambdas, _ = make_lambda_grid(
        target_miscoverage=p0,
    )

    assert np.all(
        lambdas < 1 / p0
    )


# ============================================================
# Betting factors
# ============================================================


def test_miss_increases_betting_factor():
    lambdas = np.array([
        0.5,
        1.0,
        2.0,
    ])

    factors = compute_savi_betting_factors(
        error_t=1,
        lambda_grid=lambdas,
        target_miscoverage=0.10,
    )

    assert np.all(
        factors > 1
    )


def test_coverage_decreases_betting_factor():
    lambdas = np.array([
        0.5,
        1.0,
        2.0,
    ])

    factors = compute_savi_betting_factors(
        error_t=0,
        lambda_grid=lambdas,
        target_miscoverage=0.10,
    )

    assert np.all(
        factors < 1
    )


def test_invalid_lambda_raises_error():
    p0 = 0.10

    invalid_lambdas = np.array([
        1.0,
        10.0,
    ])

    with pytest.raises(ValueError):
        compute_savi_betting_factors(
            error_t=1,
            lambda_grid=invalid_lambdas,
            target_miscoverage=p0,
        )


# ============================================================
# Log e-value calculations
# ============================================================


def test_neutral_log_wealth_produces_e_value_one():
    log_wealths = np.zeros(5)

    log_e = compute_log_mixture_e_value(
        log_wealths
    )

    raw_e = safe_exponentiate(
        log_e
    )

    assert raw_e == pytest.approx(1.0)


def test_safe_exponentiate_handles_large_values():
    value = safe_exponentiate(
        10000
    )

    assert np.isinf(value)


# ============================================================
# SAVI monitor
# ============================================================


def test_savi_returns_one_row_per_observation():
    covered = [
        True,
        True,
        False,
        True,
        True,
    ]

    results = savi_undercoverage_monitor(
        covered,
        target_miscoverage=0.10,
        alpha_test=0.05,
    )

    assert len(results) == len(covered)


def test_savi_thresholds_are_consistent():
    results = savi_undercoverage_monitor(
        covered=[True, True, True],
        alpha_test=0.05,
    )

    raw_threshold = (
        results["threshold"].iloc[0]
    )

    log_threshold = (
        results["log_threshold"].iloc[0]
    )

    assert raw_threshold == pytest.approx(
        20.0
    )

    assert log_threshold == pytest.approx(
        np.log(20.0)
    )


def test_repeated_misses_eventually_trigger_savi():
    covered = np.zeros(
        100,
        dtype=bool,
    )

    results = savi_undercoverage_monitor(
        covered,
        target_miscoverage=0.10,
        alpha_test=0.05,
    )

    assert results["rejected"].iloc[-1]


def test_rejection_is_persistent():
    covered = np.concatenate([
        np.zeros(30, dtype=bool),
        np.ones(100, dtype=bool),
    ])

    results = savi_undercoverage_monitor(
        covered,
        target_miscoverage=0.10,
        alpha_test=0.05,
    )

    rejected = (
        results["rejected"]
        .to_numpy()
    )

    assert rejected.any()

    first_rejection = np.argmax(
        rejected
    )

    assert rejected[
        first_rejection:
    ].all()


def test_all_coverage_does_not_flag_undercoverage():
    covered = np.ones(
        100,
        dtype=bool,
    )

    results = savi_undercoverage_monitor(
        covered,
        target_miscoverage=0.10,
        alpha_test=0.05,
    )

    assert not results[
        "rejected"
    ].iloc[-1]


def test_invalid_coverage_indicator_raises():
    covered = [
        True,
        False,
        "maybe",
    ]

    with pytest.raises(
        (TypeError, ValueError)
    ):
        savi_undercoverage_monitor(
            covered
        )


def test_stop_on_reject_actually_stops():
    covered = np.zeros(
        500,
        dtype=bool,
    )

    full_results = (
        savi_undercoverage_monitor(
            covered,
            stop_on_reject=False,
        )
    )

    stopped_results = (
        savi_undercoverage_monitor(
            covered,
            stop_on_reject=True,
        )
    )

    assert (
        len(stopped_results)
        <
        len(full_results)
    )

    assert stopped_results[
        "rejected"
    ].iloc[-1]