import numpy as np
import pytest

from savi_learn import (
    absolute_residual_scores,
    finite_sample_conformal_quantile,
    fixed_conformal_interval,
    run_adaptive_conformal,
)


# ============================================================
# Absolute residual scores
# ============================================================


def test_absolute_residual_scores():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [0.8, 2.1, 2.7]

    scores = absolute_residual_scores(y_true, y_pred)

    expected = np.array([0.2, 0.1, 0.3])

    np.testing.assert_allclose(scores, expected)


def test_absolute_residual_scores_reject_mismatched_lengths():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0]

    with pytest.raises(ValueError):
        absolute_residual_scores(y_true, y_pred)


def test_absolute_residual_scores_reject_nan():
    y_true = [1.0, np.nan, 3.0]
    y_pred = [1.0, 2.0, 3.0]

    with pytest.raises(ValueError):
        absolute_residual_scores(y_true, y_pred)


# ============================================================
# Finite-sample conformal quantile
# ============================================================


def test_finite_sample_quantile_uses_correct_rank():
    scores = np.array([
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
    ])

    # n = 5
    # alpha = 0.20
    #
    # rank = ceil((5 + 1) * 0.80)
    #      = ceil(4.8)
    #      = 5
    #
    # So the selected score should be 0.5.

    q = finite_sample_conformal_quantile(
        scores,
        alpha=0.20,
    )

    assert q == pytest.approx(0.5)


def test_finite_sample_quantile_rejects_negative_scores():
    scores = [0.1, -0.2, 0.3]

    with pytest.raises(ValueError):
        finite_sample_conformal_quantile(
            scores,
            alpha=0.10,
        )


def test_finite_sample_quantile_rejects_invalid_alpha():
    scores = [0.1, 0.2, 0.3]

    with pytest.raises(ValueError):
        finite_sample_conformal_quantile(
            scores,
            alpha=1.5,
        )


def test_unattainable_coverage_can_raise():
    # With only two calibration scores, extremely high requested
    # coverage may require an order statistic that does not exist.

    scores = [0.1, 0.2]

    with pytest.raises(ValueError):
        finite_sample_conformal_quantile(
            scores,
            alpha=0.01,
            on_unattainable="raise",
        )


def test_unattainable_coverage_can_return_infinity():
    scores = [0.1, 0.2]

    q = finite_sample_conformal_quantile(
        scores,
        alpha=0.01,
        on_unattainable="infinite",
    )

    assert np.isinf(q)


# ============================================================
# Fixed conformal intervals
# ============================================================


def test_fixed_conformal_interval_has_valid_bounds():
    predictions = np.array([
        1.0,
        2.0,
        3.0,
    ])

    calibration_scores = np.linspace(
        0.1,
        1.0,
        20,
    )

    results = fixed_conformal_interval(
        predictions,
        calibration_scores,
        alpha=0.10,
    )

    assert len(results) == len(predictions)

    assert np.all(
        results["lower"]
        <= results["upper"]
    )

    assert np.all(
        results["width"] >= 0
    )


def test_fixed_conformal_interval_is_centered_on_prediction():
    predictions = np.array([
        1.0,
        2.0,
        3.0,
    ])

    calibration_scores = np.linspace(
        0.1,
        1.0,
        20,
    )

    results = fixed_conformal_interval(
        predictions,
        calibration_scores,
        alpha=0.10,
    )

    centers = (
        results["lower"]
        + results["upper"]
    ) / 2

    np.testing.assert_allclose(
        centers,
        predictions,
    )


# ============================================================
# Adaptive Conformal Inference
# ============================================================


def test_aci_returns_one_interval_per_observation():
    y_true = np.array([
        0.1,
        0.2,
        0.3,
    ])

    y_pred = np.array([
        0.0,
        0.0,
        0.0,
    ])

    initial_scores = np.linspace(
        0.05,
        0.50,
        20,
    )

    results = run_adaptive_conformal(
        y_true,
        y_pred,
        initial_scores,
        alpha=0.10,
        gamma=0.005,
    )

    assert len(results) == len(y_true)


def test_aci_miss_decreases_alpha():
    # Calibration scores are deliberately tiny.
    # y_true = 10 guarantees the first interval will miss.

    initial_scores = np.full(
        20,
        0.1,
    )

    results = run_adaptive_conformal(
        y_true=[10.0],
        y_pred=[0.0],
        initial_scores=initial_scores,
        alpha=0.10,
        gamma=0.05,
    )

    assert results.loc[0, "error"] == 1

    assert (
        results.loc[0, "alpha_next"]
        <
        results.loc[0, "alpha_t"]
    )


def test_aci_coverage_increases_alpha():
    initial_scores = np.full(
        20,
        1.0,
    )

    # Prediction exactly equals true value, so the interval covers.

    results = run_adaptive_conformal(
        y_true=[0.0],
        y_pred=[0.0],
        initial_scores=initial_scores,
        alpha=0.10,
        gamma=0.05,
    )

    assert results.loc[0, "error"] == 0

    assert (
        results.loc[0, "alpha_next"]
        >
        results.loc[0, "alpha_t"]
    )


def test_aci_does_not_use_current_outcome_to_form_current_interval():
    initial_scores = np.linspace(
        0.1,
        1.0,
        30,
    )

    # Same prediction and calibration history.
    # Only the current outcome changes.

    result_a = run_adaptive_conformal(
        y_true=[0.0],
        y_pred=[0.0],
        initial_scores=initial_scores,
        alpha=0.10,
        gamma=0.005,
    )

    result_b = run_adaptive_conformal(
        y_true=[100.0],
        y_pred=[0.0],
        initial_scores=initial_scores,
        alpha=0.10,
        gamma=0.005,
    )

    # q_t must be identical because y_t must not be used
    # until AFTER the interval has been constructed.

    assert (
        result_a.loc[0, "q_t"]
        ==
        pytest.approx(
            result_b.loc[0, "q_t"]
        )
    )


def test_aci_rejects_invalid_window():
    with pytest.raises(
        (TypeError, ValueError)
    ):
        run_adaptive_conformal(
            y_true=[1.0],
            y_pred=[1.0],
            initial_scores=[0.1, 0.2],
            window=0,
        )