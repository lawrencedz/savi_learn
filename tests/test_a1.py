"""A1 numerical, prediction, and existing-library integration regressions."""

import json

import numpy as np
import pytest
from scipy.special import roots_hermitenorm

import savi_learn
from savi_learn import savi as savi_module
from savi_learn.polynomial import (
    PolyFactor, evaluate_rate, fit_polynomial, global_polynomial_minimum,
    monitor_fixed_factors, optimal_poly_rate, polynomial_value, validate_polynomial,
)
from savi_learn.prediction import (
    PredictionDomainError, RateCurve, accumulated_evidence,
    predict_overscale, predict_overscale_ratio,
)


def gaussian_population_rate(lam, r=1.0, shift=0.0):
    nodes, weights = roots_hermitenorm(200)
    return np.dot(weights, np.log(polynomial_value((nodes+shift)/r, lam)))/np.sqrt(2*np.pi)


def test_manual_worked_example_global_minimum_and_budget():
    lam = [1.096, 0, -.15, .006]
    minimum, argmin, points = global_polynomial_minimum(lam)
    assert minimum == pytest.approx(.1585, abs=1e-12)
    assert abs(argmin) == pytest.approx(np.sqrt(12.5))
    assert len(points) == 3
    check = validate_polynomial(lam, 9)
    assert check["valid"]
    assert check["moment_budget"] == pytest.approx(1)
    assert gaussian_population_rate(lam, r=2) == pytest.approx(.0567, abs=5e-4)


def test_global_check_detects_negative_well_between_grid_points():
    center = 1.2345
    lam = np.array([center**4-1e-4, 0, -2*center**2, 1])/10
    coarse = np.linspace(-40, 40, 801)
    assert np.min(polynomial_value(coarse, lam)) > 0
    assert not validate_polynomial(lam, 9)["valid"]
    assert global_polynomial_minimum(lam)[0] == pytest.approx(-1e-5)


def test_global_check_detects_remote_tail_minimum():
    lam = [.1, 0, -1e-6, 1e-16]
    assert np.min(polynomial_value(np.linspace(-40, 40, 801), lam)) > 0
    check = validate_polynomial(lam, 9)
    assert not check["valid"]
    assert abs(check["argmin"]) > 40
    assert check["global_min"] < -1000


@pytest.mark.parametrize("lam", [[1, 0, 0, -1e-25], [1, 0, -1e-25, 0], [1, 1e-25, 0, 0]])
def test_negative_tails_never_hidden_by_coefficient_tolerance(lam):
    assert global_polynomial_minimum(lam)[0] == -np.inf
    assert not validate_polynomial(lam, 9)["valid"]


@pytest.mark.parametrize("lam,minimum", [([.5, 0, 0, 0], .5),
                                         ([.5, .4, .2, 0], .3),
                                         ([0, 0, 1, 0], 0)])
def test_degenerate_quadratic_and_constant_cases(lam, minimum):
    assert global_polynomial_minimum(lam)[0] == pytest.approx(minimum)
    assert validate_polynomial(lam, 9)["valid"]


def test_moment_constraint_checked_independently_of_positivity():
    check = validate_polynomial([2, 0, 0, 0], 9)
    assert check["global_min"] == 2
    assert not check["valid"]


def test_gaussian_r2_matches_independent_population_rate():
    fit = fit_polynomial(np.random.default_rng(42).normal(size=5000)/2, 9)
    assert fit.success, fit.diagnostics
    assert fit.status == "optimal"
    assert fit.diagnostics["validity"]["valid"]
    assert fit.diagnostics["validity"]["global_min"] > 0
    assert fit.diagnostics["validity"]["moment_budget"] <= 1
    assert fit.diagnostics["returned_rate_gap_upper_estimate"] < 1e-5
    assert gaussian_population_rate(fit.lam, r=2) == pytest.approx(.067, abs=.001)
    fresh = evaluate_rate(np.random.default_rng(43).normal(size=50000)/2, fit.lam)
    assert abs(fresh.mean-gaussian_population_rate(fit.lam, r=2)) <= 4*fresh.se+2e-5
    assert fresh.n == 50000


def test_sample_fit_at_truth_can_be_positive_but_population_rate_cannot():
    fit = fit_polynomial(np.random.default_rng(42).normal(size=5000), 9)
    assert fit.success, fit.diagnostics
    assert 0 <= fit.rate < .001
    assert gaussian_population_rate(fit.lam) <= 1e-8


@pytest.mark.parametrize("law,r,shift,seed", [
    ("gaussian", 1., 0., 20261112),
    ("three_point", 1.5, -.5, 20261312),
])
def test_full_run_remote_minimum_and_linesearch_regressions(law, r, shift, seed):
    rng = np.random.default_rng(seed)
    Z = (rng.normal(size=50000) if law == "gaussian" else
         rng.choice([-3., 0., 3.], size=50000, p=[1/18, 8/9, 1/18]))
    fit = fit_polynomial((Z+shift)/r, 9)
    assert fit.success, fit.diagnostics
    assert fit.diagnostics["message"] == "Optimization terminated successfully"
    assert validate_polynomial(fit.lam, 9, tolerance=0)["valid"]
    assert fit.diagnostics["returned_rate_gap_upper_estimate"] < 1e-5


def test_t5_gap_refinement_is_recorded_and_passes():
    z = np.random.default_rng(42).standard_t(5, size=5000)*np.sqrt(.6)/1.3
    fit = fit_polynomial(z, 9)
    assert fit.success, fit.diagnostics
    assert fit.diagnostics["returned_rate_gap_upper_estimate"] < 1e-5


@pytest.mark.parametrize("shift", [-.5, .5])
def test_full_t5_cases_refine_objective_even_after_global_feasibility(shift):
    Z = np.random.default_rng(20261212).standard_t(5, size=50000)*np.sqrt(.6)
    fit = fit_polynomial((Z+shift)/3, 9)
    assert fit.success, fit.diagnostics
    assert fit.diagnostics["objective_refinement_rounds"] >= 1
    assert fit.diagnostics["returned_rate_gap_upper_estimate"] < 1e-5
    assert validate_polynomial(fit.lam, 9, tolerance=0)["valid"]


def test_k3_truth_small_objective_is_optimized_without_forcing_zero():
    z = np.random.default_rng(20262412).normal(size=50000)
    fit = fit_polynomial(z, 3)
    assert fit.success, fit.diagnostics
    assert 0 < fit.rate < 1e-5
    assert fit.diagnostics["returned_rate_gap_upper_estimate"] < 1e-5
    assert any(h["objective_scale"] > 1 for h in fit.diagnostics["history"])
    assert gaussian_population_rate(fit.lam) <= 1e-8


def test_independent_sos_solver_agrees_on_empirical_problem():
    pytest.importorskip("cvxpy")
    z = np.random.default_rng(42).normal(size=2000)/2
    fast = fit_polynomial(z, 9)
    sos = fit_polynomial(z, 9, solver="cvxpy")
    assert fast.success and sos.success, (fast.diagnostics, sos.diagnostics)
    assert fast.rate == pytest.approx(sos.rate, abs=3e-6)
    assert validate_polynomial(sos.lam, 9, tolerance=0)["valid"]


@pytest.mark.parametrize("r,shift", [(1., 0.), (np.sqrt(2), 1.)])
def test_conic_crosscheck_regressions_preserve_recovered_solver_failures(r, shift):
    pytest.importorskip("cvxpy")
    z = (np.random.default_rng(20265112).normal(size=5000)+shift)/r
    fast = fit_polynomial(z, 9)
    conic = fit_polynomial(z, 9, solver="cvxpy")
    assert fast.success and conic.success, (fast.diagnostics, conic.diagnostics)
    assert conic.status == "optimal"
    assert conic.rate == pytest.approx(fast.rate, abs=2e-5)
    assert validate_polynomial(conic.lam, 9, tolerance=0)["valid"]
    attempts = conic.diagnostics["attempts"]
    assert attempts[0]["solver"] == "CLARABEL"
    assert attempts[-1]["status"] == "optimal"
    if len(attempts) > 1:
        assert attempts[0]["status"] != "optimal"
        assert attempts[-1]["solver"] == "SCS"
        assert attempts[-1]["options"]["eps"] <= 1e-7


def test_failed_solver_returns_nans_not_an_apparently_valid_fit():
    z = np.random.default_rng(1).normal(size=100)/2
    with pytest.warns(RuntimeWarning, match="A1 fit failed"):
        rate, lam = optimal_poly_rate(z, 9, max_iter=1)
    assert np.isnan(rate)
    assert np.isnan(lam).all()


def test_k1_degeneracy_explicitly_reports_unbounded_objective():
    fit = fit_polynomial([0., .5], 1)
    assert not fit.success
    assert fit.status == "unbounded"
    assert np.isnan(fit.rate)
    supported = fit_polynomial([1., 1., 1., -1.], 1)
    assert supported.success
    assert supported.rate == pytest.approx(.75*np.log(1.5)+.25*np.log(.5), abs=1e-7)


def test_log_min_is_a_lower_bound_in_random_intervals_including_critical_points():
    factor = PolyFactor([1.096, 0, -.15, .006], 9)
    rng = np.random.default_rng(432)
    endpoints = rng.uniform(-10, 10, (2, 300))
    lo, hi = endpoints.min(axis=0), endpoints.max(axis=0)
    points = lo+(hi-lo)*rng.uniform(size=(31, 300))
    bounds = factor.log_min(lo, hi)
    assert np.all(bounds <= factor.log_g(points))
    assert factor.log_min(.5, 2.) == pytest.approx(np.log(.592), abs=1e-11)
    assert factor.validity_report()["valid"]


def test_polyfactor_rejects_invalid_coefficients_and_keeps_zero_wealth():
    with pytest.raises(ValueError, match="Invalid polynomial"):
        PolyFactor([1, 0, -1, 0], 9)
    factor = PolyFactor([0, 0, 1, 0], 9)
    assert factor.log_g(0) == -np.inf
    assert factor.log_min(-1, 1) == -np.inf
    with pytest.raises(ValueError, match="negative"):
        evaluate_rate([1], [0, 0, -1, 0])


@pytest.mark.parametrize("z,K", [([], 9), ([np.nan], 9), ([[1, 2]], 9), ([1], .9), ([1], np.inf)])
def test_invalid_data_and_moment_class_rejected(z, K):
    with pytest.raises(ValueError):
        fit_polynomial(z, K)


def linear_log_curve(a=0.2, upper=3.0):
    u = np.array([0.0, 0.1, 0.4, 1.0, 2.0, upper])
    return RateCurve(np.exp(u), a * u, K=9)


@pytest.mark.parametrize("v", [0.0, 0.001, 0.02, 1e-12])
def test_analytic_linear_log_rate(v):
    a, T, delta = 0.2, 100.0, 0.02
    c = np.log(1 / delta)
    if v == 0:
        u = c / (a * T)
    else:
        candidate = np.sqrt(2 * v * c / a)
        u = candidate if candidate <= v * T else c / (a * T) + v * T / 2
    got = predict_overscale_ratio(v, 9, delta, linear_log_curve(), T=T)
    assert np.log(got) == pytest.approx(u, abs=1e-8)
    assert accumulated_evidence(got, v, linear_log_curve(), T=T) == pytest.approx(c, rel=1e-8)


def test_generic_callable_matches_curve():
    curve = linear_log_curve()
    generic = lambda r: 0.2 * np.log(r)
    expected = predict_overscale_ratio(0.02, 9, 0.02, curve, T=100)
    result = predict_overscale(0.02, 9, 0.02, generic, T=100, r_max=np.exp(3), search_points=101)
    assert result.ratio == pytest.approx(expected, rel=1e-10)
    assert "approximate" in result.root_search
    json.dumps(result.to_dict(), allow_nan=False)


def test_rates_preserved_and_integral_exact():
    curve = RateCurve(np.exp([0.0, 1.0, 2.0]), np.array([-0.01, 0.03, 0.02]))
    assert curve(1.0) == -0.01
    assert curve(np.exp(0.5)) == pytest.approx(0.01)
    assert curve.integral_log(0, 2) == pytest.approx(0.035)
    assert curve.integral_log(0.5, 1.5) == pytest.approx(0.02375)
    assert not curve.is_monotone
    assert not curve.is_nonnegative
    assert curve.to_dict()["rate_transform"] == "none"


def test_no_extrapolation_or_hidden_k_change():
    curve = linear_log_curve()
    for r in [0.99, np.exp(3.01), np.inf, np.nan]:
        with pytest.raises(PredictionDomainError):
            curve(r)
    with pytest.raises(ValueError, match="does not match"):
        predict_overscale(0.001, 8, 0.02, curve)
    with pytest.raises(PredictionDomainError):
        predict_overscale(0.001, 9, 0.02, curve, r_max=30)


def test_missing_truth_point_is_not_extrapolated():
    curve = RateCurve([1.1, 2], [0.01, 0.06])
    with pytest.raises(PredictionDomainError):
        predict_overscale(0.001, 9, 0.02, curve)


def test_no_crossing_is_right_censored():
    curve = RateCurve([1, 2, 4], [0, 0, 0])
    result = predict_overscale(0.001, 9, 0.02, curve)
    assert result.status == "right_censored"
    assert result.right_censored and result.ratio is None
    assert result.crossings == ()
    with pytest.raises(PredictionDomainError):
        predict_overscale_ratio(0.001, 9, 0.02, curve)


def test_nonmonotone_curve_returns_last_boundary_not_first():
    curve = RateCurve(np.exp([0, 1, 2, 3, 4]), [0, 2, 0, 2, 2])
    result = predict_overscale(0, 9, np.exp(-1), curve, T=1)
    assert result.status == "ok"
    assert result.ratio == pytest.approx(np.exp(2.5))
    assert result.crossings == pytest.approx(np.exp([0.5, 1.5, 2.5]))
    assert not result.rate_is_monotone
    assert any("cheapest-path" in s for s in result.warnings)


def test_later_survivors_censor_earlier_crossing():
    curve = RateCurve(np.exp([0, 1, 2]), [0, 2, 0])
    result = predict_overscale(0, 9, np.exp(-1), curve, T=1)
    assert len(result.crossings) == 2
    assert result.status == "right_censored"
    assert result.ratio is None


def test_domain_edge_crossing_is_explicit():
    curve = RateCurve([1, 2], [0, 1])
    result = predict_overscale(0, 9, np.exp(-1), curve, T=1)
    assert result.status == "boundary_at_domain_edge"
    assert result.ratio is None


def test_no_surviving_domain_is_explicit():
    curve = RateCurve([1, 2], [2, 3])
    result = predict_overscale(0, 9, np.exp(-1), curve, T=1)
    assert result.status == "no_surviving_domain"
    assert result.ratio is None
    assert any("rho(1)" in s for s in result.warnings)


def test_finite_horizon_uses_sliding_integral():
    curve = linear_log_curve()
    # log(r)=1 exceeds v*T=0.1: integrate rho over [0.9,1].
    assert accumulated_evidence(np.e, 0.001, curve, T=100) == pytest.approx(19.0)
    # Horizon long enough to include the entire climb from zero.
    assert accumulated_evidence(np.e, 0.001, curve, T=2000) == pytest.approx(100.0)


def test_quadratic_evidence_tangency_is_found():
    # Moving average of this triangular rate has an interior maximum at u=1.25.
    curve = RateCurve(np.exp([0, 1, 2, 3]), [0, 2, 0, 0])
    v, T = 0.5, 1.0
    maximum = accumulated_evidence(np.exp(1.25), v, curve, T=T)
    result = predict_overscale(v, 9, np.exp(-maximum), curve, T=T)
    assert result.status == "right_censored"
    assert result.crossings == pytest.approx([np.exp(1.25)], rel=1e-8)


@pytest.mark.parametrize("kwargs", [
    {"v": -1}, {"K": 0.5}, {"delta": 0}, {"delta": 1},
    {"T": 0}, {"v": np.nan}, {"T": np.inf}, {"v": True},
])
def test_invalid_prediction_inputs(kwargs):
    args = dict(v=0.001, K=9, delta=0.02, T=1000)
    args.update(kwargs)
    with pytest.raises(ValueError):
        predict_overscale(rate_fn=linear_log_curve(), **args)


@pytest.mark.parametrize("ratios,rates", [
    ([1], [0]), ([1, 1], [0, 0]), ([2, 1], [0, 0]),
    ([0.9, 1], [0, 0]), ([1, 2], [0, np.nan]), ([1, 2], [0]),
])
def test_invalid_rate_table(ratios, rates):
    with pytest.raises(ValueError):
        RateCurve(ratios, rates)


def test_callable_requires_explicit_domain():
    with pytest.raises(ValueError, match="r_max"):
        predict_overscale(0.001, 9, 0.02, lambda r: 0.1 * np.log(r))
    with pytest.raises(TypeError):
        predict_overscale_ratio(0.001, 9, 0.02, None)


def test_new_helpers_exported_from_existing_package():
    for name, implementation in {
        "PolyFactor": PolyFactor,
        "evaluate_rate": evaluate_rate,
        "fit_polynomial": fit_polynomial,
        "monitor_fixed_factors": monitor_fixed_factors,
        "optimal_poly_rate": optimal_poly_rate,
        "validate_polynomial": validate_polynomial,
        "RateCurve": RateCurve,
        "accumulated_evidence": accumulated_evidence,
        "predict_overscale": predict_overscale,
        "predict_overscale_ratio": predict_overscale_ratio,
    }.items():
        assert getattr(savi_learn, name) is implementation
        assert name in savi_learn.__all__
    assert savi_learn.savi_undercoverage_monitor is savi_module.savi_undercoverage_monitor


def test_monitor_calls_existing_savi_utilities(monkeypatch):
    called = {"mixture": 0, "exponentiate": 0}
    original_mixture = savi_module.compute_log_mixture_e_value
    original_exp = savi_module.safe_exponentiate

    def mixture(*args, **kwargs):
        called["mixture"] += 1
        return original_mixture(*args, **kwargs)

    def exponentiate(*args, **kwargs):
        called["exponentiate"] += 1
        return original_exp(*args, **kwargs)

    monkeypatch.setattr(savi_module, "compute_log_mixture_e_value", mixture)
    monkeypatch.setattr(savi_module, "safe_exponentiate", exponentiate)
    factors = [PolyFactor([1, 0, 0, 0], 9), PolyFactor([1.096, 0, -.15, .006], 9)]
    out = monitor_fixed_factors([0., .2, -.1], factors)
    assert called["mixture"] == 3
    assert called["exponentiate"] >= 3
    assert out.attrs["moment_bound_K"] == 9


def test_monitor_mixes_complete_wealths_with_fixed_weights():
    z = np.array([0., .2, -2., .1])
    factors = [PolyFactor([1, 0, 0, 0], 9), PolyFactor([1.096, 0, -.15, .006], 9)]
    weights = np.array([.3, .7])
    out = monitor_fixed_factors(z, factors, mixture_weights=weights)
    step_factors = np.column_stack([np.exp(f.log_g(z)) for f in factors])
    wealths = np.cumprod(step_factors, axis=0)
    np.testing.assert_allclose(out.e_value, wealths @ weights)
    assert not np.allclose(out.e_value, np.cumprod(step_factors @ weights))


def test_monitor_sticky_rejection_and_stop_on_first_crossing():
    factor = PolyFactor([1.096, 0, -.15, .006], 9)
    z = np.r_[np.zeros(50), np.sqrt(12.5)]
    out = monitor_fixed_factors(z, [factor], delta=.02)
    assert out.rejected.iloc[-1]
    assert not out.crossed_threshold.iloc[-1]
    stopped = monitor_fixed_factors(z, [factor], delta=.02, stop_on_reject=True)
    assert len(stopped) < len(z)
    assert stopped.crossed_threshold.iloc[-1]
    assert not stopped.crossed_threshold.iloc[:-1].any()


def test_monitor_zero_wealth_and_zero_mixture_weight():
    zero_at_origin = PolyFactor([0, 0, 1, 0], 9)
    no_bet = PolyFactor([1, 0, 0, 0], 9)
    out = monitor_fixed_factors([0., 1.], [zero_at_origin])
    np.testing.assert_array_equal(out.e_value, 0)
    assert np.all(np.isneginf(out.log_e_value))
    mixed = monitor_fixed_factors([0., 1.], [zero_at_origin, no_bet],
                                  mixture_weights=[0, 1])
    np.testing.assert_array_equal(mixed.e_value, 1)


def test_monitor_requires_common_declared_moment_bound():
    with pytest.raises(ValueError, match="same moment bound"):
        monitor_fixed_factors([.2, -.1], [
            PolyFactor([1, 0, 0, 0], 3), PolyFactor([1, 0, 0, 0], 9),
        ])


def test_unknown_factor_requires_explicit_caller_assertion():
    class Unknown:
        name = "custom"
        def log_g(self, z):
            return np.zeros_like(z)

    with pytest.raises(TypeError, match="validity_report"):
        monitor_fixed_factors([0.], [Unknown()])
    out = monitor_fixed_factors([0.], [Unknown()], assume_valid=True)
    assert out.e_value.iloc[0] == 1
    assert out.attrs["moment_bound_K"] is None
    assert out.attrs["factors_without_declared_K"] == ["custom"]


def test_failed_factor_certificate_cannot_be_overridden():
    class Invalid:
        def validity_report(self):
            return {"valid": False}
        def log_g(self, z):
            return np.zeros_like(z)

    with pytest.raises(ValueError, match="validity"):
        monitor_fixed_factors([0.], [Invalid()], assume_valid=True)


@pytest.mark.parametrize("kwargs", [
    {"delta": 0}, {"delta": 1}, {"mixture_weights": [-1]},
    {"mixture_weights": [0]}, {"mixture_weights": [1, 1]}, {"time_index": []},
])
def test_monitor_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        monitor_fixed_factors([0.], [PolyFactor([1, 0, 0, 0], 9)], **kwargs)


def test_fitted_factor_monitors_separate_data_without_changing_coefficients():
    z_fit = np.random.default_rng(42).normal(size=2000) / 2
    z_test = np.random.default_rng(43).normal(size=100) / 2
    fitted = fit_polynomial(z_fit, 9)
    assert fitted.success, fitted.diagnostics
    coefficients_before = fitted.lam.copy()
    factor = PolyFactor(fitted.lam, 9)
    timestamps = [f"row-{i}" for i in range(len(z_test))]
    out = monitor_fixed_factors(z_test, [factor], time_index=timestamps)
    np.testing.assert_allclose(out.log_e_value, np.cumsum(factor.log_g(z_test)))
    np.testing.assert_array_equal(fitted.lam, coefficients_before)
    np.testing.assert_array_equal(out.residual, z_test)
    assert list(out.time) == timestamps
    assert evaluate_rate(z_test, fitted.lam).mean == pytest.approx(
        out.log_e_value.iloc[-1] / len(z_test)
    )

