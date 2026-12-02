"""
SAVI-LEARN

Adaptive conformal prediction and safe anytime-valid
coverage monitoring for uncertainty quantification.
"""

from .conformal import (
    absolute_residual_scores,
    finite_sample_conformal_quantile,
    fixed_conformal_interval,
    run_adaptive_conformal,
)

from .metrics import (
    average_interval_width,
    comparison_table,
    coverage_rate,
    interval_score,
    interval_widths,
    rolling_coverage,
    summarize_method,
)

from .savi import (
    compute_log_mixture_e_value,
    compute_savi_betting_factors,
    make_lambda_grid,
    safe_exponentiate,
    savi_undercoverage_monitor,
)

from .simulation import (
    simulate_savi_grid,
    simulate_savi_operating_characteristics,
)

from .polynomial import (
    PolyFactor,
    PolynomialFit,
    RateEstimate,
    evaluate_rate,
    fit_polynomial,
    monitor_fixed_factors,
    optimal_poly_rate,
    validate_polynomial,
)

from .prediction import (
    OverscalePrediction,
    PredictionDomainError,
    RateCurve,
    accumulated_evidence,
    predict_overscale,
    predict_overscale_ratio,
)


__all__ = [
    "absolute_residual_scores",
    "finite_sample_conformal_quantile",
    "fixed_conformal_interval",
    "run_adaptive_conformal",
    "coverage_rate",
    "interval_widths",
    "average_interval_width",
    "rolling_coverage",
    "interval_score",
    "summarize_method",
    "comparison_table",
    "make_lambda_grid",
    "compute_savi_betting_factors",
    "compute_log_mixture_e_value",
    "safe_exponentiate",
    "savi_undercoverage_monitor",
    "simulate_savi_operating_characteristics",
    "simulate_savi_grid",
    "PolyFactor",
    "PolynomialFit",
    "RateEstimate",
    "evaluate_rate",
    "fit_polynomial",
    "monitor_fixed_factors",
    "optimal_poly_rate",
    "validate_polynomial",
    "OverscalePrediction",
    "PredictionDomainError",
    "RateCurve",
    "accumulated_evidence",
    "predict_overscale",
    "predict_overscale_ratio",
]
