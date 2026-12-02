"""A1's finite-horizon S1 overscale heuristic.

These functions predict an expected-evidence boundary; they do not simulate
Abhishek's path confidence set and are not a coverage or width guarantee.
Rates are interpolated linearly in log(scale ratio), with no extrapolation,
clipping, monotonicity adjustment, or forced zero at the truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


class PredictionDomainError(ValueError):
    """The requested prediction is unresolved on the measured rate domain."""


def _real(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(f"{name} must be a finite real scalar.")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real scalar.") from exc
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite.")
    return value


@dataclass(frozen=True)
class RateCurve:
    """Measured rates at increasing ratios, interpolated in log ratio.

    Negative held-out rates and nonmonotone points are deliberately retained.
    If the caller anchors rho(1)=0 using the theoretical *optimal* rate, that
    transformation must be done explicitly before constructing this object.
    ``K`` records the moment class used for fitting the table.
    """

    ratios: np.ndarray
    rates: np.ndarray
    K: float = 9.0
    label: str = "measured rate"
    _log_ratios: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ratios = np.asarray(self.ratios, dtype=float).copy()
        rates = np.asarray(self.rates, dtype=float).copy()
        K = _real(self.K, "K")
        if K < 1:
            raise ValueError("K must be at least 1 for variance-one noise.")
        if ratios.ndim != 1 or rates.ndim != 1 or ratios.shape != rates.shape:
            raise ValueError("ratios and rates must be equal-length one-dimensional arrays.")
        if ratios.size < 2:
            raise ValueError("At least two rate points are required.")
        if not np.isfinite(ratios).all() or not np.isfinite(rates).all():
            raise ValueError("ratios and rates must be finite.")
        if np.any(ratios < 1) or np.any(np.diff(ratios) <= 0):
            raise ValueError("ratios must be at least 1 and strictly increasing.")
        logs = np.log(ratios)
        for array in (ratios, rates, logs):
            array.setflags(write=False)
        object.__setattr__(self, "ratios", ratios)
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "_log_ratios", logs)

    @property
    def r_min(self) -> float:
        return float(self.ratios[0])

    @property
    def r_max(self) -> float:
        return float(self.ratios[-1])

    @property
    def is_monotone(self) -> bool:
        return bool(np.all(np.diff(self.rates) >= 0))

    @property
    def is_nonnegative(self) -> bool:
        return bool(np.all(self.rates >= 0))

    def _checked_logs(self, log_r: np.ndarray | float) -> np.ndarray:
        values = np.asarray(log_r, dtype=float)
        if not np.isfinite(values).all():
            raise PredictionDomainError("Log ratios must be finite.")
        lo, hi = self._log_ratios[[0, -1]]
        tol = 16 * np.finfo(float).eps * max(1.0, abs(float(hi)))
        if np.any(values < lo - tol) or np.any(values > hi + tol):
            raise PredictionDomainError(
                f"Rate curve is available only for r in [{self.r_min}, {self.r_max}]; "
                "measure a wider grid instead of extrapolating."
            )
        # Only roundoff-sized boundary excursions are corrected.
        return np.clip(values, lo, hi)

    def at_log_ratio(self, log_r: np.ndarray | float) -> np.ndarray | float:
        values = self._checked_logs(log_r)
        out = np.interp(values, self._log_ratios, self.rates)
        return float(out) if out.ndim == 0 else out

    def __call__(self, ratio: np.ndarray | float) -> np.ndarray | float:
        ratio = np.asarray(ratio, dtype=float)
        if not np.isfinite(ratio).all() or np.any(ratio <= 0):
            raise PredictionDomainError("Scale ratios must be positive and finite.")
        return self.at_log_ratio(np.log(ratio))

    def integral_log(self, lo: float, hi: float) -> float:
        """Exactly integrate the piecewise-linear interpolant in log ratio."""
        bounds = self._checked_logs(np.asarray([lo, hi]))
        lo, hi = float(bounds[0]), float(bounds[1])
        if hi < lo:
            raise ValueError("Integral upper limit must be at least the lower limit.")
        if hi == lo:
            return 0.0
        interior = self._log_ratios[(self._log_ratios > lo) & (self._log_ratios < hi)]
        nodes = np.r_[lo, interior, hi]
        values = self.at_log_ratio(nodes)
        # Direct local integration avoids subtracting large cumulative integrals
        # when v*T is tiny.
        return float(np.sum(np.diff(nodes) * (values[:-1] + values[1:]) / 2))

    def to_dict(self) -> dict:
        return {
            "ratios": self.ratios.tolist(), "rates": self.rates.tolist(),
            "K": self.K, "label": self.label,
            "interpolation": "piecewise linear in log ratio",
            "extrapolation": "forbidden", "rate_transform": "none",
        }


def _parameters(v: float, K: float, delta: float, T: float) -> tuple[float, float, float, float]:
    v, K = _real(v, "v"), _real(K, "K")
    delta, T = _real(delta, "delta"), _real(T, "T", positive=True)
    if v < 0:
        raise ValueError("v must be nonnegative.")
    if K < 1:
        raise ValueError("K must be at least 1.")
    if not 0 < delta < 1:
        raise ValueError("delta must lie strictly between 0 and 1.")
    return v, K, delta, T


def _scalar_rate(rate_fn: Callable[[float], float], r: float) -> float:
    rate = np.asarray(rate_fn(r), dtype=float)
    if rate.ndim != 0 or not np.isfinite(rate):
        raise ValueError("rate_fn must return a finite scalar for each scalar ratio.")
    return float(rate)


def accumulated_evidence(
    r: float, v: float, rate_fn: Callable[[float], float], *, T: float = 1000,
) -> float:
    """Return E_v(r) from the manual, with its v=0 limit.

    E_v(r) = integral_{max(0,log(r)-v*T)}^{log(r)} rho(exp(u)) du / v.
    This is a continuous-time approximation, including for nonzero v. The
    "wait at truth then climb" interpretation assumes a nonnegative,
    nondecreasing optimal rate with rho(1)=0; this function does not enforce or
    manufacture those properties in a noisy measured curve.
    """
    r, v, T = _real(r, "r", positive=True), _real(v, "v"), _real(T, "T", positive=True)
    if r < 1 or v < 0:
        raise ValueError("Require r >= 1 and v >= 0.")
    if not callable(rate_fn):
        raise TypeError("rate_fn must be a callable rate curve, not None.")
    if v == 0:
        return T * _scalar_rate(rate_fn, r)
    hi = float(np.log(r))
    width = min(hi, v * T)
    lo = hi - width
    if width == 0:
        return 0.0
    duration = T if hi >= v * T else hi / v
    if isinstance(rate_fn, RateCurve):
        # hi-lo can differ from the requested width by rounding. Normalize by
        # the actual represented interval, then multiply by the exact duration.
        # Otherwise an O(eps/width) error is amplified when v is very small.
        avg_rate = (
            rate_fn.integral_log(lo, hi) / (hi - lo)
            if hi > lo else float(rate_fn.at_log_ratio(hi))
        )
    else:
        avg_rate = quad(
            lambda s: _scalar_rate(rate_fn, float(np.exp(lo + width * s))),
            0.0, 1.0, epsabs=1e-11, epsrel=1e-9, limit=100,
        )[0]
    return float(duration * avg_rate)


@dataclass(frozen=True)
class OverscalePrediction:
    """JSON-safe diagnostics for a rate-model boundary on a finite domain."""

    status: str
    ratio: float | None
    v: float
    K: float
    delta: float
    T: float
    r_min: float
    r_max: float
    log_threshold: float
    evidence_at_r_max: float
    crossings: tuple[float, ...]
    right_censored: bool
    rate_is_monotone: bool
    rate_is_nonnegative: bool
    truth_rate: float
    root_search: str
    warnings: tuple[str, ...]
    interpretation: str = "Expected-evidence heuristic; not a path-CS simulation or guarantee."

    def to_dict(self) -> dict:
        out = asdict(self)
        out["crossings"] = list(self.crossings)
        out["warnings"] = list(self.warnings)
        return out


def _curve_partition(curve: RateCurve, v: float, T: float, upper: float) -> np.ndarray:
    """Partition where E_v is quadratic, adding all its stationary points."""
    knots = curve._log_ratios
    if v == 0:
        return np.unique(np.r_[0.0, knots[(knots > 0) & (knots < upper)], upper])
    width = v * T
    candidate = np.r_[0.0, upper, knots, knots + width, width]
    nodes = np.unique(candidate[(candidate >= 0) & (candidate <= upper)])

    def derivative(u: float, region_mid: float) -> float:
        right = float(curve.at_log_ratio(u))
        # Use the segment's side at the possible derivative jump u=v*T.
        left = float(curve.at_log_ratio(max(0.0, u - width))) if region_mid > width else 0.0
        return (right - left) / v

    extra = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        mid = (a + b) / 2
        da, db = derivative(float(a), mid), derivative(float(b), mid)
        if da * db < 0:
            critical = a + (b - a) * (-da) / (db - da)
            if a < critical < b:
                extra.append(critical)
    return np.unique(np.r_[nodes, extra])


def predict_overscale(
    v: float, K: float, delta: float, rate_fn: Callable[[float], float], *,
    T: float = 1000, r_max: float | None = None, search_points: int = 2049,
) -> OverscalePrediction:
    """Find the last surviving boundary on the measured scale-ratio domain.

    A RateCurve permits an exhaustive threshold-crossing search for its
    piecewise-linear interpolant. A generic callable requires explicit r_max
    and uses a finite grid, so its crossing search is labelled approximate.
    If evidence is still below the threshold at r_max, ratio is None and the
    result is right-censored, even when an earlier crossing was found.
    """
    v, K, delta, T = _parameters(v, K, delta, T)
    if not callable(rate_fn):
        raise TypeError("rate_fn must be a callable rate curve, not None.")
    curve_K = getattr(rate_fn, "K", None)
    if curve_K is not None and not np.isclose(K, float(curve_K), rtol=1e-12, atol=0):
        raise ValueError(f"K={K} does not match rate curve K={curve_K}.")
    if r_max is None:
        r_max = getattr(rate_fn, "r_max", None)
    if r_max is None:
        raise ValueError("Supply r_max for a generic callable; extrapolation is not assumed.")
    r_max = _real(r_max, "r_max", positive=True)
    if r_max <= 1:
        raise ValueError("r_max must exceed 1.")
    truth_rate = _scalar_rate(rate_fn, 1.0)
    _scalar_rate(rate_fn, r_max)  # Fail before any partial output if domain is too small.
    upper = float(np.log(r_max))
    threshold = float(np.log(1.0 / delta))
    tolerance = 1e-10 * max(1.0, threshold)

    def f(u: float) -> float:
        return accumulated_evidence(float(np.exp(u)), v, rate_fn, T=T) - threshold

    if isinstance(rate_fn, RateCurve):
        nodes = _curve_partition(rate_fn, v, T, upper)
        subset = np.r_[rate_fn.rates[rate_fn.ratios <= r_max], rate_fn(r_max)]
        monotone = bool(np.all(np.diff(subset) >= 0))
        nonnegative = bool(np.all(subset >= 0))
        search_kind = "all crossings of the piecewise-linear log-rate interpolant"
    else:
        if isinstance(search_points, bool) or not isinstance(search_points, (int, np.integer)) or search_points < 3:
            raise ValueError("search_points must be an integer >= 3.")
        nodes = np.linspace(0.0, upper, search_points)
        probe_rates = np.array([_scalar_rate(rate_fn, float(np.exp(x))) for x in nodes])
        monotone = bool(np.all(np.diff(probe_rates) >= 0))
        nonnegative = bool(np.all(probe_rates >= 0))
        search_kind = f"approximate generic-callable scan ({search_points} log-spaced points)"

    values = np.asarray([f(float(x)) for x in nodes])
    roots = [float(x) for x, y in zip(nodes, values) if abs(y) <= tolerance]
    for a, b, fa, fb in zip(nodes[:-1], nodes[1:], values[:-1], values[1:]):
        if fa * fb < 0:
            roots.append(float(brentq(f, float(a), float(b), xtol=1e-12, rtol=1e-12)))
    roots.sort()
    distinct = []
    for x in roots:
        if not distinct or abs(x - distinct[-1]) > 1e-9:
            distinct.append(x)
    warnings = []
    if not monotone:
        warnings.append("Measured rates are nonmonotone; the cheapest-path interpretation is not established.")
    if not nonnegative:
        warnings.append("Negative measured rates are retained; no zero clipping was applied.")
    if abs(truth_rate) > 1e-10:
        warnings.append("rho(1) is not exactly zero; the waiting-at-truth interpretation assumes rho(1)=0.")
    if not isinstance(rate_fn, RateCurve):
        warnings.append("A generic callable may have crossings between scan points that were not detected.")

    end_value = float(values[-1])
    boundaries = np.unique(np.r_[0.0, distinct, upper])
    surviving_intervals = [
        (float(a), float(b)) for a, b in zip(boundaries[:-1], boundaries[1:])
        if b > a and f(float((a + b) / 2)) < 0
    ]
    ratio = None
    if end_value < -tolerance:
        status, censored = "right_censored", True
        warnings.append("Survivors reach the largest measured ratio; extend the rate grid before reporting a boundary.")
    elif surviving_intervals:
        last_boundary = surviving_intervals[-1][1]
        if np.isclose(last_boundary, upper, rtol=0, atol=1e-10):
            status, censored = "boundary_at_domain_edge", True
            warnings.append("A crossing is at the domain edge; extend the rate grid to verify what follows it.")
        else:
            ratio = float(np.exp(last_boundary))
            status, censored = "ok", False
    else:
        status, censored = "no_surviving_domain", False
        warnings.append("The supplied rate model has no below-threshold interval in the searched domain.")

    return OverscalePrediction(
        status=status, ratio=ratio, v=v, K=K, delta=delta, T=T,
        r_min=1.0, r_max=r_max, log_threshold=threshold,
        evidence_at_r_max=end_value + threshold,
        crossings=tuple(float(np.exp(x)) for x in distinct),
        right_censored=censored, rate_is_monotone=monotone,
        rate_is_nonnegative=nonnegative, truth_rate=truth_rate,
        root_search=search_kind, warnings=tuple(warnings),
    )


def predict_overscale_ratio(
    v: float, K: float, delta: float, rate_fn: Callable[[float], float], *,
    T: float = 1000, r_max: float | None = None, search_points: int = 2049,
) -> float:
    """Manual-compatible scalar interface; unresolved predictions raise.

    Use predict_overscale(...).to_dict() when recording status in prediction_S1.json.
    """
    result = predict_overscale(v, K, delta, rate_fn, T=T, r_max=r_max, search_points=search_points)
    if result.status != "ok" or result.ratio is None:
        raise PredictionDomainError(
            f"Overscale boundary unresolved ({result.status}) on r <= {result.r_max}. "
            "Use predict_overscale for diagnostics and extend the measured rate domain as needed."
        )
    return result.ratio
