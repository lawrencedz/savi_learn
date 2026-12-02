"""A1 polynomial e-factors and evidence-rate optimization.

The search family is g(z) = l0 + l1*z + l2*z**2 + l4*z**4.  A factor is
valid for E Z=0, E Z**2=1, E Z**4<=K when it is nonnegative on the *whole*
real line, l4>=0, and l0+l2+K*l4<=1.

The default solver uses a convex finite constraint relaxation, solves it
with SLSQP, and adds every violating real critical point until the global
minimum passes.  A linear-program gradient bound reports the remaining
sample-objective optimality gap.  An independent CVXPY sum-of-squares (SOS)
formulation is available with solver="cvxpy".  Neither method estimates an
unrestricted optimum over every possible e-factor.

All certificates here are floating-point numerical checks, not formal
interval-arithmetic proofs. A small explicit positive floor and conservative
repair of roundoff keep the returned factors usable in log space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Sequence
import warnings

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from . import savi as _savi
from ._validation import validate_probability


def _k_value(K: float) -> float:
    if not isinstance(K, Real) or isinstance(K, (bool, np.bool_)):
        raise TypeError("K must be a real scalar.")
    K = float(K)
    if not np.isfinite(K) or K < 1:
        raise ValueError("K must be finite and at least 1.")
    return K


def _array(z: Any, *, name: str = "z") -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or z.size == 0 or not np.isfinite(z).all():
        raise ValueError(f"{name} must be a nonempty, finite, one-dimensional array.")
    return z


def _coefficients(lam: Any) -> np.ndarray:
    lam = np.asarray(lam, dtype=float)
    if lam.shape != (4,) or not np.isfinite(lam).all():
        raise ValueError("lam must contain four finite coefficients [l0,l1,l2,l4].")
    return lam


def polynomial_value(z: Any, lam: Any) -> np.ndarray:
    """Evaluate the quartic without clipping its sign or changing its value."""
    l0, l1, l2, l4 = _coefficients(lam)
    z = np.asarray(z, dtype=float)
    if not np.isfinite(z).all():
        raise ValueError("z must be finite.")
    with np.errstate(over="raise", invalid="raise"):
        return ((l4 * z * z + l2) * z + l1) * z + l0


# An explicit plural alias is convenient in simulation code.
polynomial_values = polynomial_value


def real_critical_points(lam: Any) -> np.ndarray:
    """Real roots of g', including quadratic/constant degeneracies.

    The variable is scaled before the cubic root computation so very small
    positive quartic coefficients do not hide minima far outside a z-grid.
    """
    _, l1, l2, l4 = _coefficients(lam)
    if l4 == 0:
        if l2 != 0:
            return np.asarray([-l1 / (2 * l2)])
        return np.empty(0)
    logs = [0.0]
    if l2 != 0:
        logs.append(0.5 * (np.log(abs(l2)) - np.log(abs(l4))))
    if l1 != 0:
        logs.append((np.log(abs(l1)) - np.log(abs(l4))) / 3.0)
    log_s = max(logs)
    if log_s > 350:
        raise FloatingPointError("Critical-point scale is beyond reliable float64 evaluation.")
    s = np.exp(log_s)
    # Dividing by 4*l4*s**3 gives x**3 + p*x + q, evaluated in log space.
    p = 0.0 if l2 == 0 else np.sign(l2/l4) * np.exp(
        np.log(abs(l2)) - np.log(abs(l4)) - np.log(2.0) - 2*log_s
    )
    q = 0.0 if l1 == 0 else np.sign(l1/l4) * np.exp(
        np.log(abs(l1)) - np.log(abs(l4)) - np.log(4.0) - 3*log_s
    )
    roots = np.roots([1.0, 0.0, p, q])
    keep = np.abs(roots.imag) <= 1e-8 * (1 + np.abs(roots.real))
    points = np.sort(roots.real[keep] * s)
    if points.size == 0 or not np.isfinite(points).all():
        raise FloatingPointError("Could not reliably locate real quartic critical points.")
    return points


def global_polynomial_minimum(lam: Any) -> tuple[float, float, np.ndarray]:
    """Return (global minimum, an argmin, real critical points).

    Negative even leading coefficients and nonconstant linear polynomials
    have infimum -infinity. Small leading coefficients are never silently
    discarded: even a tiny negative z**4 coefficient invalidates the tails.
    """
    lam = _coefficients(lam)
    l0, l1, l2, l4 = lam
    if l4 < 0 or (l4 == 0 and l2 < 0) or (l4 == l2 == 0 and l1 != 0):
        return -np.inf, np.nan, np.empty(0)
    if l4 == l2 == l1 == 0:
        return float(l0), 0.0, np.empty(0)
    pts = real_critical_points(lam)
    # Extended precision reduces cancellation at nearly double roots.
    x = pts.astype(np.longdouble)
    a = lam.astype(np.longdouble)
    vals = ((a[3]*x*x+a[2])*x+a[1])*x+a[0]
    if not np.isfinite(vals).all():
        raise FloatingPointError("Nonfinite polynomial minimum evaluation.")
    j = int(np.argmin(vals))
    return float(vals[j]), float(pts[j]), pts


def validate_polynomial(lam: Any, K: float, *, tolerance: float = 1e-10) -> dict:
    """Numerically check all three sufficient conditions for e-factor validity.

    The reported minimum and moment budget are unrounded. ``valid`` permits
    only the stated tolerance for minimum/budget arithmetic; negative leading
    coefficients are rejected irrespective of tolerance.
    """
    lam = _coefficients(lam)
    K = _k_value(K)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be nonnegative and finite.")
    try:
        minimum, argmin, roots = global_polynomial_minimum(lam)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        return {"valid": False, "global_min": -np.inf, "argmin": np.nan,
                "moment_budget": float(lam[0]+lam[2]+K*lam[3]),
                "critical_points": [], "reason": str(exc), "tolerance": tolerance}
    budget = float(lam[0] + lam[2] + K*lam[3])
    valid = bool(lam[3] >= 0 and minimum >= -tolerance and budget <= 1+tolerance)
    reasons = []
    if lam[3] < 0:
        reasons.append("negative quartic leading coefficient")
    if minimum < -tolerance:
        reasons.append("negative somewhere on the real line")
    if budget > 1+tolerance:
        reasons.append("moment budget exceeds one")
    return {"valid": valid, "global_min": minimum, "argmin": argmin,
            "moment_budget": budget, "critical_points": roots.tolist(),
            "reason": "; ".join(reasons) if reasons else "passed numerical global check",
            "tolerance": tolerance}


@dataclass(frozen=True)
class RateEstimate:
    mean: float
    se: float
    n: int

    @property
    def rate(self) -> float:
        return self.mean


def evaluate_rate(z: Any, lam: Any) -> RateEstimate:
    """Mean log factor and iid Monte Carlo SE on the supplied evaluation data.

    Use observations independent of the fitting data for honest evaluation.
    This SE is descriptive and assumes iid evaluation observations.
    """
    z = _array(z)
    g = polynomial_value(z, lam)
    if np.any(g < 0):
        raise ValueError("Polynomial is negative on evaluation data; no clipping is allowed.")
    if np.any(g == 0):
        return RateEstimate(-np.inf, np.nan, int(z.size))
    logs = np.log(g)
    se = float(np.std(logs, ddof=1)/np.sqrt(z.size)) if z.size > 1 else np.nan
    return RateEstimate(float(np.mean(logs)), se, int(z.size))


@dataclass
class PolynomialFit:
    lam: np.ndarray
    rate: float
    status: str
    success: bool
    solver: str
    K: float
    n_fit: int
    positivity_floor: float
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"lam": self.lam.tolist(), "rate": self.rate, "status": self.status,
                "success": self.success, "solver": self.solver, "K": self.K,
                "n_fit": self.n_fit, "positivity_floor": self.positivity_floor,
                "diagnostics": self.diagnostics}


def _failed(K, n, floor, solver, status, diagnostics) -> PolynomialFit:
    return PolynomialFit(np.full(4, np.nan), np.nan, status, False,
                         solver, K, n, floor, diagnostics)


def _roundoff_repair(lam: np.ndarray, K: float, floor: float, *, max_repair=1e-6):
    """Make tiny solver errors conservative by shifting, then normalizing.

    This changes *coefficients*, not observed factor values. Its magnitude and
    objective loss are reported; material violations cause a failed fit.
    """
    old = lam.copy()
    if lam[3] < 0 and lam[3] >= -max_repair:
        lam[3] = 0.0
    minimum, _, _ = global_polynomial_minimum(lam)
    if not np.isfinite(minimum) or minimum < -max_repair:
        raise ValueError("Material global-positivity violation; repair rejected.")
    # A small shift gives margin against cancellation at roots. Normalize the
    # entire polynomial when necessary, preserving nonnegativity.
    margin = 64*np.finfo(float).eps * max(1.0, float(np.abs(lam).sum()))
    target = max(floor, margin)
    lam[0] += max(0.0, target - minimum)
    budget = float(lam[0]+lam[2]+K*lam[3])
    if budget > 1:
        lam /= budget * (1 + 8*np.finfo(float).eps)
    change = float(np.max(np.abs(lam-old)))
    if change > max_repair:
        raise ValueError("Numerical repair would materially alter the fitted coefficients.")
    report = validate_polynomial(lam, K, tolerance=0.0)
    if not report["valid"] or report["global_min"] <= 0:
        raise ValueError("Conservative coefficient repair did not produce a valid positive factor.")
    return lam, change, report


def _scipy_fit(z, K, floor, max_iter, tol, max_exchange):
    # At every nonzero optimum the budget can be saturated by positive scaling.
    # Eliminating l0 makes the moment constraint exact throughout the solve.
    with np.errstate(over="raise", invalid="raise"):
        X = np.column_stack([z, z*z-1, z**4-K])
    a = np.zeros(3)
    base = np.linspace(-6, 6, 25)
    points = list(base) + [-40., -20., -10., 10., 20., 40., -np.sqrt(K), np.sqrt(K)]
    total_iterations = 0
    history = []
    final = None

    def objective(x):
        g = 1 + X@x
        # A C1 concave continuation is used ONLY for rejected line-search
        # candidates outside the log domain. Accepted coefficients must pass
        # the independent all-real positivity checks below.
        tiny = 1e-12
        positive = g >= tiny
        safe = np.maximum(g, tiny)
        vals = np.log(safe)
        vals[~positive] += (g[~positive]-tiny)/tiny
        return -float(np.mean(vals)), -np.mean(X/safe[:, None], axis=0)

    for exchange in range(max_exchange):
        p = np.asarray(points)
        B = np.column_stack([p, p*p-1, p**4-K])
        # A truth-case fit can have l4 around 1e-9 and its minimum around
        # z=100. Scaling the optimization variables as well as constraint
        # rows prevents the remote-tail condition from disappearing into
        # float64/SLSQP tolerances.
        parameter_scale = (np.ones(3) if exchange == 0 else
                           np.maximum(np.abs(a), [1e-3, 1e-6, 1e-10]))
        # Scaling by z**4 would make a substantive negative global minimum
        # invisible to feasibility tolerances for far-away critical points.
        # Square-root row scaling controls large entries without doing that.
        scale = np.maximum(np.sqrt(np.max(np.abs(B*parameter_scale), axis=1)), 1.0)
        B /= scale[:, None]
        # Near the truth the entire mean-log objective is sometimes 1e-7.
        # Magnify it without changing its optimizer so SLSQP's absolute
        # stopping rule does not treat the remaining improvement as zero.
        objective_scale = (1e4 if exchange > 0 and abs(objective(a)[0]) < 1e-4 else 1.0)
        def scaled_objective(b):
            value, gradient = objective(b*parameter_scale)
            return value*objective_scale, gradient*parameter_scale*objective_scale
        final = minimize(scaled_objective, a/parameter_scale, jac=True, method="SLSQP",
                         bounds=Bounds([-np.inf, -np.inf, 0.0], np.full(3, np.inf)),
                         constraints=[LinearConstraint(B*parameter_scale, (floor-1)/scale, np.inf)],
                         options={"ftol": tol, "maxiter": max_iter})
        a = final.x*parameter_scale
        total_iterations += int(final.nit)
        lam = np.asarray([1-a[1]-K*a[2], a[0], a[1], a[2]])
        minimum, _, roots = global_polynomial_minimum(lam)
        history.append({"round": exchange, "success": bool(final.success),
                        "objective": float(-final.fun/objective_scale), "global_min": minimum,
                        "objective_scale": objective_scale,
                        "constraints": len(points)})
        if not np.isfinite(minimum):
            # A finite grid may admit a downward quadratic. Quartic tail
            # positivity is restored by larger deterministic exterior cuts.
            outer = min(1e5, 80.0 * (2**exchange))
            points.extend([-outer, outer])
            continue
        if minimum >= 0.0 and final.success:
            # Feasibility alone is not a stopping condition. Near a double
            # root SLSQP can stop after an almost invisible objective change
            # while a consequential tangent gap remains. Add the *current*
            # critical points even when no point is negative, and re-solve
            # until the objective certificate also passes.
            current_g = polynomial_value(z, lam)
            current_grad = np.mean(X/current_g[:, None], axis=0)
            current_lp = linprog(
                -current_grad, A_ub=-B, b_ub=(1-floor)/scale,
                bounds=[(None, None), (None, None), (0, None)], method="highs",
                options={"dual_feasibility_tolerance": 1e-9,
                         "primal_feasibility_tolerance": 1e-9},
            )
            current_gap = (max(0.0, float(-current_lp.fun-current_grad@a))
                           if current_lp.success else np.inf)
            history[-1]["relaxation_gap_upper_estimate"] = current_gap
            if current_gap <= max(1e-5, 1000*tol):
                break
            if not current_lp.success:
                break
        if roots.size:
            points.extend(roots.tolist())
        else:
            break
    assert final is not None
    diag = {"iterations": total_iterations, "exchange_rounds": len(history),
            "objective_refinement_rounds": sum(
                h.get("relaxation_gap_upper_estimate", 0.0) > max(1e-5, 1000*tol)
                for h in history),
            "message": str(final.message), "history": history,
            "raw_lam": lam.tolist(), "raw_rate": float(-final.fun/objective_scale)}
    if not final.success or not np.isfinite(minimum) or minimum < -1e-6:
        return None, "solver_failed", diag
    # Concavity gives f(b) <= f(a) + grad(f(a)) dot (b-a). Maximizing this
    # tangent over the *relaxed finite* polytope provides a numerical upper
    # bound even for the globally feasible family. HiGHS errors are reported.
    g = polynomial_value(z, lam)
    if np.any(g <= 0):
        return None, "invalid_log_domain", diag
    grad = np.mean(X/g[:, None], axis=0)
    lp = linprog(-grad, A_ub=-B, b_ub=(1-floor)/scale,
                 bounds=[(None, None), (None, None), (0, None)], method="highs",
                 options={"dual_feasibility_tolerance": 1e-9,
                          "primal_feasibility_tolerance": 1e-9})
    diag["relaxation_gap_status"] = str(lp.message)
    diag["relaxation_gap_upper_estimate"] = (
        max(0.0, float(-lp.fun-grad@a)) if lp.success else None
    )
    if not lp.success or diag["relaxation_gap_upper_estimate"] > max(1e-5, 1000*tol):
        return None, "optimality_gap_failed", diag
    return lam, "optimal", diag


def _cvxpy_fit(z, K, floor, max_iter, tol, cvxpy_solver):
    import cvxpy as cp
    with np.errstate(over="raise", invalid="raise"):
        X = np.column_stack([np.ones_like(z), z, z*z, z**4])
    Q = cp.Variable((3, 3), symmetric=True)
    # g-floor = [1,z,z²] Q [1,z,z²]^T, Q PSD; Q12=0 removes z³.
    lam = cp.hstack([Q[0, 0]+floor, 2*Q[0, 1], Q[1, 1]+2*Q[0, 2], Q[2, 2]])
    problem = cp.Problem(cp.Maximize(cp.sum(cp.log(X@lam))/z.size),
                         [Q >> 0, Q[1, 2] == 0, lam[0]+lam[2]+K*lam[3] <= 1])
    requested = cvxpy_solver.upper()
    # Independent conic algorithms occasionally fail on the same well-posed
    # formulation. A fallback changes the numerical solver, never the model
    # or the accepted status. Keep every attempt so a recovered run does not
    # erase the original failure. SCS remains subject to coefficient-level
    # all-real certification and conservative repair in fit_polynomial.
    solver_names = [requested] + (["SCS"] if requested == "CLARABEL" else [])
    attempts = []
    for chosen in solver_names:
        if chosen == "CLARABEL":
            options = {"max_iter": max_iter, "tol_gap_abs": max(tol, 1e-9),
                       "tol_gap_rel": max(tol, 1e-9), "tol_feas": max(tol, 1e-9)}
        elif chosen == "SCS":
            # The first-order SCS algorithm needs more, cheaper iterations.
            options = {"eps": 1e-7, "max_iters": max(20000, 200*max_iter),
                       "acceleration_lookback": 10}
        else:
            options = {}
        try:
            problem.solve(solver=chosen, **options)
        except cp.error.SolverError as exc:
            attempts.append({"solver": chosen, "status": "solver_failed",
                             "message": str(exc), "options": options})
            continue
        attempt = {"solver": chosen, "status": str(problem.status),
                   "iterations": problem.solver_stats.num_iters,
                   "solve_time": problem.solver_stats.solve_time, "options": options,
                   "raw_rate": float(problem.value) if problem.value is not None else None}
        attempts.append(attempt)
        if problem.status != "optimal" or lam.value is None:
            continue
        coeff = np.asarray(lam.value).ravel()
        diag = {"message": str(problem.status), "cvxpy_solver": chosen,
                "requested_cvxpy_solver": requested, "attempts": attempts,
                "iterations": problem.solver_stats.num_iters,
                "solve_time": problem.solver_stats.solve_time,
                "raw_lam": coeff.tolist(), "raw_rate": float(problem.value),
                "gram_min_eigenvalue": float(np.linalg.eigvalsh(Q.value).min()),
                "gram_matrix": np.asarray(Q.value).tolist()}
        return coeff, "optimal", diag
    last = attempts[-1]
    return None, last["status"], {"message": last.get("message", last["status"]),
                                  "cvxpy_solver": last["solver"],
                                  "requested_cvxpy_solver": requested, "attempts": attempts}


def fit_polynomial(z: Any, K: float = 9.0, *, solver: str = "scipy",
                   positivity_floor: float = 1e-8, max_iter: int = 500,
                   tol: float = 1e-13, max_exchange: int = 40,
                   cvxpy_solver: str = "CLARABEL") -> PolynomialFit:
    """Fit the A1 quartic family to a supplied sample.

    ``rate`` is the training mean log factor. Evaluate ``lam`` on a fresh
    sample using :func:`evaluate_rate`. The floor makes the optimized family
    slightly smaller than the nonnegative family in the mathematical task.

    Nonoptimal solver statuses and failed certification produce a failed
    result with NaN rate/coefficients; malformed inputs raise exceptions.
    """
    z = _array(z)
    K = _k_value(K)
    if not np.isfinite(positivity_floor) or not 0 < positivity_floor < 1:
        raise ValueError("positivity_floor must be in (0,1).")
    if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not isinstance(max_exchange, int) or isinstance(max_exchange, bool) or max_exchange < 1:
        raise ValueError("max_exchange must be a positive integer.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite.")
    if solver not in {"scipy", "cvxpy"}:
        raise ValueError("solver must be 'scipy' or 'cvxpy'.")
    if K == 1:
        if not np.isin(z, [-1., 1.]).all():
            return _failed(K, z.size, positivity_floor, solver, "unbounded",
                           {"message": "K=1 forces null support {-1,+1}; the sample objective "
                            "is unbounded when any residual is outside that support."})
        # Exact bounded support special case. The two values sum to two.
        f = positivity_floor
        gp = np.clip(2*np.mean(z == 1), f, 2-f)
        u, v = np.sqrt((gp-f)/(1-f)), np.sqrt((2-gp-f)/(1-f))
        A, B = (u+v)/2, (u-v)/2
        lam = np.asarray([f+(1-f)*A*A, 2*(1-f)*A*B, (1-f)*B*B, 0.])
        status, diag = "optimal", {"message": "Analytic K=1 support solution."}
    else:
        if solver == "scipy":
            lam, status, diag = _scipy_fit(z, K, positivity_floor, max_iter, tol, max_exchange)
            if status == "optimality_gap_failed" and tol >= 1e-14:
                first_attempt = {"status": status, "message": diag.get("message"),
                                 "gap": diag.get("relaxation_gap_upper_estimate")}
                lam, status, diag = _scipy_fit(
                    z, K, positivity_floor, max_iter, tol/10, max_exchange
                )
                diag["precision_refinement"] = first_attempt
        else:
            lam, status, diag = _cvxpy_fit(z, K, positivity_floor, max_iter, tol, cvxpy_solver)
        if lam is None:
            return _failed(K, z.size, positivity_floor, solver, status, diag)
    try:
        raw_rate = evaluate_rate(z, lam).mean
        lam, repair, report = _roundoff_repair(lam.copy(), K, positivity_floor)
        rate = evaluate_rate(z, lam).mean
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        diag["certification_error"] = str(exc)
        return _failed(K, z.size, positivity_floor, solver, "certification_failed", diag)
    diag.update(validity=report, repair_max_abs=repair, repair_rate_loss=raw_rate-rate,
                family="quartic_without_cubic", certificate="all_real_critical_points_and_tails")
    if diag.get("relaxation_gap_upper_estimate") is not None:
        diag["returned_rate_gap_upper_estimate"] = max(
            0.0, diag["relaxation_gap_upper_estimate"] + raw_rate-rate
        )
    return PolynomialFit(lam, rate, status, True, solver, K, int(z.size),
                         positivity_floor, diag)


def optimal_poly_rate(z: Any, K: float, **kwargs) -> tuple[float, np.ndarray]:
    """Manual-compatible A1 interface returning ``(training_rate, lam)``.

    A solver failure emits a warning and returns NaNs, so failed runs cannot
    silently enter a result table as an apparently valid fitted factor.
    """
    result = fit_polynomial(z, K, **kwargs)
    if not result.success:
        warnings.warn(f"A1 fit failed: {result.status}: {result.diagnostics.get('message', '')}",
                      RuntimeWarning, stacklevel=2)
    return result.rate, result.lam


@dataclass(frozen=True)
class PolyFactor:
    """Validated fixed polynomial factor with the pathcs factor interface."""
    lam: Any
    K: float = 9.0
    tag: str = "poly"
    _critical: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        coeff = tuple(float(v) for v in _coefficients(self.lam))
        K = _k_value(self.K)
        report = validate_polynomial(coeff, K, tolerance=0.0)
        if not report["valid"]:
            raise ValueError(f"Invalid polynomial factor: {report['reason']}")
        object.__setattr__(self, "lam", coeff)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "_critical", np.asarray(report["critical_points"]))

    @property
    def name(self) -> str:
        return f"{self.tag}{tuple(round(x, 6) for x in self.lam)}"

    def validity_report(self) -> dict:
        return validate_polynomial(self.lam, self.K)

    def log_g(self, z: Any) -> np.ndarray:
        g = polynomial_value(z, self.lam)
        if np.any(g < 0):
            raise FloatingPointError("Negative factor value; refusing to clip an invalid polynomial.")
        with np.errstate(divide="ignore"):
            return np.log(g)

    def log_min(self, zlo: Any, zhi: Any) -> np.ndarray:
        """Conservative numeric lower bound over every supplied finite interval."""
        lo, hi = np.broadcast_arrays(np.asarray(zlo, dtype=float), np.asarray(zhi, dtype=float))
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(lo > hi):
            raise ValueError("Interval endpoints must be finite with zlo<=zhi.")
        lower = np.minimum(polynomial_value(lo, self.lam), polynomial_value(hi, self.lam))
        for root in self._critical:
            lower = np.where((lo <= root) & (root <= hi),
                             np.minimum(lower, polynomial_value(root, self.lam)), lower)
        # Round downward for cancellation in Horner evaluation. Returning
        # -infinity when that bound reaches zero remains conservative.
        absx = np.maximum(np.abs(lo), np.abs(hi))
        l0, l1, l2, l4 = np.abs(self.lam)
        arithmetic_scale = l0+l1*absx+l2*absx**2+l4*absx**4
        lower = lower - 64*np.finfo(float).eps*np.maximum(1.0, arithmetic_scale)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(lower > 0, np.log(np.maximum(lower, 0)), -np.inf)


def monitor_fixed_factors(
    z: ArrayLike,
    factors: Sequence,
    *,
    delta: float = 0.02,
    mixture_weights: ArrayLike | None = None,
    time_index: Sequence[object] | None = None,
    stop_on_reject: bool = False,
    assume_valid: bool = False,
) -> pd.DataFrame:
    """Monitor a fixed mixture of pre-specified residual-factor wealths.

    Each component j accumulates W[j,t]=prod_{s<=t} g_j(z_s). Fixed
    nonnegative weights combine complete wealth processes. This uses the
    package's existing ``savi.compute_log_mixture_e_value`` and
    ``savi.safe_exponentiate`` utilities.

    Every factor must satisfy E[g(Z_t)|past]<=1 under the claimed null and
    be chosen before the monitored observations. A factor fitted on training
    data can monitor a fresh sequence; replaying its own fitted sample does
    not establish an anytime-valid e-process. The function cannot establish
    the observations' conditional moment assumptions.

    Factors with ``validity_report()`` must pass that report. Unknown user
    factors require ``assume_valid=True``, an explicit caller assertion.
    Declared K values must agree. The output's ``moment_bound_K`` is set
    only when every factor declares K; otherwise it is None and factors
    without a declared bound are identified in the metadata.
    """
    z = _array(z)
    delta = validate_probability(delta, name="delta")
    if not isinstance(stop_on_reject, (bool, np.bool_)):
        raise TypeError("stop_on_reject must be Boolean.")
    if not isinstance(assume_valid, (bool, np.bool_)):
        raise TypeError("assume_valid must be Boolean.")
    factors = list(factors)
    if not factors:
        raise ValueError("At least one fixed factor is required.")
    reports = []
    names = []
    columns = []
    declared_bounds = []
    factors_without_K = []
    for factor in factors:
        if not callable(getattr(factor, "log_g", None)):
            raise TypeError("Every factor must implement log_g(z).")
        report_fn = getattr(factor, "validity_report", None)
        if callable(report_fn):
            report = report_fn()
            if not isinstance(report, dict) or not report.get("valid", False):
                raise ValueError(f"Factor validity check failed: {report!r}.")
            reports.append(report)
        elif not assume_valid:
            raise TypeError("Unknown factor lacks validity_report(); supply a certified "
                            "factor or explicitly set assume_valid=True.")
        else:
            reports.append({"valid": None, "reason": "Caller asserted validity."})
        name = str(getattr(factor, "name", type(factor).__name__))
        declared_K = getattr(factor, "K", None)
        if declared_K is not None:
            declared_K = _k_value(declared_K)
            if declared_bounds and declared_K != declared_bounds[0]:
                raise ValueError("All factors with a declared K must use the same "
                                 f"moment bound; got {declared_bounds[0]:g} and {declared_K:g}.")
            declared_bounds.append(declared_K)
        else:
            factors_without_K.append(name)
        log_g = np.asarray(factor.log_g(z), dtype=float)
        if log_g.shape != z.shape:
            raise ValueError(f"{name}.log_g returned {log_g.shape}; expected {z.shape}.")
        if np.any(np.isnan(log_g)) or np.any(np.isposinf(log_g)):
            raise FloatingPointError(f"{name} returned NaN or +infinity log factors.")
        names.append(name)
        columns.append(log_g)

    if mixture_weights is None:
        weights = np.full(len(factors), 1/len(factors))
    else:
        weights = np.asarray(mixture_weights, dtype=float)
        if (weights.ndim != 1 or weights.size != len(factors)
                or not np.all(np.isfinite(weights)) or np.any(weights < 0)
                or not np.isfinite(weights.sum()) or weights.sum() <= 0):
            raise ValueError("mixture_weights must be finite nonnegative weights "
                             "of matching length with a positive finite sum.")
        weights = weights / weights.sum()

    if time_index is not None and len(time_index) != z.size:
        raise ValueError("time_index must have the same length as z.")
    times = list(range(1, z.size+1)) if time_index is None else list(time_index)
    log_factors = np.column_stack(columns)
    log_wealths = np.zeros(len(factors))
    log_threshold = float(-np.log(delta))
    threshold = _savi.safe_exponentiate(log_threshold)
    rejected = False
    records = []
    for i, row in enumerate(log_factors):
        log_wealths += row
        log_e = _savi.compute_log_mixture_e_value(log_wealths, weights)
        e = _savi.safe_exponentiate(log_e)
        crossing = bool(log_e >= log_threshold)
        rejected = rejected or crossing
        records.append({"time": times[i], "step": i+1, "residual": z[i],
                        "e_value": e, "log_e_value": log_e,
                        "crossed_threshold": crossing, "rejected": rejected,
                        "threshold": threshold, "log_threshold": log_threshold})
        if stop_on_reject and rejected:
            break
    out = pd.DataFrame.from_records(records)
    out.attrs.update({"method": "fixed_residual_factor_wealth_mixture", "delta": delta,
                      "factor_names": names, "factor_validity": reports,
                      "moment_bound_K": (declared_bounds[0]
                                         if len(declared_bounds) == len(factors) else None),
                      "factors_without_declared_K": factors_without_K,
                      "mixture_weights": weights.tolist(),
                      "initial_wealth": 1.0, "stop_on_reject": bool(stop_on_reject),
                      "assume_valid": bool(assume_valid),
                      "validity_requires": "Factors chosen before monitored data; "
                      "conditional moment assumptions for the candidate hold."})
    return out
