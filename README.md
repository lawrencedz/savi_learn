# SAVI-LEARN

SAVI-LEARN is a Python research library for adaptive conformal prediction, safe anytime-valid monitoring of prediction-interval coverage, and polynomial e-factor research for candidate location/scale models.

The package is model-agnostic. Predictions can come from random forests, linear models, neural networks, boosting methods, time-series models, or any other model that produces point predictions.

SAVI-LEARN provides tools for:

- Fixed split-conformal prediction intervals
- Adaptive Conformal Inference (ACI)
- SAVI-style anytime-valid undercoverage monitoring
- E-process and betting-based diagnostics
- Coverage and interval-efficiency metrics
- Simulation tools for studying false-alarm rates and detection power
- A1 polynomial e-factor optimization and held-out evidence-rate evaluation
- Fixed-factor monitoring of signed, standardized residuals
- S1 expected-evidence overscale predictions from measured rate curves

> **Status:** SAVI-LEARN is currently experimental research software. APIs may change as the package develops.

## Choose a starting point

| Your goal | Start here |
| --- | --- |
| Create fixed or adaptive intervals from model predictions | [Conformal prediction](#conformal-prediction) and [ACI](#adaptive-conformal-inference) |
| Check whether an interval sequence misses too often | [SAVI undercoverage monitoring](#savi-undercoverage-monitoring) |
| Fit a polynomial factor and monitor residuals | [A1 quick start](#a1-polynomial-e-factors) |
| Evaluate your own residual CSV | [CSV workflow](#evaluate-your-own-csv) or the [A1 notebook](examples/track_a1.ipynb) |
| Explore a predicted scale-ratio boundary from a rate curve | [S1 prediction](#s1-expected-evidence-overscale-prediction) |

## Contents

- [Installation](#installation)
- [Basic workflow](#basic-workflow)
- [Conformal prediction](#conformal-prediction)
- [Adaptive Conformal Inference](#adaptive-conformal-inference)
- [SAVI undercoverage monitoring](#savi-undercoverage-monitoring)
- [A1 polynomial e-factors](#a1-polynomial-e-factors)
- [Evaluate your own CSV](#evaluate-your-own-csv)
- [S1 overscale prediction](#s1-expected-evidence-overscale-prediction)
- [Evaluation metrics](#evaluation-metrics)
- [SAVI simulation](#savi-simulation)
- [Public API](#public-api)
- [Package structure](#package-structure)
- [Statistical scope](#statistical-scope)
- [Examples](#examples)
- [Running tests](#running-tests)
- [License](#license)

---

## Installation

Requires **Python 3.10 or later**. The core dependencies are NumPy, pandas, and SciPy.

Install directly from GitHub:

```bash
python -m pip install git+https://github.com/lawrencedz/savi_learn.git
```

Then import the package or its public functions:

```python
import savi_learn

from savi_learn import (
    absolute_residual_scores,
    fixed_conformal_interval,
    run_adaptive_conformal,
    savi_undercoverage_monitor,
    fit_polynomial,
    PolyFactor,
    monitor_fixed_factors,
    predict_overscale,
)
```

### Work from a local checkout

```bash
git clone https://github.com/lawrencedz/savi_learn.git
cd savi_learn
python -m pip install -e ".[a1]"
```

If you already have the repository, run the install command from its root folder.

| Install option | Included tools |
| --- | --- |
| Base package | Conformal prediction, coverage monitoring, polynomial optimization with SciPy, and S1 prediction |
| `.[a1]` | Matplotlib and ipykernel for the A1 notebook |
| `.[reference]` | CVXPY for the optional sum-of-squares polynomial solver |
| `.[examples]` | Dependencies for the broader examples, including scikit-learn, yfinance, and Jupyter |
| `.[dev]` | pytest, coverage tools, and Ruff |

For development with the example notebooks:

```bash
python -m pip install -e ".[dev,examples,a1]"
```

For the optional CVXPY reference solver:

```bash
python -m pip install -e ".[reference]"
```

The default A1 solver uses SciPy and does not require CVXPY.

---

## Basic Workflow

Fit a prediction model, use separate calibration observations to calculate residual scores, and construct fixed or adaptive conformal intervals. After each outcome is observed, record whether its interval covered it. Pass that coverage sequence to the SAVI undercoverage monitor and summarize the results.

The A1 workflow instead uses signed, standardized residuals directly; its complete example appears in [A1: Polynomial E-Factors](#a1-polynomial-e-factors).

For example:

```python
from savi_learn import (
    absolute_residual_scores,
    run_adaptive_conformal,
    savi_undercoverage_monitor,
    summarize_method,
)

# Predictions from any model
cal_pred = model.predict(X_cal)
test_pred = model.predict(X_test)

# Build calibration scores
cal_scores = absolute_residual_scores(
    y_true=y_cal,
    y_pred=cal_pred,
)

# Run Adaptive Conformal Inference
aci = run_adaptive_conformal(
    y_true=y_test,
    y_pred=test_pred,
    initial_scores=cal_scores,
    alpha=0.10,
    gamma=0.005,
    window=250,
)

# Monitor interval coverage with SAVI
savi = savi_undercoverage_monitor(
    covered=aci["covered"],
    target_miscoverage=0.10,
    alpha_test=0.05,
)

# Summarize results (requires finite interval bounds; see Evaluation Metrics)
summary = summarize_method(
    "Adaptive conformal",
    y_true=y_test,
    lower=aci["lower"],
    upper=aci["upper"],
    target_coverage=0.90,
    savi_results=savi,
)

print(summary)
```

---

## Conformal Prediction

### `absolute_residual_scores`

Computes absolute-residual nonconformity scores.

For observation $Y_i$ and prediction $\hat Y_i$:

$$
S_i = |Y_i - \hat Y_i|
$$

Larger scores correspond to larger prediction errors.

#### Usage

```python
from savi_learn import absolute_residual_scores

scores = absolute_residual_scores(
    y_true=y_cal,
    y_pred=cal_pred,
)
```

#### Returns

A NumPy array containing one absolute residual for each observation.

---

### `finite_sample_conformal_quantile`

Computes the finite-sample split-conformal quantile.

For n calibration scores and target miscoverage level $\alpha$, SAVI-LEARN selects rank

$$
k =
\left\lceil
(n+1)(1-\alpha)
\right\rceil
$$

and uses the corresponding ordered calibration score:

$$
q = S_{(k)}
$$

where $S_{(k)}$ is the k-th smallest calibration score.

For example:

```text
alpha = 0.10
```

corresponds to a target coverage of:

$$
1-\alpha = 0.90
$$

#### Usage

```python
from savi_learn import finite_sample_conformal_quantile

q = finite_sample_conformal_quantile(
    scores=cal_scores,
    alpha=0.10,
    on_unattainable="raise",
)
```

#### `on_unattainable`

If the requested finite-sample rank cannot be obtained with the available calibration sample:

```python
on_unattainable="raise"
```

raises an error.

```python
on_unattainable="infinite"
```

returns an infinite conformal radius.

```python
on_unattainable="max"
```

uses the largest observed calibration score and issues a warning.

---

### `fixed_conformal_interval`

Constructs symmetric fixed split-conformal prediction intervals.

For point prediction $\hat Y_t$ and conformal radius $q$:

$$
C_t =
[
\hat Y_t-q,
\hat Y_t+q
]
$$

The interval width is:

$$
W_t = 2q
$$

#### Usage

```python
from savi_learn import fixed_conformal_interval

fixed = fixed_conformal_interval(
    y_pred=test_pred,
    calibration_scores=cal_scores,
    alpha=0.10,
)
```

#### Returns

A pandas DataFrame containing:

```text
y_pred
lower
upper
q
width
```

---

## Adaptive Conformal Inference

### `run_adaptive_conformal`

Runs a practical clipped Adaptive Conformal Inference procedure over a sequential observed test stream.

At time $t$, the currently available score pool $\mathcal S_{t-1}$, excluding the current residual, is used to obtain a conformal radius:

$$
q_t = Q_{1-\alpha_t}(\mathcal S_{t-1})
$$

The prediction interval is:

$$
C_t =
[
\hat Y_t-q_t,
\hat Y_t+q_t
]
$$

After the true outcome is observed, define:

$$
E_t =
\mathbf{1}
\{
Y_t \notin C_t
\}
$$

so that:

$$
E_t = 0
\quad \text{if covered}
$$

and:

$$
E_t = 1
\quad \text{if missed}
$$

ACI then updates the adaptive miscoverage level:

$$
\alpha_{t+1} = \operatorname{clip}\!\left(\alpha_t + \gamma(\alpha - E_t),\alpha_{\min},\alpha_{\max}\right)
$$

where:

- $\alpha$ is the desired long-run miscoverage level
- $\alpha_t$ is the current adaptive miscoverage value
- $\gamma$ is the learning rate
- $E_t$ indicates whether the current interval missed

#### When an interval misses

If:

$$
E_t=1
$$

then the next adaptive level $\alpha_{t+1}$ decreases unless it is already constrained by the lower clipping bound.

A smaller $\alpha_t$ implies a higher conformal quantile, so future intervals tend to become wider.

#### When an interval covers

If:

$$
E_t=0
$$

then the next adaptive level $\alpha_{t+1}$ increases slightly unless it is already constrained by the upper clipping bound.

A larger $\alpha_t$ generally leads to a smaller conformal quantile and narrower future intervals.

After the current interval is evaluated, the new residual score is:

$$
S_t =
|Y_t-\hat Y_t|
$$

and can be added to the future calibration-score pool.

#### Usage

```python
from savi_learn import run_adaptive_conformal

aci = run_adaptive_conformal(
    y_true=y_test,
    y_pred=test_pred,
    initial_scores=cal_scores,
    alpha=0.10,
    gamma=0.005,
    initial_alpha=None,
    window=250,
    alpha_min=0.001,
    alpha_max=0.999,
    update_scores=True,
    on_unattainable="infinite",
    time_index=None,
)
```

#### Main Parameters

##### `alpha`

Target miscoverage.

```python
alpha=0.10
```

means target coverage:

$$
1-\alpha=0.90
$$

##### `gamma`

ACI learning rate.

Smaller values produce slower, more stable adaptation.

Larger values make the procedure react more aggressively to recent misses or coverage.

##### `window`

```python
window=None
```

uses all available residual scores.

```python
window=250
```

uses only the most recent 250 scores.

##### `alpha_min`, `alpha_max`

Practical clipping bounds that prevent the adaptive alpha from reaching extreme numerical values.

##### `update_scores`

If:

```python
update_scores=True
```

each newly observed residual is added to the future score pool.

#### Returns

The returned DataFrame contains:

```text
time
step
y_true
y_pred
lower
upper
alpha_t
alpha_next
q_t
score
error
covered
width
calibration_size
cumulative_coverage
cumulative_miscoverage
```

#### Important

The current `run_adaptive_conformal` function is a **batch/replay interface**.

The complete `y_true` sequence is supplied so that a historical sequence can be replayed sequentially.

At each time $t$, however, the current residual is added only after the interval at time $t$ has already been evaluated.

---

## SAVI Undercoverage Monitoring

SAVI monitoring does not create prediction intervals.

Instead, it monitors an existing sequence of intervals to determine whether there is accumulating evidence that they are missing too often.

---

### `make_lambda_grid`

Constructs SAVI betting parameters from interpretable alternative miss probabilities.

Let:

$$
p_0
$$

be the target miscoverage probability.

For an alternative miss probability:

$$
q > p_0
$$

the corresponding betting parameter is:

$$
\lambda = \frac{q-p_0}{p_0(1-p_0)}
$$

#### Example

If:

$$
p_0=0.10
$$

and:

$$
q=0.20
$$

then:

$$
\lambda = \frac{0.20-0.10} {0.10(0.90)} \approx1.111
$$

#### Usage

```python
from savi_learn import make_lambda_grid

lambda_grid, alternative_grid = make_lambda_grid(
    target_miscoverage=0.10,
    grid_size=50,
)
```

#### Returns

```text
lambda_grid
alternative_grid
```

Each lambda therefore corresponds to an interpretable possible degree of undercoverage.

---

### `compute_savi_betting_factors`

Computes the one-step SAVI betting factor.

Define:

$$
E_t = \begin{cases} 1, & \text{interval miss} \\ 
0, & \text{interval cover} 
\end{cases}
$$

For target miss probability $p_0$ and betting parameter $\lambda$:

$$
F_t(\lambda) = 1+\lambda(E_t-p_0)
$$

#### Miss

If:

$$
E_t=1
$$

the wealth of a strategy betting on undercoverage generally increases.

#### Coverage

If:

$$
E_t=0
$$

its wealth decreases when $\lambda>0$ and remains unchanged when $\lambda=0$.

#### Usage

```python
from savi_learn import compute_savi_betting_factors

factors = compute_savi_betting_factors(
    error_t=1,
    lambda_grid=lambda_grid,
    target_miscoverage=0.10,
)
```

The current implementation requires:

$$ 0 \leq \lambda < \frac{1}{p_0}
$$

---

### `compute_log_mixture_e_value`

Combines multiple SAVI betting strategies into one mixture e-value.

For strategy $j$, cumulative wealth is:

$$
W_{j,t} = \prod_{s=1}^{t} [1+\lambda_j(E_s-p_0)]
$$

Let fixed mixture weights satisfy:

$$
w_j \geq 0
$$

and:

$$
\sum_j w_j = 1
$$

The mixture e-value is:

$$
\mathcal{E}_t = \sum_{j=1}^{m} w_j W_{j,t}
$$

SAVI-LEARN calculates this in log space:

$$
\log \mathcal{E}_t = \log \left(\sum_j w_j e^{\log W_{j,t}} \right)
$$

using a log-sum-exp calculation.

This avoids numerical overflow when the e-process becomes extremely large.

#### Usage

```python
from savi_learn import compute_log_mixture_e_value

log_e_value = compute_log_mixture_e_value(
    log_wealths=log_wealths,
    mixture_weights=None,
)
```

If `mixture_weights=None`, equal weights are used. Supplied nonnegative weights with a positive finite sum are normalized by the function.

---

### `safe_exponentiate`

Converts a log e-value to the ordinary e-value scale:

$$
\mathcal{E} = e^{\log \mathcal{E}}
$$

without causing numerical overflow.

#### Usage

```python
from savi_learn import safe_exponentiate

e_value = safe_exponentiate(log_e_value)
```

If the raw e-value is too large for floating-point arithmetic, the function returns:

```python
np.inf
```

The log e-value remains available and should generally be preferred for calculations involving very strong evidence.

---

### `savi_undercoverage_monitor`

This is the main SAVI monitoring function.

The input is a sequential coverage stream:

```text
True  = interval covered
False = interval missed
```

Internally:

$$
E_t = 1-\text{covered}_t
$$

so that:

$$
E_t=1
$$

means a miss.

---

#### Formal Null

Let $p_0$ denote target miscoverage.

The formal anytime-valid interpretation requires:

$$
P(
E_t=1
\mid
\mathcal{F}_{t-1}
)
\leq
p_0
$$

where:

$$
\mathcal{F}_{t-1}
$$

represents the information available before time $t$.

This is stronger than simply requiring the final empirical miss rate to be below $p_0$.

---

#### SAVI Threshold

Let:

```python
alpha_test=0.05
```

The raw e-value rejection threshold is:

$$
\frac{1}{\alpha_{\text{test}}}
$$

Therefore:

$$
\frac{1}{0.05}=20
$$

The implementation performs this comparison in log space:

$$
\log\mathcal{E}_t
\geq
\log
\left(
\frac{1}{\alpha_{\text{test}}}
\right)
$$

For `alpha_test=0.05`:

$$
\log(20)\approx2.996
$$

---

#### Usage

```python
from savi_learn import savi_undercoverage_monitor

savi = savi_undercoverage_monitor(
    covered=covered,
    target_miscoverage=0.10,
    alpha_test=0.05,
    lambda_grid=None,
    mixture_weights=None,
    grid_size=50,
    alternative_min=None,
    alternative_max=None,
    stop_on_reject=False,
    time_index=None,
)
```

#### Main Parameters

##### `covered`

Sequential Boolean or binary coverage sequence.

##### `target_miscoverage`

The target conditional miss probability $p_0$.

##### `alpha_test`

The false-alarm level for the anytime-valid sequential test.

This is different from the conformal `alpha`.

##### `lambda_grid`

Optional user-defined SAVI betting parameters.

##### `mixture_weights`

Optional fixed weights for the betting strategies.

##### `grid_size`

Number of automatically generated lambda strategies.

##### `stop_on_reject`

If:

```python
stop_on_reject=True
```

the returned sequence terminates at the first rejection.

---

#### Returns

The SAVI DataFrame contains:

```text
time
step
covered
error
cumulative_miscoverage
e_value
log_e_value
crossed_threshold
rejected
threshold
log_threshold
```

#### `crossed_threshold`

Indicates whether the e-process is currently at or above its rejection threshold.

#### `rejected`

Indicates whether the process has **ever** crossed the threshold.

Once `rejected=True`, it remains `True`.

> Failure to reject should not be interpreted as proof of valid conditional coverage. It means only that this SAVI monitor did not accumulate sufficient evidence to reject its null.

---

## A1: Polynomial E-Factors

A1 fits polynomial betting factors to signed, standardized residuals. Use it to study evidence against a candidate location/scale model, evaluate log-evidence rates, and monitor a fresh residual stream.

For a candidate location $\mu_t$ and positive scale $\sigma_t$, supply:

$$
Z_t = \frac{Y_t-\mu_t}{\sigma_t}.
$$

These are **signed residuals**, unlike the absolute scores used by the conformal functions. The library does not fit the prediction model, standardize raw data, or estimate the moment bound `K` for you.

### Quick start: fit, evaluate, and monitor

This complete example uses independent samples for fitting, rate evaluation, and monitoring. The simulated residuals have standard deviation $0.5$, representing a candidate scale twice the true scale, so the example is under an alternative to the variance-one null.

```python
import numpy as np

from savi_learn import (
    PolyFactor,
    evaluate_rate,
    fit_polynomial,
    monitor_fixed_factors,
)

rng = np.random.default_rng(42)
K = 9.0

z_fit = rng.normal(size=2_000) / 2
z_eval = rng.normal(size=2_000) / 2
z_monitor = rng.normal(size=500) / 2

fit = fit_polynomial(z_fit, K)
if not fit.success:
    raise RuntimeError(f"{fit.status}: {fit.diagnostics}")

held_out = evaluate_rate(z_eval, fit.lam)
print("Coefficients [lambda0, lambda1, lambda2, lambda4]:", fit.lam)
print(f"Training rate: {fit.rate:.4f}")
print(f"Held-out rate: {held_out.mean:.4f} (iid SE {held_out.se:.4f})")

factor = PolyFactor(fit.lam, K)
trace = monitor_fixed_factors(z_monitor, [factor], delta=0.05)
print(trace[["step", "e_value", "crossed_threshold", "rejected"]].tail())
```

Fitting and monitoring are separate operations. Choose the coefficients and mixture weights before observing the monitored stream. Replaying a fitted factor on its own fitting sample does not establish an anytime-valid e-process.

### Polynomial family and moment assumptions

The fitted family is:

$$
g_\lambda(z)=\lambda_0+\lambda_1z+\lambda_2z^2+\lambda_4z^4.
$$

The coefficient array always uses the order:

```text
[lambda0, lambda1, lambda2, lambda4]
```

There is no cubic coefficient. The sufficient validity conditions are:

$$
g_\lambda(z)\geq0\quad\text{for every }z\in\mathbb R,\qquad
\lambda_4\geq0,\qquad
\lambda_0+\lambda_2+K\lambda_4\leq1.
$$

Under the sequential null,

$$
\mathbb E[Z_t\mid\mathcal F_{t-1}]=0,\qquad
\mathbb E[Z_t^2\mid\mathcal F_{t-1}]=1,\qquad
\mathbb E[Z_t^4\mid\mathcal F_{t-1}]\leq K,
$$

these conditions imply $\mathbb E[g_\lambda(Z_t)\mid\mathcal F_{t-1}]\leq1$. The second-moment condition is **equality**, because $\lambda_2$ may be negative.

`K` is a declared fourth-moment bound for the candidate-standardized null residuals. For mean-zero, variance-one residuals, this is a bound on Pearson kurtosis, not excess kurtosis. It must be finite and at least one. It is not the sample kurtosis of the fitting data. Keep the same declared moment class when comparing candidate scales.

### `fit_polynomial`

Fits the quartic coefficients by maximizing the empirical mean log factor:

$$
\widehat\rho_{\mathrm{fit}}(\lambda)
=\frac{1}{n_{\mathrm{fit}}}\sum_{i=1}^{n_{\mathrm{fit}}}\log g_\lambda(z_i).
$$

```python
fit = fit_polynomial(
    z_fit,
    K=9.0,
    solver="scipy",
    positivity_floor=1e-8,
    max_iter=500,
    tol=1e-13,
    max_exchange=40,
    cvxpy_solver="CLARABEL",
)
```

The default SciPy route solves a constrained optimization problem, adds critical points as needed, and checks global nonnegativity using real critical points and the tails. The positive numerical floor makes the search family slightly smaller than the nonnegative mathematical family.

For an independent sum-of-squares formulation, install the optional `reference` extra and use `solver="cvxpy"`. The default conic solver is CLARABEL, with an SCS fallback when needed. Solver attempts and numerical checks are retained in `fit.diagnostics`.

Both routes optimize this quartic family. They do not optimize over every possible valid e-factor. The validity checks are floating-point numerical checks, not formal interval-arithmetic proofs.

#### `PolynomialFit`

| Attribute | Meaning |
| --- | --- |
| `lam` | Four fitted coefficients in the order shown above |
| `rate` | Mean log factor on the fitting sample |
| `success` | Whether optimization and numerical validity checks succeeded |
| `status` | Solver/result status |
| `solver`, `K`, `n_fit` | Solver route, declared moment bound, and fitting sample size |
| `positivity_floor` | Requested positive numerical floor |
| `diagnostics` | Validity report, solver details, and any conservative coefficient repair |

Use `fit.to_dict()` for a dictionary representation. Always check `fit.success` before using its coefficients. Failed numerical fits return a result with NaN coefficients and rate; invalid inputs raise exceptions. A missing optional CVXPY installation raises an import error.

The special case `K=1` forces the null residuals to lie in $\{-1,+1\}$. A fitting sample outside that support produces an `"unbounded"` result.

### `optimal_poly_rate`

A compact interface returning only the training rate and coefficients:

```python
from savi_learn import optimal_poly_rate

training_rate, lam = optimal_poly_rate(z_fit, K=9.0)
```

Additional keyword arguments are passed to `fit_polynomial`. A failed fit emits a `RuntimeWarning` and returns NaNs. Use `fit_polynomial` when recording diagnostics or handling failures explicitly.

The returned rate is optimized on the fitting sample. It is not an independently measured population rate.

### `evaluate_rate` and `RateEstimate`

Evaluate already-chosen coefficients on fresh observations:

```python
from savi_learn import evaluate_rate

estimate = evaluate_rate(z_eval, fit.lam)
print(estimate.mean, estimate.se, estimate.n)
```

| Attribute | Meaning |
| --- | --- |
| `mean` | Evaluation-sample mean of $\log g_\lambda(Z)$ |
| `rate` | Alias for `mean` |
| `se` | Sample standard deviation of log factors divided by $\sqrt n$ |
| `n` | Number of evaluation observations |

The reported standard error assumes iid evaluation observations. It is not a general uncertainty estimate for dependent time series. Use observations independent of the fitting data for an honest rate assessment.

If any evaluated factor is zero, the result has `mean=-np.inf` and `se=np.nan`. Negative factor values raise an error. The function does not clip factor values or replace global validity checking.

### `validate_polynomial`

Check coefficients against the global nonnegativity and moment-budget conditions:

```python
from savi_learn import validate_polynomial

report = validate_polynomial(fit.lam, K=9.0, tolerance=1e-10)
print(report["valid"])
print(report["global_min"], report["moment_budget"])
```

The returned dictionary contains:

```text
valid, global_min, argmin, moment_budget,
critical_points, reason, tolerance
```

The check considers the whole real line through critical points and tail behavior. Testing a finite grid alone is insufficient. The tolerance permits small arithmetic deviations in the minimum and budget; it never permits a negative quartic leading coefficient.

### `PolyFactor`

Wrap valid coefficients in a fixed factor object:

```python
from savi_learn import PolyFactor

factor = PolyFactor(fit.lam, K=9.0, tag="poly")
log_factors = factor.log_g(z_eval)
validity = factor.validity_report()
```

Construction validates coefficients with zero tolerance and rejects invalid factors. The object exposes:

| Member | Purpose |
| --- | --- |
| `lam`, `K`, `tag`, `name` | Coefficients, moment bound, and identifiers |
| `log_g(z)` | Evaluate $\log g(z)$ |
| `log_min(zlo, zhi)` | Conservative numerical lower bound for the log factor over finite intervals |
| `validity_report()` | Return the polynomial validity report |

`log_min` checks interval endpoints and any enclosed critical points. A zero factor is represented by `-np.inf` in log space.

### `monitor_fixed_factors`

Monitor a fixed mixture of residual-factor wealth processes:

```python
from savi_learn import monitor_fixed_factors

trace = monitor_fixed_factors(
    z_monitor,
    factors=[factor],
    delta=0.02,
    mixture_weights=None,
    time_index=None,
    stop_on_reject=False,
    assume_valid=False,
)
```

For component $j$,

$$
W_{j,t}=\prod_{s=1}^{t}g_j(Z_s),\qquad
\mathcal E_t=\sum_j w_jW_{j,t}.
$$

The function combines complete component wealth processes using the library's existing `compute_log_mixture_e_value` and `safe_exponentiate` utilities. It does not multiply averages of the one-step factors.

Omitted weights are equal. Supplied nonnegative weights must have a positive finite sum and are normalized by the function. Factors and weights must be chosen before the monitored data.

The rejection threshold is $1/\delta$; with `delta=0.02`, it is $50$. The returned DataFrame contains:

```text
time, step, residual, e_value, log_e_value,
crossed_threshold, rejected, threshold, log_threshold
```

- `crossed_threshold` is true when the current e-value is at or above the threshold.
- `rejected` remains true after the first crossing.
- `stop_on_reject=True` ends the returned path at the first rejection.
- The default processes the full stream without resetting wealth after a crossing.

The DataFrame's `attrs` include normalized weights, factor names, validity reports, and the declared moment bound when every factor supplies it.

Custom factors must implement `log_g(z)` and either provide a passing `validity_report()` or be used with `assume_valid=True`. That option is the caller's assertion of validity; it does not prove it or override a failed validity report. All declared `K` values must agree.

**Interpretation:** this monitor tests the candidate residual moment model. A rejection is not, by itself, a violation of ACI's long-run coverage guarantee. Numerical validation of a polynomial also does not verify the observations' conditional moment assumptions.

---

## Evaluate Your Own CSV

The simplest A1 input is a CSV with a numeric column named `z` containing signed, candidate-standardized residuals in observation order:

```csv
z
0.31
-0.72
0.18
-0.44
```

The four rows above illustrate the format. Use your full residual sequence for analysis. Construct each residual as `(y - candidate_location) / candidate_scale`, using a positive scale and predictions/preprocessing that do not use future outcomes.

From the repository root, this complete example fits on the first half and evaluates and monitors the second half:

```python
import numpy as np
import pandas as pd

from savi_learn import PolyFactor, evaluate_rate, fit_polynomial, monitor_fixed_factors

data = pd.read_csv("data/my_residuals.csv")
z = pd.to_numeric(data["z"], errors="raise").to_numpy(dtype=float)
if len(z) < 4 or not np.isfinite(z).all():
    raise ValueError("Provide at least four finite residuals in column 'z'.")

split = len(z) // 2
z_fit, z_eval = z[:split], z[split:]
K = 9.0  # Choose a justified null fourth-moment bound for your model.

fit = fit_polynomial(z_fit, K)
if not fit.success:
    raise RuntimeError(f"{fit.status}: {fit.diagnostics}")

estimate = evaluate_rate(z_eval, fit.lam)
trace = monitor_fixed_factors(z_eval, [PolyFactor(fit.lam, K)], delta=0.02)

print("Held-out mean log factor:", estimate.mean)
print("Ever rejected:", bool(trace["rejected"].iloc[-1]))
trace.to_csv("a1_monitor_results.csv", index=False)
```

This preserves row order and rejects missing or nonfinite residuals instead of silently dropping them. A chronological split prevents the factor from being fitted on its monitored rows; it does not make dependent time-series observations independent. The example therefore does not report an iid standard error for arbitrary CSV data.

### Run the A1 notebook

Open [`examples/track_a1.ipynb`](examples/track_a1.ipynb). From the repository root, install:

```bash
python -m pip install -e ".[a1]"
```

In VS Code, select that Python environment as the notebook kernel and choose **Run All**. The notebook can run from the repository root or the `examples` directory.

In the first code cell, update these settings and keep the imports and repository-root setup:

```python
CSV_PATH = "data/my_residuals.csv"
K = 9.0
DELTA = 0.02
RUN_S1 = False
```

Relative CSV paths start at the repository root; absolute paths are also supported. Leave `CSV_PATH=None` to run the seeded simulated example.

The notebook displays fitted coefficients, training and held-out rates, a log e-value plot, the rejection threshold, and the final monitoring rows. It compares the polynomial with one reconstructed TruncLow reference factor, not a complete reference library. For CSV input it omits the iid Monte Carlo standard errors.

With `RUN_S1=True`, it additionally runs a separate Gaussian S1 demonstration. That section uses its own simulated data and settings; it does not estimate an S1 curve from your CSV.

---

## S1: Expected-Evidence Overscale Prediction

The S1 utilities use a log-evidence rate curve to predict a candidate/true scale-ratio boundary over a finite horizon. They provide an **expected-evidence heuristic**, not a prediction interval, a path confidence-set simulation, or a coverage/width guarantee.

The main inputs are:

| Input | Meaning |
| --- | --- |
| `r` or `ratios` | Candidate scale divided by true scale, at least one |
| `rate_fn` | Expected or estimated log-evidence rate as a function of scale ratio |
| `v` | Nonnegative log-scale drift rate in the S1 approximation |
| `K` | Moment bound used when constructing the rate curve |
| `delta` | Test level, giving log threshold $\log(1/\delta)$ |
| `T` | Positive horizon; default `1000` |

### `RateCurve`

Construct a rate curve from a table of scale ratios and rates:

```python
import numpy as np
from savi_learn import RateCurve, predict_overscale

# Illustrative rates, not empirical benchmark results.
# Replace these with independently evaluated rates for data analysis.
curve = RateCurve(
    ratios=np.array([1.0, 1.5, 2.0, 4.0]),
    rates=np.array([0.0, 0.02, 0.08, 0.25]),
    K=9.0,
    label="Illustrative rate curve",
)

prediction = predict_overscale(
    v=0.0025,
    K=9.0,
    delta=0.02,
    rate_fn=curve,
    T=1000,
)

print(prediction.status, prediction.ratio)
print(prediction.warnings)
```

Ratios must be strictly increasing and at least one. Both arrays must be finite, one-dimensional, equally sized, and contain at least two points. The prediction functions require the curve to include ratio $1$.

`RateCurve` interpolates linearly in **log ratio**. It does not extrapolate, remove negative rates, impose monotonicity, or force the rate at ratio $1$ to zero.

| Member | Purpose |
| --- | --- |
| `curve(ratio)` | Interpolated rate at a scale ratio |
| `at_log_ratio(log_r)` | Interpolated rate at a log ratio |
| `integral_log(lo, hi)` | Integral of the interpolant between log-ratio bounds |
| `ratios`, `rates`, `K`, `label` | Stored rate table and metadata |
| `r_min`, `r_max` | Measured domain |
| `is_monotone`, `is_nonnegative` | Diagnostics for the supplied rate table |
| `to_dict()` | Dictionary representation |

Queries outside the measured domain raise `PredictionDomainError`. Measure a wider rate grid when necessary.

### `accumulated_evidence`

For $v>0$, the implementation computes:

$$
E_v(r)=
\frac{1}{v}
\int_{\max(0,\log r-vT)}^{\log r}\rho(e^u)\,du.
$$

For $v=0$, it uses:

$$
E_0(r)=T\rho(r).
$$

```python
from savi_learn import accumulated_evidence

evidence = accumulated_evidence(r=2.0, v=0.0025, rate_fn=curve, T=1000)
```

The returned scalar is accumulated expected **log** evidence in the approximation, not the observed e-value of a monitored stream.

The "wait at truth, then climb" interpretation assumes a nonnegative, nondecreasing optimal rate with $\rho(1)=0$. The API preserves the supplied rates and reports relevant diagnostics instead of imposing those properties.

### `predict_overscale` and `OverscalePrediction`

Search for the last surviving boundary below the threshold $\log(1/\delta)$:

```python
prediction = predict_overscale(
    v=0.0025,
    K=9.0,
    delta=0.02,
    rate_fn=curve,
    T=1000,
    r_max=None,
    search_points=2049,
)

print(prediction.to_dict())
```

A `RateCurve` supplies its own maximum ratio. A generic callable requires an explicit `r_max` and uses an approximate finite search grid. The search for a `RateCurve` considers all crossings of its piecewise-linear log-ratio interpolant.

The supplied `K` must match the curve's declared `K`. With a nonmonotone curve there can be multiple crossings, so the reported boundary need not be the first crossing.

| `status` | Meaning |
| --- | --- |
| `"ok"` | Resolved boundary inside the measured domain; `ratio` is a float |
| `"right_censored"` | Below-threshold candidates reach the largest measured ratio; `ratio=None` |
| `"boundary_at_domain_edge"` | Boundary reaches the domain edge and needs a wider grid; `ratio=None` |
| `"no_surviving_domain"` | No below-threshold interval in the searched domain; `ratio=None` |

`OverscalePrediction` stores `status`, `ratio`, `right_censored`, the inputs and domain, `log_threshold`, `evidence_at_r_max`, all detected `crossings`, rate diagnostics, `root_search`, `warnings`, and `interpretation`. Use `to_dict()` to record the full result.

An unresolved result is not evidence that no boundary exists outside the supplied rate domain.

### `predict_overscale_ratio` and `PredictionDomainError`

For callers that only need a scalar:

```python
from savi_learn import PredictionDomainError, predict_overscale_ratio

try:
    ratio = predict_overscale_ratio(
        v=0.0025, K=9.0, delta=0.02, rate_fn=curve, T=1000
    )
    print(ratio)
except PredictionDomainError as exc:
    print(exc)
```

This wrapper accepts the same arguments as `predict_overscale`. It returns a ratio only for an `"ok"` result; unresolved predictions raise `PredictionDomainError`, a subclass of `ValueError`.

The A1 notebook preserves its raw measured rates separately. For its synthetic S1 prediction only, it explicitly floors rates at zero and anchors the rate at $r=1$ to zero. Those are visible notebook preprocessing choices, not automatic behavior of `RateCurve`.

---


## Evaluation Metrics

> **Finite-bound requirement:** the current width, interval-score, and summary functions require finite interval bounds. A conformal run using `on_unattainable="infinite"` can return infinite bounds when calibration is insufficient for a requested quantile; in that case these metrics raise an error. The coverage indicators and SAVI undercoverage monitor can still be used.

### `coverage_rate`

Computes empirical coverage.

For coverage indicators $C_t$:

$$
\widehat{\mathrm{Coverage}} = \frac{1}{n} \sum_{t=1}^{n} C_t
$$

#### Usage

```python
from savi_learn import coverage_rate

coverage = coverage_rate(
    aci["covered"]
)
```

---

### `interval_widths`

Computes individual interval widths.

For interval:

$$
[L_t,U_t]
$$

the width is:

$$
W_t=U_t-L_t
$$

#### Usage

```python
from savi_learn import interval_widths

widths = interval_widths(
    lower=aci["lower"],
    upper=aci["upper"],
)
```

The function raises an error if any lower bound exceeds its upper bound.

---

### `average_interval_width`

Computes average interval width:

$$
\bar W = \frac{1}{n} \sum_{t=1}^{n}(U_t-L_t)
$$

#### Usage

```python
from savi_learn import average_interval_width

avg_width = average_interval_width(
    lower=aci["lower"],
    upper=aci["upper"],
)
```

Among methods with acceptable calibration, narrower intervals are generally preferable.

---

### `rolling_coverage`

Computes empirical coverage over a moving window.

For window length $w$:

$$
RC_t = \frac{1}{w} \sum_{s=t-w+1}^{t} C_s
$$

#### Usage

```python
from savi_learn import rolling_coverage

rolling = rolling_coverage(
    covered=aci["covered"],
    window=250,
)
```

The result is NaN until a full window is available. Rolling coverage can reveal local periods of undercoverage that are hidden by the final overall coverage rate.

---

### `interval_score`

Scores interval quality by combining interval width with penalties for misses.

Lower scores are better.

For true outcome $Y$, interval $[L,U]$, and miscoverage level $\alpha$:

$$
IS_\alpha(L,U;Y) = (U-L) + \frac{2}{\alpha} (L-Y) \mathbf{1}\{Y<L\} + \frac{2}{\alpha} (Y-U) \mathbf{1}\{Y>U\}
$$

If the interval covers $Y$, the score is simply its width.

If the interval misses, an additional penalty is added based on how far the observation fell outside the interval.

#### Usage

```python
from savi_learn import interval_score

scores = interval_score(
    y_true=y_test,
    lower=aci["lower"],
    upper=aci["upper"],
    alpha=0.10,
)
```

---

### `summarize_method`

Produces a compact summary of one prediction-interval method.

#### Without SAVI

```python
from savi_learn import summarize_method

summary = summarize_method(
    "Adaptive conformal",
    y_true=y_test,
    lower=aci["lower"],
    upper=aci["upper"],
    target_coverage=0.90,
)
```

Returns metrics including:

```text
Target Coverage
Empirical Coverage
Empirical Miscoverage
Average Width
Median Width
Mean Interval Score
```

#### With SAVI

```python
summary = summarize_method(
    "Adaptive conformal",
    y_true=y_test,
    lower=aci["lower"],
    upper=aci["upper"],
    target_coverage=0.90,
    savi_results=savi,
)
```

This additionally reports:

```text
Final SAVI Log E-value
Maximum SAVI Log E-value
SAVI Log Threshold
SAVI Flagged Undercoverage
First SAVI Flag Time
```

---

### `comparison_table`

Combines multiple method summaries into one DataFrame.

#### Usage

```python
from savi_learn import comparison_table

comparison = comparison_table(
    fixed_summary,
    aci_summary,
)

print(comparison)
```

This is useful for comparing calibration, interval width, interval scores, and SAVI results across methods.

---

## SAVI Simulation

### `simulate_savi_operating_characteristics`

Simulates SAVI behavior under a known true miss probability.

Errors are generated as:

$$
E_t
\overset{iid}{\sim}
\mathrm{Bernoulli}(p)
$$

where $p$ is the supplied `miss_probability`.

#### Example under the null

```python
from savi_learn import simulate_savi_operating_characteristics

result = simulate_savi_operating_characteristics(
    miss_probability=0.10,
    target_miscoverage=0.10,
    alpha_test=0.05,
    n_simulations=5000,
    horizon=500,
    random_state=42,
)
```

#### Example under undercoverage

```python
result = simulate_savi_operating_characteristics(
    miss_probability=0.20,
    target_miscoverage=0.10,
    alpha_test=0.05,
    n_simulations=5000,
    horizon=500,
    random_state=42,
)
```

#### Returns

```text
True Miss Probability
Target Miss Probability
SAVI Test Level
Number of Simulations
Horizon
Ever-Flag Rate
Mean First Flag Time
Median First Flag Time
```

This can be used to study:

- false-alarm behavior
- statistical power
- first-flag times among runs that reject within the horizon

Mean and median first-flag times are calculated only among simulations that reject within the horizon; they are NaN if no run rejects. The stated miss probability applies from the start, so these are not post-change detection-delay estimates.

The simulation is an implementation and operating-characteristic check. It does **not** replace the theoretical anytime-valid argument and assumes independent Bernoulli misses.

---

### `simulate_savi_grid`

Runs the same simulation over several true miss probabilities.

#### Usage

```python
from savi_learn import simulate_savi_grid

results = simulate_savi_grid(
    miss_probabilities=[
        0.05,
        0.10,
        0.12,
        0.15,
        0.20,
        0.30,
    ],
    target_miscoverage=0.10,
    alpha_test=0.05,
    n_simulations=5000,
    horizon=500,
    random_state=42,
)

print(results)
```

This makes it easy to compare detection probabilities and conditional first-flag times as true undercoverage becomes more severe.

---

## Public API

All 32 names below can be imported directly from `savi_learn`.

| Area | Function or class | Description |
| --- | --- | --- |
| Conformal | `absolute_residual_scores` | Absolute-residual conformal scores |
| Conformal | `finite_sample_conformal_quantile` | Finite-sample conformal order statistic |
| Conformal | `fixed_conformal_interval` | Fixed symmetric split-conformal intervals |
| Conformal | `run_adaptive_conformal` | Sequential replay of clipped Adaptive Conformal Inference |
| Metrics | `coverage_rate` | Empirical interval coverage |
| Metrics | `interval_widths` | Individual interval widths |
| Metrics | `average_interval_width` | Mean interval width |
| Metrics | `rolling_coverage` | Moving-window empirical coverage |
| Metrics | `interval_score` | Interval width and miscoverage penalties |
| Metrics | `summarize_method` | Calibration, efficiency, and optional monitoring summary |
| Metrics | `comparison_table` | Combine multiple method summaries |
| Coverage monitoring | `make_lambda_grid` | Interpretable SAVI betting parameters |
| Coverage monitoring | `compute_savi_betting_factors` | One-step wealth multipliers |
| Coverage monitoring | `compute_log_mixture_e_value` | Combine log wealths into a mixture log e-value |
| Coverage monitoring | `safe_exponentiate` | Convert a log value to the ordinary scale safely |
| Coverage monitoring | `savi_undercoverage_monitor` | Monitor a Boolean interval-coverage stream |
| Simulation | `simulate_savi_operating_characteristics` | Simulate one true miss probability |
| Simulation | `simulate_savi_grid` | Simulate several true miss probabilities |
| A1 optimization | `fit_polynomial` | Fit a valid quartic and return diagnostics |
| A1 optimization | `optimal_poly_rate` | Compact `(training_rate, lam)` interface |
| A1 optimization | `PolynomialFit` | Fitted coefficients, status, and numerical diagnostics |
| A1 evaluation | `evaluate_rate` | Mean log factor on supplied evaluation observations |
| A1 evaluation | `RateEstimate` | Evaluation mean, iid standard error, and sample size |
| A1 validity | `validate_polynomial` | Numerical global positivity and moment-budget checks |
| A1 monitoring | `PolyFactor` | Validated fixed polynomial factor |
| A1 monitoring | `monitor_fixed_factors` | Monitor a fixed mixture of residual-factor wealths |
| S1 prediction | `RateCurve` | Rate table interpolated in log scale ratio |
| S1 prediction | `accumulated_evidence` | Finite-horizon expected log-evidence approximation |
| S1 prediction | `predict_overscale` | Scale-ratio boundary with status and diagnostics |
| S1 prediction | `predict_overscale_ratio` | Scalar boundary when resolved |
| S1 prediction | `OverscalePrediction` | Structured prediction result |
| S1 prediction | `PredictionDomainError` | Out-of-domain or unresolved scalar prediction |

The exact exports are defined in [`src/savi_learn/__init__.py`](src/savi_learn/__init__.py). Implementation and return-value details are documented in the corresponding source modules below.

---

## Package Structure

| Path | Purpose |
| --- | --- |
| [`src/savi_learn/__init__.py`](src/savi_learn/__init__.py) | Public imports |
| [`src/savi_learn/conformal.py`](src/savi_learn/conformal.py) | Fixed conformal intervals and ACI |
| [`src/savi_learn/savi.py`](src/savi_learn/savi.py) | Coverage-monitoring factors and e-value utilities |
| [`src/savi_learn/polynomial.py`](src/savi_learn/polynomial.py) | A1 fitting, validity, rate evaluation, and residual monitoring |
| [`src/savi_learn/prediction.py`](src/savi_learn/prediction.py) | S1 rate curves and expected-evidence predictions |
| [`src/savi_learn/metrics.py`](src/savi_learn/metrics.py) | Coverage, width, interval-score, and summary functions |
| [`src/savi_learn/simulation.py`](src/savi_learn/simulation.py) | Bernoulli miss-stream simulations |
| [`src/savi_learn/_validation.py`](src/savi_learn/_validation.py) | Internal input-validation helpers |
| [`tests/test_conformal.py`](tests/test_conformal.py) | Conformal and ACI tests |
| [`tests/test_savi.py`](tests/test_savi.py) | Coverage-monitor tests |
| [`tests/test_a1.py`](tests/test_a1.py) | Polynomial, fixed-factor monitoring, and S1 tests |
| [`examples/track_a1.ipynb`](examples/track_a1.ipynb) | Compact A1 simulation/CSV workflow and synthetic S1 demo |
| [`pyproject.toml`](pyproject.toml) | Package metadata and dependency groups |

---

## Statistical Scope

SAVI-LEARN combines methods with different statistical objectives.

### Split Conformal Prediction

Uses calibration nonconformity scores and finite-sample order statistics to construct prediction intervals under the assumptions associated with the chosen conformal procedure.

### Adaptive Conformal Inference

Updates:

$$
\alpha_{t+1} = \operatorname{clip}\!\left(\alpha_t + \gamma(\alpha-E_t),\alpha_{\min},\alpha_{\max}\right)
$$

to dynamically adapt interval calibration during a sequential replay.

### SAVI Monitoring

Tests the sequential conditional undercoverage null:

$$
P(
E_t=1
\mid
\mathcal{F}_{t-1}
)
\leq p_0
$$

using a mixture e-process.

The ACI long-run coverage objective and the SAVI conditional sequential null are related but should **not** be interpreted as identical guarantees.

### A1 Residual Monitoring

Tests a candidate location/scale moment model using globally nonnegative polynomial factors. Its conditional mean, second-moment, and fourth-moment assumptions differ from the Boolean undercoverage null.

A globally valid factor, fixed before monitoring, yields the intended e-process interpretation only when the corresponding conditional null assumptions hold. A CSV and a numerical factor certificate do not establish those assumptions.

### S1 Prediction

Approximates an expected-evidence boundary using a rate curve, drift parameter, horizon, and threshold. It does not construct confidence sets or establish empirical or theoretical interval-width improvements.

Higher held-out log-evidence rates indicate faster average evidence growth for the evaluated distribution. A percentage improvement in evidence rate is not automatically the same percentage improvement in interval width.

---

## Examples

| Notebook | Demonstration |
| --- | --- |
| [`track_a1.ipynb`](examples/track_a1.ipynb) | Fit, evaluate, and monitor simulated or CSV residuals; optional synthetic S1 prediction |
| [`stock_returns_aci.ipynb`](examples/stock_returns_aci.ipynb) | Adaptive conformal prediction for stock returns |
| [`california_housing_savi.ipynb`](examples/california_housing_savi.ipynb) | Coverage monitoring under a structured distribution-shift stress test |
| [`ACI_SAVI_Benchmark.ipynb`](examples/aci_savi_research/ACI_SAVI_Benchmark.ipynb) | Larger ACI/SAVI research benchmark with its own dataset setup |

Start with `track_a1.ipynb` for A1 or use the complete [CSV script](#evaluate-your-own-csv). Raw benchmark datasets are not needed to run the A1 simulated example.

Prediction models in the examples are not part of the core package. You can use your own models and pass predictions, residual scores, intervals, coverage indicators, or signed standardized residuals to the appropriate functions.

---

## Running Tests

Install development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run all tests:

```bash
python -m pytest -v
```

Run only conformal tests:

```bash
python -m pytest tests/test_conformal.py -v
```

Run only SAVI coverage-monitor tests:

```bash
python -m pytest tests/test_savi.py -v
```

Run only the A1 and S1 tests:

```bash
python -m pytest tests/test_a1.py -v
```

To include the optional CVXPY reference-solver checks:

```bash
python -m pip install -e ".[dev,reference]"
python -m pytest tests/test_a1.py -v
```

---

## License

SAVI-LEARN is licensed under the MIT License.
