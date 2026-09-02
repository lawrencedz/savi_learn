# SAVI-LEARN

SAVI-LEARN is a Python research library for adaptive conformal prediction and safe anytime-valid monitoring of prediction-interval coverage.

The package is model-agnostic. Predictions can come from random forests, linear models, neural networks, boosting methods, time-series models, or any other model that produces point predictions.

SAVI-LEARN provides tools for:

- Fixed split-conformal prediction intervals
- Adaptive Conformal Inference (ACI)
- SAVI-style anytime-valid undercoverage monitoring
- E-process and betting-based diagnostics
- Coverage and interval-efficiency metrics
- Simulation tools for studying false-alarm rates and detection power

> **Status:** SAVI-LEARN is currently experimental research software. APIs may change as the package develops.

---

# Installation

SAVI-LEARN is currently installable directly from GitHub:

```bash
python -m pip install git+https://github.com/lawrencedz/savi_learn.git
```

Then:

```python
import savi_learn
```

or import specific functions:

```python
from savi_learn import (
    absolute_residual_scores,
    fixed_conformal_interval,
    run_adaptive_conformal,
    savi_undercoverage_monitor,
)
```

For development:

```bash
git clone https://github.com/lawrencedz/savi_learn.git
cd savi_learn
python -m pip install -e ".[dev,examples]"
```

---

# Basic Workflow

The general SAVI-LEARN workflow is:

```text
Prediction model
       ↓
Point predictions
       ↓
Calibration residual scores
       ↓
Conformal / Adaptive Conformal intervals
       ↓
Covered / missed sequence
       ↓
SAVI undercoverage monitor
       ↓
Metrics and simulation
```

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

# Summarize results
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

# Conformal Prediction

## `absolute_residual_scores`

Computes absolute-residual nonconformity scores.

For observation $Y_i$ and prediction $\hat Y_i$:

$$
S_i = |Y_i - \hat Y_i|
$$

Larger scores correspond to larger prediction errors.

### Usage

```python
from savi_learn import absolute_residual_scores

scores = absolute_residual_scores(
    y_true=y_cal,
    y_pred=cal_pred,
)
```

### Returns

A NumPy array containing one absolute residual for each observation.

---

## `finite_sample_conformal_quantile`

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

### Usage

```python
from savi_learn import finite_sample_conformal_quantile

q = finite_sample_conformal_quantile(
    scores=cal_scores,
    alpha=0.10,
    on_unattainable="raise",
)
```

### `on_unattainable`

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

## `fixed_conformal_interval`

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

### Usage

```python
from savi_learn import fixed_conformal_interval

fixed = fixed_conformal_interval(
    y_pred=test_pred,
    calibration_scores=cal_scores,
    alpha=0.10,
)
```

### Returns

A pandas DataFrame containing:

```text
y_pred
lower
upper
q
width
```

---

# Adaptive Conformal Inference

## `run_adaptive_conformal`

Runs a practical clipped Adaptive Conformal Inference procedure over a sequential observed test stream.

At time t, the currently available residual scores are used to obtain a conformal radius:

$$
q_t = Q_{1-\alpha_t}(S_{t})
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
\alpha_{t+1} = \alpha_t + \gamma(\alpha - E_t)
$$

where:

- $\alpha$ is the desired long-run miscoverage level
- $\alpha_t$ is the current adaptive miscoverage value
- $\gamma$ is the learning rate
- $E_t$ indicates whether the current interval missed

### When an interval misses

If:

$$
E_t=1
$$

then $\alpha_t$ decreases.

A smaller $\alpha_t$ implies a higher conformal quantile, so future intervals tend to become wider.

### When an interval covers

If:

$$
E_t=0
$$

then $\alpha_t$ increases slightly.

A larger $\alpha_t$ generally leads to a smaller conformal quantile and narrower future intervals.

After the current interval is evaluated, the new residual score is:

$$
S_t =
|Y_t-\hat Y_t|
$$

and can be added to the future calibration-score pool.

### Usage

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

### Main Parameters

#### `alpha`

Target miscoverage.

```python
alpha=0.10
```

means target coverage:

$$
1-\alpha=0.90
$$

#### `gamma`

ACI learning rate.

Smaller values produce slower, more stable adaptation.

Larger values make the procedure react more aggressively to recent misses or coverage.

#### `window`

```python
window=None
```

uses all available residual scores.

```python
window=250
```

uses only the most recent 250 scores.

#### `alpha_min`, `alpha_max`

Practical clipping bounds that prevent the adaptive alpha from reaching extreme numerical values.

#### `update_scores`

If:

```python
update_scores=True
```

each newly observed residual is added to the future score pool.

### Returns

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

### Important

The current `run_adaptive_conformal` function is a **batch/replay interface**.

The complete `y_true` sequence is supplied so that a historical sequence can be replayed sequentially.

At each time $t$, however, the current residual is added only after the interval at time $t$ has already been evaluated.

---

# SAVI Undercoverage Monitoring

SAVI monitoring does not create prediction intervals.

Instead, it monitors an existing sequence of intervals to determine whether there is accumulating evidence that they are missing too often.

---

## `make_lambda_grid`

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

### Example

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

### Usage

```python
from savi_learn import make_lambda_grid

lambda_grid, alternative_grid = make_lambda_grid(
    target_miscoverage=0.10,
    grid_size=50,
)
```

### Returns

```text
lambda_grid
alternative_grid
```

Each lambda therefore corresponds to an interpretable possible degree of undercoverage.

---

## `compute_savi_betting_factors`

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

### Miss

If:

$$
E_t=1
$$

the wealth of a strategy betting on undercoverage generally increases.

### Coverage

If:

$$
E_t=0
$$

its wealth decreases.

### Usage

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

## `compute_log_mixture_e_value`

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

### Usage

```python
from savi_learn import compute_log_mixture_e_value

log_e_value = compute_log_mixture_e_value(
    log_wealths=log_wealths,
    mixture_weights=None,
)
```

If `mixture_weights=None`, equal weights are used.

---

## `safe_exponentiate`

Converts a log e-value to the ordinary e-value scale:

$$
\mathcal{E} = e^{\log \mathcal{E}}
$$

without causing numerical overflow.

### Usage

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

# `savi_undercoverage_monitor`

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

## Formal Null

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

## SAVI Threshold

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

## Usage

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

### Main Parameters

#### `covered`

Sequential Boolean or binary coverage sequence.

#### `target_miscoverage`

The target conditional miss probability \(p_0\).

#### `alpha_test`

The false-alarm level for the anytime-valid sequential test.

This is different from the conformal `alpha`.

#### `lambda_grid`

Optional user-defined SAVI betting parameters.

#### `mixture_weights`

Optional fixed weights for the betting strategies.

#### `grid_size`

Number of automatically generated lambda strategies.

#### `stop_on_reject`

If:

```python
stop_on_reject=True
```

the returned sequence terminates at the first rejection.

---

## Returns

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

### `crossed_threshold`

Indicates whether the e-process is currently above its rejection threshold.

### `rejected`

Indicates whether the process has **ever** crossed the threshold.

Once `rejected=True`, it remains `True`.

> Failure to reject should not be interpreted as proof of valid conditional coverage. It means only that this SAVI monitor did not accumulate sufficient evidence to reject its null.

---

# Evaluation Metrics

## `coverage_rate`

Computes empirical coverage.

For coverage indicators $C_t$:

$$
\widehat{\mathrm{Coverage}} = \frac{1}{n} \sum_{t=1}^{n} C_t
$$

### Usage

```python
from savi_learn import coverage_rate

coverage = coverage_rate(
    aci["covered"]
)
```

---

## `interval_widths`

Computes individual interval widths.

For interval:

$$
[L_t,U_t]
$$

the width is:

$$
W_t=U_t-L_t
$$

### Usage

```python
from savi_learn import interval_widths

widths = interval_widths(
    lower=aci["lower"],
    upper=aci["upper"],
)
```

The function raises an error if any lower bound exceeds its upper bound.

---

## `average_interval_width`

Computes average interval width:

$$
\bar W = \frac{1}{n} \sum_{t=1}^{n}(U_t-L_t)
$$

### Usage

```python
from savi_learn import average_interval_width

avg_width = average_interval_width(
    lower=aci["lower"],
    upper=aci["upper"],
)
```

Among methods with acceptable calibration, narrower intervals are generally preferable.

---

## `rolling_coverage`

Computes empirical coverage over a moving window.

For window length $w$:

$$
RC_t = \frac{1}{w} \sum_{s=t-w+1}^{t} C_s
$$

### Usage

```python
from savi_learn import rolling_coverage

rolling = rolling_coverage(
    covered=aci["covered"],
    window=250,
)
```

Rolling coverage can reveal local periods of undercoverage that are hidden by the final overall coverage rate.

---

# `interval_score`

Scores interval quality by combining interval width with penalties for misses.

Lower scores are better.

For true outcome $Y$, interval $[L,U]$, and miscoverage level $\alpha$:

$$
IS_\alpha(L,U;Y) = (U-L) + \frac{2}{\alpha} (L-Y) \mathbf{1}\{Y<L\} + \frac{2}{\alpha} (Y-U) \mathbf{1}\{Y>U\}
$$

If the interval covers $Y$, the score is simply its width.

If the interval misses, an additional penalty is added based on how far the observation fell outside the interval.

### Usage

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

# `summarize_method`

Produces a compact summary of one prediction-interval method.

### Without SAVI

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

### With SAVI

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

# `comparison_table`

Combines multiple method summaries into one DataFrame.

### Usage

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

# SAVI Simulation

## `simulate_savi_operating_characteristics`

Simulates SAVI behavior under a known true miss probability.

Errors are generated as:

$$
E_t
\overset{iid}{\sim}
\mathrm{Bernoulli}(p)
$$

where $p$ is the supplied `miss_probability`.

### Example under the null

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

### Example under undercoverage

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

### Returns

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
- detection delay

The simulation is an implementation and operating-characteristic check. It does **not** replace the theoretical anytime-valid argument and assumes independent Bernoulli misses.

---

## `simulate_savi_grid`

Runs the same simulation over several true miss probabilities.

### Usage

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

This makes it easy to study how detection probability and detection speed change as true undercoverage becomes more severe.

---

# Public API

| Function | Description |
|---|---|
| `absolute_residual_scores` | Computes absolute-residual conformal scores |
| `finite_sample_conformal_quantile` | Computes the finite-sample conformal order statistic |
| `fixed_conformal_interval` | Constructs fixed symmetric split-conformal intervals |
| `run_adaptive_conformal` | Replays Adaptive Conformal Inference sequentially |
| `coverage_rate` | Computes empirical interval coverage |
| `interval_widths` | Computes individual interval widths |
| `average_interval_width` | Computes average interval width |
| `rolling_coverage` | Computes moving-window empirical coverage |
| `interval_score` | Scores interval sharpness and miscoverage jointly |
| `summarize_method` | Summarizes interval calibration and efficiency |
| `comparison_table` | Combines multiple method summaries |
| `make_lambda_grid` | Creates interpretable SAVI betting parameters |
| `compute_savi_betting_factors` | Computes one-step SAVI wealth multipliers |
| `compute_log_mixture_e_value` | Combines betting strategies into a log mixture e-value |
| `safe_exponentiate` | Safely converts log e-values back to raw scale |
| `savi_undercoverage_monitor` | Runs the main SAVI undercoverage monitor |
| `simulate_savi_operating_characteristics` | Simulates SAVI at one true miss probability |
| `simulate_savi_grid` | Simulates SAVI over several miss probabilities |

---

# Package Structure

```text
src/savi_learn/
├── __init__.py
├── _validation.py
├── conformal.py
├── savi.py
├── metrics.py
└── simulation.py

tests/
├── test_conformal.py
└── test_savi.py

examples/
├── stock_returns_aci.ipynb
└── california_housing_savi.ipynb
```

### `conformal.py`

Contains fixed conformal prediction and Adaptive Conformal Inference.

### `savi.py`

Contains SAVI betting strategies, e-value calculations, and the main undercoverage monitor.

### `metrics.py`

Contains coverage, width, rolling coverage, interval-score, and summary utilities.

### `simulation.py`

Contains SAVI operating-characteristic simulation tools.

### `_validation.py`

Contains shared input-validation and failsafe functions used internally by the package.

---

# Statistical Scope

SAVI-LEARN combines methods with different statistical objectives.

## Split Conformal Prediction

Uses calibration nonconformity scores and finite-sample order statistics to construct prediction intervals under the assumptions associated with the chosen conformal procedure.

## Adaptive Conformal Inference

Updates:

$$
\alpha_{t+1} = \alpha_t + \gamma(\alpha-E_t)
$$

to dynamically adapt interval calibration during a sequential replay.

## SAVI Monitoring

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

---

# Examples

The repository includes example notebooks demonstrating:

- Adaptive conformal prediction for stock returns
- SAVI undercoverage monitoring using the California Housing dataset under a structured distribution-shift stress test

The prediction models in the examples are not part of the core SAVI-LEARN package.

Researchers can use their own prediction models and pass their predictions, residual scores, intervals, or coverage indicators into SAVI-LEARN.

---

# Running Tests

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

Run only SAVI tests:

```bash
python -m pytest tests/test_savi.py -v
```

---

# License

SAVI-LEARN is licensed under the MIT License.
