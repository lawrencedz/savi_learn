# SAVI-LEARN

SAVI-LEARN is a Python research library for adaptive conformal prediction and safe anytime-valid monitoring of prediction interval coverage.

The package is designed to provide reusable tools for sequential uncertainty quantification, including:

- Fixed conformal prediction intervals
- Adaptive Conformal Inference (ACI)
- SAVI-style anytime-valid undercoverage monitoring
- E-process and betting-based diagnostics
- Coverage and interval-efficiency metrics
- Simulation tools for evaluating false-alarm rates and detection power

## Motivation

Prediction intervals can lose calibration when the data distribution changes over time. SAVI-UQ provides tools for both adapting prediction intervals and monitoring whether they remain reliable during sequential deployment.

Adaptive Conformal Inference adjusts prediction intervals over time based on recent coverage errors.

SAVI monitoring provides an anytime-valid diagnostic for detecting whether prediction intervals are systematically under-covering.

The library is model-agnostic: predictions can come from random forests, linear models, neural networks, boosting methods, or other forecasting models.

## Installation

For development:

```bash
git clone https://github.com/YOUR_USERNAME/savi-learn.git
cd savi-learn
pip install -e .
```

## Quick Start

```python
import numpy as np

from savi_learn import (
    absolute_residual_scores,
    run_adaptive_conformal,
    savi_undercoverage_monitor,
)

# Calibration residuals
cal_scores = absolute_residual_scores(
    y_cal,
    y_cal_pred,
)

# Adaptive conformal intervals
aci = run_adaptive_conformal(
    y_true=y_test,
    y_pred=y_test_pred,
    initial_scores=cal_scores,
    alpha=0.10,
    gamma=0.005,
)

# Anytime-valid undercoverage monitoring
savi = savi_undercoverage_monitor(
    covered=aci["covered"],
    target_miscoverage=0.10,
    alpha_test=0.05,
)
```

## Package Structure
- conformal.py — fixed and adaptive conformal prediction
- savi.py — anytime-valid undercoverage monitoring and e-processes
- metrics.py — coverage and interval-efficiency metrics
- simulation.py — simulation and operating-characteristic tools
- examples/ — applied examples using real datasets
- tests/ — unit tests for statistical and numerical behavior

## Statistical Scope

The SAVI undercoverage monitor tests a sequential conditional null of the form:

P(miss at time t | information available before time t) <= target miscoverage.

This is stronger than requiring only that the final empirical miscoverage rate be below the target.

Adaptive Conformal Inference is designed to control long-run coverage behavior under distribution shift. These guarantees should not be interpreted as identical to conditional coverage guarantees.

See the documentation and examples for additional assumptions and limitations.

## Examples

Example notebooks include:

- Adaptive conformal prediction for stock returns
- SAVI monitoring under distribution shift using the California Housing dataset

## Status

SAVI-LEARN is currently experimental research software. APIs may change as the package develops.

## License

This project is licensed under the MIT License.