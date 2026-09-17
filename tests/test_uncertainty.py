from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from uncertainty import (
    apply_conformal_interval,
    classify_uncertainty,
    conformal_correction,
    interval_coverage,
)


def test_conformal_correction_uses_upper_ranked_score():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    lower = np.array([9.0, 18.0, 29.0, 20.0])
    upper = np.array([11.0, 21.0, 31.0, 35.0])

    correction = conformal_correction(y_true, lower, upper, alpha=0.25)

    assert correction == 5.0


def test_apply_conformal_interval_keeps_lower_bound_non_negative():
    intervals = apply_conformal_interval(
        predictions=np.array([5.0]),
        lower=np.array([2.0]),
        upper=np.array([8.0]),
        correction=4.0,
    )

    assert intervals.loc[0, "rul_lower"] == 0.0
    assert intervals.loc[0, "rul_upper"] == 12.0
    assert intervals.loc[0, "interval_width"] == 12.0


def test_interval_coverage_counts_actual_values_inside_bounds():
    coverage = interval_coverage(
        y_true=pd.Series([5.0, 10.0, 20.0]),
        lower=pd.Series([0.0, 9.0, 25.0]),
        upper=pd.Series([6.0, 11.0, 30.0]),
    )

    assert coverage == 2 / 3


def test_classify_uncertainty_uses_saved_width_thresholds():
    config = {"narrow_width_threshold": 10.0, "wide_width_threshold": 30.0}

    assert classify_uncertainty(8.0, config) == "Narrow"
    assert classify_uncertainty(20.0, config) == "Moderate"
    assert classify_uncertainty(40.0, config) == "Wide"
