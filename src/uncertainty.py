from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


DEFAULT_ALPHA = 0.1
DEFAULT_LOWER_QUANTILE = 0.05
DEFAULT_UPPER_QUANTILE = 0.95


def estimate_tree_quantile_intervals(
    model: RandomForestRegressor,
    X: pd.DataFrame,
    lower_quantile: float = DEFAULT_LOWER_QUANTILE,
    upper_quantile: float = DEFAULT_UPPER_QUANTILE,
) -> tuple[np.ndarray, np.ndarray]:
    """Use the distribution across Random Forest trees as a model-based interval."""
    values = X.to_numpy() if hasattr(X, "to_numpy") else X
    tree_predictions = np.vstack([tree.predict(values) for tree in model.estimators_])
    lower = np.quantile(tree_predictions, lower_quantile, axis=0)
    upper = np.quantile(tree_predictions, upper_quantile, axis=0)
    return lower, upper


def conformal_correction(
    y_true: pd.Series | np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Split-conformal correction for finite-sample interval calibration."""
    actual = np.asarray(y_true, dtype=float)
    scores = np.maximum.reduce([lower - actual, actual - upper, np.zeros_like(actual)])
    if len(scores) == 0:
        raise ValueError("At least one calibration score is required.")

    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    rank = min(max(rank, 1), len(scores))
    return float(np.sort(scores)[rank - 1])


def apply_conformal_interval(
    predictions: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    correction: float,
) -> pd.DataFrame:
    interval_lower = np.maximum(0.0, lower - correction)
    interval_upper = np.maximum(interval_lower, upper + correction)
    return pd.DataFrame(
        {
            "predicted_rul": predictions,
            "rul_lower": interval_lower,
            "rul_upper": interval_upper,
            "interval_width": interval_upper - interval_lower,
        }
    )


def interval_coverage(
    y_true: pd.Series | np.ndarray,
    lower: pd.Series | np.ndarray,
    upper: pd.Series | np.ndarray,
) -> float:
    actual = np.asarray(y_true, dtype=float)
    lower_values = np.asarray(lower, dtype=float)
    upper_values = np.asarray(upper, dtype=float)
    return float(np.mean((actual >= lower_values) & (actual <= upper_values)))


def classify_uncertainty(width: float, config: dict[str, Any]) -> str:
    narrow_threshold = float(config.get("narrow_width_threshold", 25.0))
    wide_threshold = float(config.get("wide_width_threshold", 60.0))
    if width <= narrow_threshold:
        return "Narrow"
    if width >= wide_threshold:
        return "Wide"
    return "Moderate"
