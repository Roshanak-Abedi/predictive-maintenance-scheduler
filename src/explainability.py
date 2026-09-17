from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_loader import validate_subset
from feature_engineering import build_model_features
from preprocessing import apply_sensor_scaler, clean_dataset
from train_model import MODELS_DIR


@dataclass
class LocalExplanation:
    engine_id: int
    cycle: int
    prediction: float
    base_value: float
    reconstructed_prediction: float
    contributions: pd.DataFrame
    feature_row: pd.DataFrame


def load_rf_explainability_assets(subset: str, models_dir: Path = MODELS_DIR):
    subset_models_dir = models_dir / validate_subset(subset)
    model = joblib.load(subset_models_dir / "random_forest_rul.joblib")
    scaler = joblib.load(subset_models_dir / "sensor_scaler.joblib")
    feature_columns = joblib.load(subset_models_dir / "feature_columns.joblib")
    return model, scaler, feature_columns


def build_rf_scoring_features(
    dataframe: pd.DataFrame,
    scaler,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_df = clean_dataset(dataframe)
    scaled_df = apply_sensor_scaler(clean_df, scaler)
    feature_df = build_model_features(scaled_df)
    latest_cycles = feature_df.groupby("engine_id", as_index=False)["cycle"].max()
    scoring_df = feature_df.merge(latest_cycles, on=["engine_id", "cycle"], how="inner")
    missing_features = [column for column in feature_columns if column not in scoring_df.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")
    return scoring_df, scoring_df[feature_columns]


def get_engine_feature_row(
    scoring_df: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    engine_id: int,
) -> tuple[pd.Series, pd.DataFrame]:
    matches = scoring_df.index[scoring_df["engine_id"] == engine_id].tolist()
    if not matches:
        raise ValueError(f"Engine {engine_id} is not available in the scoring data.")
    row_index = matches[0]
    return scoring_df.loc[row_index], feature_matrix.loc[[row_index]]


def make_tree_explainer(model):
    try:
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP is not installed. Install dependencies with `pip install -r requirements.txt`."
        ) from error

    return shap.TreeExplainer(model)


def extract_shap_values(raw_values: Any) -> np.ndarray:
    if isinstance(raw_values, list):
        raw_values = raw_values[0]
    values = np.asarray(raw_values, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2:
        raise ValueError(f"Expected 2D SHAP values, got shape {values.shape}")
    return values


def extract_base_value(raw_base_value: Any) -> float:
    values = np.asarray(raw_base_value, dtype=float).reshape(-1)
    if len(values) == 0:
        raise ValueError("SHAP explainer returned an empty base value.")
    return float(values[0])


def global_shap_importance(
    explainer,
    feature_matrix: pd.DataFrame,
    max_rows: int = 100,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    sample = feature_matrix.head(max_rows).copy()
    shap_values = extract_shap_values(explainer.shap_values(sample))
    if shap_values.shape != sample.shape:
        raise ValueError(
            f"SHAP output shape {shap_values.shape} does not match feature shape {sample.shape}."
        )

    importance = (
        pd.DataFrame(
            {
                "feature": sample.columns,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return importance, shap_values, sample


def local_engine_explanation(
    model,
    explainer,
    scoring_df: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    engine_id: int,
    top_n: int = 10,
    tolerance: float = 1e-4,
) -> LocalExplanation:
    engine_row, feature_row = get_engine_feature_row(scoring_df, feature_matrix, engine_id)
    prediction = float(model.predict(feature_row)[0])
    shap_values = extract_shap_values(explainer.shap_values(feature_row))
    if shap_values.shape != feature_row.shape:
        raise ValueError(
            f"SHAP output shape {shap_values.shape} does not match feature shape {feature_row.shape}."
        )

    base_value = extract_base_value(explainer.expected_value)
    reconstructed = float(base_value + shap_values[0].sum())
    if not np.isclose(reconstructed, prediction, atol=tolerance):
        raise ValueError(
            "SHAP reconstruction does not match model prediction: "
            f"{reconstructed:.6f} != {prediction:.6f}"
        )

    contributions = pd.DataFrame(
        {
            "feature": feature_row.columns,
            "feature_value": feature_row.iloc[0].to_numpy(dtype=float),
            "shap_value": shap_values[0],
        }
    )
    contributions["direction"] = np.where(
        contributions["shap_value"] >= 0,
        "pushes RUL higher",
        "pushes RUL lower",
    )
    contributions["abs_shap_value"] = contributions["shap_value"].abs()
    contributions = contributions.sort_values("abs_shap_value", ascending=False)
    contributions = contributions.reset_index(drop=True)

    return LocalExplanation(
        engine_id=int(engine_id),
        cycle=int(engine_row["cycle"]),
        prediction=prediction,
        base_value=base_value,
        reconstructed_prediction=reconstructed,
        contributions=contributions,
        feature_row=feature_row,
    )


def make_waterfall_plot(explanation: LocalExplanation, max_display: int = 10):
    try:
        import matplotlib.pyplot as plt
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP plotting requires `shap` and `matplotlib` to be installed."
        ) from error

    values = explanation.contributions.set_index("feature")["shap_value"]
    feature_values = explanation.feature_row[values.index].iloc[0]
    shap_explanation = shap.Explanation(
        values=values.to_numpy(),
        base_values=explanation.base_value,
        data=feature_values.to_numpy(),
        feature_names=values.index.tolist(),
    )
    plt.figure()
    shap.plots.waterfall(shap_explanation, max_display=max_display, show=False)
    return plt.gcf()


def make_summary_plot(
    shap_values: np.ndarray,
    feature_matrix: pd.DataFrame,
    max_display: int = 10,
    plot_size: tuple[float, float] = (8.0, 4.8),
):
    try:
        import matplotlib.pyplot as plt
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP plotting requires `shap` and `matplotlib` to be installed."
        ) from error

    plt.figure()
    shap.summary_plot(
        shap_values,
        feature_matrix,
        max_display=max_display,
        plot_size=plot_size,
        show=False,
    )
    figure = plt.gcf()
    figure.tight_layout()
    return figure
