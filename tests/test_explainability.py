from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import OPERATIONAL_SETTINGS, SENSOR_COLUMNS
from explainability import (
    build_rf_scoring_features,
    global_shap_importance,
    local_engine_explanation,
)
from feature_engineering import build_model_features, get_training_features


class FakeExplainer:
    expected_value = 10.0

    def shap_values(self, feature_matrix):
        return feature_matrix.to_numpy(dtype=float) * 0.1


class FakeModel:
    def predict(self, feature_matrix):
        return 10.0 + feature_matrix.to_numpy(dtype=float).sum(axis=1) * 0.1


def make_frame() -> pd.DataFrame:
    rows = []
    for engine_id in [1, 2]:
        for cycle in [1, 2, 3]:
            row = {"engine_id": engine_id, "cycle": cycle}
            row.update({column: float(engine_id) for column in OPERATIONAL_SETTINGS})
            row.update({column: float(engine_id + cycle) for column in SENSOR_COLUMNS})
            rows.append(row)
    return pd.DataFrame(rows)


def fitted_sensor_scaler(dataframe: pd.DataFrame) -> MinMaxScaler:
    scaler = MinMaxScaler()
    scaler.fit(dataframe[SENSOR_COLUMNS])
    return scaler


def feature_columns_for(dataframe: pd.DataFrame) -> list[str]:
    return get_training_features(build_model_features(dataframe))


def test_build_rf_scoring_features_preserves_saved_feature_order():
    dataframe = make_frame()
    scaler = fitted_sensor_scaler(dataframe)
    feature_columns = feature_columns_for(dataframe)

    _, feature_matrix = build_rf_scoring_features(dataframe, scaler, feature_columns)

    assert feature_matrix.columns.tolist() == feature_columns


def test_global_shap_importance_has_expected_dimensions():
    dataframe = make_frame()
    scaler = fitted_sensor_scaler(dataframe)
    feature_columns = feature_columns_for(dataframe)
    _, feature_matrix = build_rf_scoring_features(dataframe, scaler, feature_columns)

    importance, shap_values, sample = global_shap_importance(
        FakeExplainer(),
        feature_matrix,
        max_rows=2,
    )

    assert shap_values.shape == sample.shape
    assert len(importance) == len(feature_columns)
    assert set(importance.columns) == {"feature", "mean_abs_shap"}


def test_local_explanation_matches_requested_engine_and_prediction():
    dataframe = make_frame()
    scaler = fitted_sensor_scaler(dataframe)
    feature_columns = feature_columns_for(dataframe)
    scoring_df, feature_matrix = build_rf_scoring_features(dataframe, scaler, feature_columns)

    explanation = local_engine_explanation(
        FakeModel(),
        FakeExplainer(),
        scoring_df,
        feature_matrix,
        engine_id=2,
    )

    assert explanation.engine_id == 2
    assert explanation.cycle == 3
    assert np.isclose(explanation.reconstructed_prediction, explanation.prediction)
    assert len(explanation.contributions) == len(feature_columns)


def test_local_explanation_identifies_positive_and_negative_contributions():
    scoring_df = pd.DataFrame({"engine_id": [1], "cycle": [3]})
    feature_matrix = pd.DataFrame({"feature_a": [10.0], "feature_b": [-5.0]})

    explanation = local_engine_explanation(
        FakeModel(),
        FakeExplainer(),
        scoring_df,
        feature_matrix,
        engine_id=1,
    )

    directions = dict(zip(explanation.contributions["feature"], explanation.contributions["direction"]))
    assert directions["feature_a"] == "pushes RUL higher"
    assert directions["feature_b"] == "pushes RUL lower"


def test_local_explanation_handles_missing_engine_cleanly():
    scoring_df = pd.DataFrame({"engine_id": [1], "cycle": [3]})
    feature_matrix = pd.DataFrame({"feature_a": [1.0]})

    with pytest.raises(ValueError, match="Engine 99"):
        local_engine_explanation(
            FakeModel(),
            FakeExplainer(),
            scoring_df,
            feature_matrix,
            engine_id=99,
        )
