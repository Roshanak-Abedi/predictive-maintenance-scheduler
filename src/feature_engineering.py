from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from data_loader import OPERATIONAL_SETTINGS, SENSOR_COLUMNS


TREND_SENSORS: Sequence[str] = (
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_11",
    "sensor_12",
    "sensor_15",
    "sensor_20",
    "sensor_21",
)


def build_model_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Build a few simple rolling and delta features."""
    engineered = dataframe.copy()
    grouped = engineered.groupby("engine_id", group_keys=False)

    engineered["cycle_log"] = np.log1p(engineered["cycle"])

    for sensor in TREND_SENSORS:
        engineered[f"{sensor}_rolling_mean_5"] = grouped[sensor].transform(
            lambda values: values.rolling(window=5, min_periods=1).mean()
        )
        engineered[f"{sensor}_rolling_std_5"] = grouped[sensor].transform(
            lambda values: values.rolling(window=5, min_periods=1).std().fillna(0.0)
        )
        engineered[f"{sensor}_delta"] = grouped[sensor].diff().fillna(0.0)

    selected_columns = [
        "engine_id",
        "cycle",
        *OPERATIONAL_SETTINGS,
        *SENSOR_COLUMNS,
        "cycle_log",
        *[f"{sensor}_rolling_mean_5" for sensor in TREND_SENSORS],
        *[f"{sensor}_rolling_std_5" for sensor in TREND_SENSORS],
        *[f"{sensor}_delta" for sensor in TREND_SENSORS],
    ]

    if "rul" in engineered.columns:
        selected_columns.append("rul")

    return engineered[selected_columns]


def get_training_features(dataframe: pd.DataFrame) -> list[str]:
    excluded_columns = {"engine_id", "cycle", "rul"}
    return [column for column in dataframe.columns if column not in excluded_columns]
