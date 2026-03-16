from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from data_loader import SENSOR_COLUMNS


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Basic cleanup before feature work."""
    cleaned = dataframe.copy()
    cleaned = cleaned.dropna(axis=1, how="all")
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    return cleaned


def compute_rul(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add an RUL column based on each engine's last cycle."""
    with_rul = dataframe.copy()
    max_cycles = with_rul.groupby("engine_id")["cycle"].transform("max")
    with_rul["rul"] = max_cycles - with_rul["cycle"]
    return with_rul


def normalize_sensor_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    feature_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, MinMaxScaler]:
    """Scale sensor columns using training data only."""
    features = list(feature_columns or SENSOR_COLUMNS)
    scaler = MinMaxScaler()

    normalized_train = train_df.copy()
    normalized_train[features] = scaler.fit_transform(normalized_train[features])

    normalized_test = None
    if test_df is not None:
        normalized_test = test_df.copy()
        normalized_test[features] = scaler.transform(normalized_test[features])

    return normalized_train, normalized_test, scaler


def apply_sensor_scaler(
    dataframe: pd.DataFrame,
    scaler: MinMaxScaler,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Apply an already-fitted scaler."""
    features = list(feature_columns or SENSOR_COLUMNS)
    transformed = dataframe.copy()
    transformed[features] = scaler.transform(transformed[features])
    return transformed


def drop_constant_features(
    dataframe: pd.DataFrame, feature_columns: Iterable[str]
) -> list[str]:
    """Drop columns with no variation."""
    return [column for column in feature_columns if dataframe[column].nunique() > 1]
