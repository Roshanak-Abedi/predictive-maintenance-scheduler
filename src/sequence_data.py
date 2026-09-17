from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler

from data_loader import OPERATIONAL_SETTINGS, SENSOR_COLUMNS
from preprocessing import clean_dataset, compute_rul


DEFAULT_SEQUENCE_FEATURES: list[str] = [*OPERATIONAL_SETTINGS, *SENSOR_COLUMNS]


@dataclass(frozen=True)
class EngineSplit:
    train_engines: set[int]
    validation_engines: set[int]


@dataclass
class SequenceDataset:
    X: np.ndarray
    y: np.ndarray
    engine_ids: np.ndarray
    end_cycles: np.ndarray
    feature_columns: list[str]


@dataclass
class LatestSequenceDataset:
    X: np.ndarray
    engine_ids: np.ndarray
    end_cycles: np.ndarray
    feature_columns: list[str]


def split_engines(
    dataframe: pd.DataFrame,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> EngineSplit:
    """Split by engine, not row, so cycles from one engine stay together."""
    engines = dataframe[["engine_id"]].drop_duplicates()
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )
    train_idx, validation_idx = next(
        splitter.split(engines, groups=engines["engine_id"])
    )

    train_engines = set(engines.iloc[train_idx]["engine_id"].astype(int))
    validation_engines = set(engines.iloc[validation_idx]["engine_id"].astype(int))
    return EngineSplit(train_engines=train_engines, validation_engines=validation_engines)


def prepare_sequence_frame(dataframe: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_dataset(dataframe)
    if "rul" not in cleaned.columns:
        return compute_rul(cleaned)
    return cleaned


def fit_sequence_scaler(
    dataframe: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> MinMaxScaler:
    features = list(feature_columns or DEFAULT_SEQUENCE_FEATURES)
    scaler = MinMaxScaler()
    scaler.fit(dataframe[features])
    return scaler


def apply_sequence_scaler(
    dataframe: pd.DataFrame,
    scaler: MinMaxScaler,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    features = list(feature_columns or DEFAULT_SEQUENCE_FEATURES)
    scaled = dataframe.copy()
    scaled[features] = scaler.transform(scaled[features])
    return scaled


def make_engine_windows(
    dataframe: pd.DataFrame,
    sequence_length: int,
    feature_columns: Sequence[str] | None = None,
) -> SequenceDataset:
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1")

    features = list(feature_columns or DEFAULT_SEQUENCE_FEATURES)
    windows: list[np.ndarray] = []
    targets: list[float] = []
    engine_ids: list[int] = []
    end_cycles: list[int] = []

    for engine_id, engine_df in dataframe.groupby("engine_id"):
        engine_df = engine_df.sort_values("cycle")
        if len(engine_df) < sequence_length:
            continue

        values = engine_df[features].to_numpy(dtype=np.float32)
        rul_values = engine_df["rul"].to_numpy(dtype=np.float32)
        cycles = engine_df["cycle"].to_numpy(dtype=np.int64)

        for end_idx in range(sequence_length - 1, len(engine_df)):
            start_idx = end_idx - sequence_length + 1
            windows.append(values[start_idx : end_idx + 1])
            targets.append(float(rul_values[end_idx]))
            engine_ids.append(int(engine_id))
            end_cycles.append(int(cycles[end_idx]))

    if not windows:
        return SequenceDataset(
            X=np.empty((0, sequence_length, len(features)), dtype=np.float32),
            y=np.empty((0,), dtype=np.float32),
            engine_ids=np.empty((0,), dtype=np.int64),
            end_cycles=np.empty((0,), dtype=np.int64),
            feature_columns=features,
        )

    return SequenceDataset(
        X=np.stack(windows).astype(np.float32),
        y=np.asarray(targets, dtype=np.float32),
        engine_ids=np.asarray(engine_ids, dtype=np.int64),
        end_cycles=np.asarray(end_cycles, dtype=np.int64),
        feature_columns=features,
    )


def make_latest_engine_windows(
    dataframe: pd.DataFrame,
    sequence_length: int,
    feature_columns: Sequence[str] | None = None,
    pad_short: bool = True,
) -> LatestSequenceDataset:
    """Build one latest sequence per engine for scoring official test data."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1")

    features = list(feature_columns or DEFAULT_SEQUENCE_FEATURES)
    windows: list[np.ndarray] = []
    engine_ids: list[int] = []
    end_cycles: list[int] = []

    for engine_id, engine_df in dataframe.groupby("engine_id"):
        engine_df = engine_df.sort_values("cycle")
        values = engine_df[features].to_numpy(dtype=np.float32)
        if len(values) == 0:
            continue

        if len(values) < sequence_length:
            if not pad_short:
                continue
            pad_count = sequence_length - len(values)
            padding = np.repeat(values[[0]], pad_count, axis=0)
            window = np.concatenate([padding, values], axis=0)
        else:
            window = values[-sequence_length:]

        windows.append(window)
        engine_ids.append(int(engine_id))
        end_cycles.append(int(engine_df["cycle"].iloc[-1]))

    if not windows:
        return LatestSequenceDataset(
            X=np.empty((0, sequence_length, len(features)), dtype=np.float32),
            engine_ids=np.empty((0,), dtype=np.int64),
            end_cycles=np.empty((0,), dtype=np.int64),
            feature_columns=features,
        )

    return LatestSequenceDataset(
        X=np.stack(windows).astype(np.float32),
        engine_ids=np.asarray(engine_ids, dtype=np.int64),
        end_cycles=np.asarray(end_cycles, dtype=np.int64),
        feature_columns=features,
    )


def build_train_validation_sequences(
    dataframe: pd.DataFrame,
    sequence_length: int = 30,
    validation_size: float = 0.2,
    random_state: int = 42,
    feature_columns: Sequence[str] | None = None,
) -> tuple[SequenceDataset, SequenceDataset, MinMaxScaler, EngineSplit]:
    prepared = prepare_sequence_frame(dataframe)
    split = split_engines(
        prepared,
        validation_size=validation_size,
        random_state=random_state,
    )

    train_df = prepared[prepared["engine_id"].isin(split.train_engines)].copy()
    validation_df = prepared[prepared["engine_id"].isin(split.validation_engines)].copy()

    features = list(feature_columns or DEFAULT_SEQUENCE_FEATURES)
    scaler = fit_sequence_scaler(train_df, features)
    train_scaled = apply_sequence_scaler(train_df, scaler, features)
    validation_scaled = apply_sequence_scaler(validation_df, scaler, features)

    train_sequences = make_engine_windows(train_scaled, sequence_length, features)
    validation_sequences = make_engine_windows(validation_scaled, sequence_length, features)
    return train_sequences, validation_sequences, scaler, split
