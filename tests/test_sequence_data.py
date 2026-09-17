from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import OPERATIONAL_SETTINGS, SENSOR_COLUMNS
from sequence_data import (
    build_train_validation_sequences,
    make_engine_windows,
    make_latest_engine_windows,
    prepare_sequence_frame,
    split_engines,
)


def make_small_frame() -> pd.DataFrame:
    rows = []
    for engine_id in [1, 2, 3, 4, 5]:
        for cycle in range(1, 6):
            row = {"engine_id": engine_id, "cycle": cycle}
            row.update({column: 0.0 for column in OPERATIONAL_SETTINGS})
            row.update({column: float(engine_id + cycle) for column in SENSOR_COLUMNS})
            rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_sequence_frame_adds_rul():
    prepared = prepare_sequence_frame(make_small_frame())

    engine_one = prepared[prepared["engine_id"] == 1]
    assert engine_one["rul"].tolist() == [4, 3, 2, 1, 0]


def test_make_engine_windows_uses_last_cycle_rul_as_label():
    prepared = prepare_sequence_frame(make_small_frame())
    dataset = make_engine_windows(prepared[prepared["engine_id"] == 1], sequence_length=3)

    assert dataset.X.shape == (3, 3, len(dataset.feature_columns))
    assert dataset.y.tolist() == [2.0, 1.0, 0.0]
    assert dataset.end_cycles.tolist() == [3, 4, 5]


def test_make_engine_windows_skips_short_engines():
    prepared = prepare_sequence_frame(make_small_frame())
    short_engine = prepared[(prepared["engine_id"] == 1) & (prepared["cycle"] <= 2)]
    dataset = make_engine_windows(short_engine, sequence_length=3)

    assert dataset.X.shape == (0, 3, len(dataset.feature_columns))
    assert dataset.y.shape == (0,)


def test_make_latest_engine_windows_returns_one_window_per_engine():
    prepared = prepare_sequence_frame(make_small_frame())
    dataset = make_latest_engine_windows(prepared, sequence_length=3)

    assert dataset.X.shape == (5, 3, len(dataset.feature_columns))
    assert dataset.engine_ids.tolist() == [1, 2, 3, 4, 5]
    assert dataset.end_cycles.tolist() == [5, 5, 5, 5, 5]


def test_make_latest_engine_windows_pads_short_engines():
    prepared = prepare_sequence_frame(make_small_frame())
    short_engine = prepared[(prepared["engine_id"] == 1) & (prepared["cycle"] <= 2)]
    dataset = make_latest_engine_windows(short_engine, sequence_length=4)

    assert dataset.X.shape == (1, 4, len(dataset.feature_columns))
    assert dataset.engine_ids.tolist() == [1]
    assert dataset.end_cycles.tolist() == [2]


def test_split_engines_keeps_train_and_validation_separate():
    prepared = prepare_sequence_frame(make_small_frame())
    split = split_engines(prepared, validation_size=0.4, random_state=7)

    assert split.train_engines
    assert split.validation_engines
    assert split.train_engines.isdisjoint(split.validation_engines)


def test_build_train_validation_sequences_has_no_engine_leakage():
    train_sequences, validation_sequences, scaler, split = build_train_validation_sequences(
        make_small_frame(),
        sequence_length=3,
        validation_size=0.4,
        random_state=7,
    )

    assert scaler is not None
    assert set(train_sequences.engine_ids).issubset(split.train_engines)
    assert set(validation_sequences.engine_ids).issubset(split.validation_engines)
    assert set(train_sequences.engine_ids).isdisjoint(set(validation_sequences.engine_ids))
