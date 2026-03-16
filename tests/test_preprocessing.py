from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from preprocessing import clean_dataset, compute_rul


def test_clean_dataset_sorts_and_removes_duplicates():
    dataframe = pd.DataFrame(
        {
            "engine_id": [2, 1, 1],
            "cycle": [3, 2, 2],
            "sensor_1": [0.1, 0.2, 0.2],
        }
    )

    cleaned = clean_dataset(dataframe)

    assert len(cleaned) == 2
    assert cleaned.iloc[0]["engine_id"] == 1
    assert cleaned.iloc[0]["cycle"] == 2


def test_compute_rul_uses_engine_max_cycle():
    dataframe = pd.DataFrame(
        {
            "engine_id": [1, 1, 1, 2, 2],
            "cycle": [1, 2, 3, 1, 2],
        }
    )

    result = compute_rul(dataframe)

    assert result["rul"].tolist() == [2, 1, 0, 1, 0]


def test_clean_dataset_removes_empty_columns():
    dataframe = pd.DataFrame(
        {
            "engine_id": [1, 1],
            "cycle": [1, 2],
            "sensor_1": [0.4, 0.5],
            "empty_column": [None, None],
        }
    )

    cleaned = clean_dataset(dataframe)

    assert "empty_column" not in cleaned.columns
