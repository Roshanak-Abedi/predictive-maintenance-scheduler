from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import OPERATIONAL_SETTINGS, SENSOR_COLUMNS
from feature_engineering import build_model_features


def test_build_model_features_avoids_future_dependent_cycle_ratio():
    rows = []
    for cycle in [1, 2, 3]:
        row = {"engine_id": 1, "cycle": cycle}
        row.update({column: 0.0 for column in OPERATIONAL_SETTINGS})
        row.update({column: float(cycle) for column in SENSOR_COLUMNS})
        rows.append(row)

    engineered = build_model_features(pd.DataFrame(rows))

    assert "cycle_ratio" not in engineered.columns
    assert "cycle_log" in engineered.columns
    assert "sensor_11_rolling_std_5" in engineered.columns
