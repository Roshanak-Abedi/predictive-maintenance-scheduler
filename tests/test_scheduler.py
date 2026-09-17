from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from predict_rul import classify_risk
from scheduler import generate_schedule


def test_classify_risk_matches_thresholds():
    assert classify_risk(10) == "High Risk"
    assert classify_risk(20) == "Medium Risk"
    assert classify_risk(49.9) == "Medium Risk"
    assert classify_risk(50) == "Low Risk"


def test_generate_schedule_adds_actions_and_dates():
    predictions = pd.DataFrame(
        {
            "engine_id": [1, 2, 3],
            "predicted_rul": [12.0, 30.0, 70.0],
            "risk_category": ["High Risk", "Medium Risk", "Low Risk"],
        }
    )

    schedule = generate_schedule(predictions)

    assert "recommended_action" in schedule.columns
    assert "recommended_date" in schedule.columns
    assert schedule.loc[schedule["engine_id"] == 1, "recommended_action"].item() == "Inspect immediately"
    assert (
        schedule.loc[schedule["engine_id"] == 2, "recommended_action"].item()
        == "Schedule inspection within one week"
    )
    assert schedule.loc[schedule["engine_id"] == 3, "recommended_action"].item() == "Routine monitoring"


def test_generate_schedule_adds_uncertainty_note_when_available():
    predictions = pd.DataFrame(
        {
            "engine_id": [1],
            "predicted_rul": [25.0],
            "risk_category": ["Medium Risk"],
            "rul_lower": [10.0],
            "rul_upper": [70.0],
            "interval_width": [60.0],
            "uncertainty_level": ["Wide"],
        }
    )

    schedule = generate_schedule(predictions)

    assert "decision_note" in schedule.columns
    assert "increase monitoring" in schedule.loc[0, "decision_note"]
