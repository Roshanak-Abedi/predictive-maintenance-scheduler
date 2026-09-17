from __future__ import annotations

from datetime import date, timedelta

import pandas as pd


def maintenance_action(risk_category: str) -> str:
    if risk_category == "High Risk":
        return "Inspect immediately"
    if risk_category == "Medium Risk":
        return "Schedule inspection within one week"
    return "Routine monitoring"


def due_date_for_risk(risk_category: str, reference_date: date | None = None) -> str:
    base_date = reference_date or date.today()
    if risk_category == "High Risk":
        return base_date.isoformat()
    if risk_category == "Medium Risk":
        return (base_date + timedelta(days=7)).isoformat()
    return (base_date + timedelta(days=30)).isoformat()


def uncertainty_decision_note(row: pd.Series) -> str:
    if "uncertainty_level" not in row or pd.isna(row["uncertainty_level"]):
        return "No calibrated uncertainty interval available"

    level = row["uncertainty_level"]
    lower = row.get("rul_lower")
    upper = row.get("rul_upper")
    risk = row["risk_category"]

    if level == "Narrow":
        return f"Narrow interval ({lower:.1f}-{upper:.1f}); stronger evidence for this risk level"
    if level == "Wide" and risk in {"High Risk", "Medium Risk"}:
        return f"Wide interval ({lower:.1f}-{upper:.1f}); inspect or increase monitoring to reduce uncertainty"
    if level == "Wide":
        return f"Wide interval ({lower:.1f}-{upper:.1f}); continue monitoring before changing the plan"
    return f"Moderate interval ({lower:.1f}-{upper:.1f}); use prediction with normal operational review"


def generate_schedule(predictions: pd.DataFrame) -> pd.DataFrame:
    schedule = predictions.copy()
    schedule["recommended_action"] = schedule["risk_category"].apply(maintenance_action)
    schedule["recommended_date"] = schedule["risk_category"].apply(due_date_for_risk)
    if "uncertainty_level" in schedule.columns:
        schedule["decision_note"] = schedule.apply(uncertainty_decision_note, axis=1)

    columns = [
        "engine_id",
        "predicted_rul",
        "risk_category",
        "recommended_action",
        "recommended_date",
    ]
    optional_columns = [
        "rul_lower",
        "rul_upper",
        "interval_width",
        "uncertainty_level",
        "decision_note",
    ]
    columns.extend([column for column in optional_columns if column in schedule.columns])
    return schedule[columns].sort_values(["risk_category", "predicted_rul"])
