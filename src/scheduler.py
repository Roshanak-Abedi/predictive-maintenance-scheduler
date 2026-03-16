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


def generate_schedule(predictions: pd.DataFrame) -> pd.DataFrame:
    schedule = predictions.copy()
    schedule["recommended_action"] = schedule["risk_category"].apply(maintenance_action)
    schedule["recommended_date"] = schedule["risk_category"].apply(due_date_for_risk)
    return schedule[
        [
            "engine_id",
            "predicted_rul",
            "risk_category",
            "recommended_action",
            "recommended_date",
        ]
    ].sort_values(["risk_category", "predicted_rul"])

