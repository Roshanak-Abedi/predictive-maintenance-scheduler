from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_loader import DEFAULT_DATABASE_PATH, load_subset_frame, validate_subset
from database import save_predictions_to_sqlite
from feature_engineering import build_model_features
from preprocessing import apply_sensor_scaler, clean_dataset
from scheduler import generate_schedule
from uncertainty import (
    apply_conformal_interval,
    classify_uncertainty,
    estimate_tree_quantile_intervals,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def classify_risk(predicted_rul: float) -> str:
    if predicted_rul < 20:
        return "High Risk"
    if predicted_rul < 50:
        return "Medium Risk"
    return "Low Risk"


def load_prediction_assets(subset: str, models_dir: Path = MODELS_DIR):
    subset_models_dir = models_dir / validate_subset(subset)
    model = joblib.load(subset_models_dir / "random_forest_rul.joblib")
    scaler = joblib.load(subset_models_dir / "sensor_scaler.joblib")
    feature_columns = joblib.load(subset_models_dir / "feature_columns.joblib")
    uncertainty_path = subset_models_dir / "uncertainty_config.joblib"
    uncertainty_config = joblib.load(uncertainty_path) if uncertainty_path.exists() else None
    return model, scaler, feature_columns, uncertainty_config


def main() -> None:
    arguments = parse_args()
    normalized_subset = validate_subset(arguments.subset)
    sample_df = load_subset_frame(
        subset=normalized_subset,
        split=arguments.split,
        source=arguments.source,
        data_dir=arguments.data_dir,
        database_path=arguments.database_path,
    )

    predictions = predict_latest_rul(
        sample_df,
        subset=normalized_subset,
        models_dir=arguments.models_dir,
    )
    schedule = generate_schedule(predictions)

    print(predictions.head(10).to_string(index=False))

    if arguments.output_path is not None:
        arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
        schedule.to_csv(arguments.output_path, index=False)
        print(f"\nSaved maintenance schedule to {arguments.output_path}")
    if arguments.save_to_sqlite:
        save_predictions_to_sqlite(
            predictions=predictions,
            schedule=schedule,
            subset=normalized_subset,
            database_path=arguments.database_path,
        )
        print(f"Saved predictions and schedule to {arguments.database_path}")


def predict_latest_rul(
    dataframe: pd.DataFrame, subset: str = "FD001", models_dir: Path = MODELS_DIR
) -> pd.DataFrame:
    model, scaler, feature_columns, uncertainty_config = load_prediction_assets(
        subset=subset,
        models_dir=models_dir,
    )
    clean_df = clean_dataset(dataframe)
    scaled_df = apply_sensor_scaler(clean_df, scaler)
    feature_df = build_model_features(scaled_df)
    latest_cycles = feature_df.groupby("engine_id", as_index=False)["cycle"].max()
    scoring_df = feature_df.merge(latest_cycles, on=["engine_id", "cycle"], how="inner")

    raw_predictions = model.predict(scoring_df[feature_columns])
    scoring_df["predicted_rul"] = raw_predictions.round(1)
    scoring_df["risk_category"] = scoring_df["predicted_rul"].apply(classify_risk)
    output_columns = ["engine_id", "cycle", "predicted_rul", "risk_category"]

    if uncertainty_config is not None:
        lower, upper = estimate_tree_quantile_intervals(
            model,
            scoring_df[feature_columns],
            lower_quantile=uncertainty_config["lower_quantile"],
            upper_quantile=uncertainty_config["upper_quantile"],
        )
        interval_df = apply_conformal_interval(
            raw_predictions,
            lower,
            upper,
            uncertainty_config["conformal_correction"],
        ).drop(columns=["predicted_rul"])
        scoring_df = pd.concat([scoring_df.reset_index(drop=True), interval_df], axis=1)
        scoring_df[["rul_lower", "rul_upper", "interval_width"]] = scoring_df[
            ["rul_lower", "rul_upper", "interval_width"]
        ].round(1)
        scoring_df["uncertainty_level"] = scoring_df["interval_width"].apply(
            lambda width: classify_uncertainty(width, uncertainty_config)
        )
        output_columns.extend(
            ["rul_lower", "rul_upper", "interval_width", "uncertainty_level"]
        )

    return scoring_df[output_columns].sort_values("predicted_rul")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score engine histories and build a maintenance schedule."
    )
    parser.add_argument(
        "--subset",
        default="FD001",
        help="Subset to score: FD001, FD002, FD003, or FD004.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Folder containing the NASA text files.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Folder containing the trained model files.",
    )
    parser.add_argument(
        "--source",
        choices=["text", "sqlite"],
        default="text",
        help="Read scoring data from text files or SQLite.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="Dataset split to score.",
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="SQLite database path when --source sqlite is used.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Optional CSV output path for the schedule.",
    )
    parser.add_argument(
        "--save-to-sqlite",
        action="store_true",
        help="Save predictions and schedules back into SQLite.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
