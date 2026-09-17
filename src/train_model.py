from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from data_loader import (
    DEFAULT_DATABASE_PATH,
    get_subset_paths,
    load_cmapss_subset,
    load_from_sqlite,
    validate_subset,
)
from feature_engineering import build_model_features, get_training_features
from preprocessing import (
    apply_sensor_scaler,
    clean_dataset,
    compute_rul,
    drop_constant_features,
    normalize_sensor_features,
)
from uncertainty import (
    DEFAULT_ALPHA,
    DEFAULT_LOWER_QUANTILE,
    DEFAULT_UPPER_QUANTILE,
    apply_conformal_interval,
    conformal_correction,
    estimate_tree_quantile_intervals,
    interval_coverage,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"


def load_training_frame(
    subset: str,
    source: str,
    data_dir: Path,
    database_path: Path,
) -> pd.DataFrame:
    if source == "sqlite":
        return load_from_sqlite(
            f"train_{subset.lower()}",
            database_path=database_path,
        )
    return load_cmapss_subset(data_dir, subset)["train"]


def print_metrics(title: str, metrics: dict[str, float]) -> None:
    print(title)
    for metric_name, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {metric_name.upper()}: {value:.3f}")
        else:
            print(f"  {metric_name.upper()}: {value}")


def train_and_save_model(
    subset: str = "FD001",
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    source: str = "text",
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> dict[str, dict[str, float]]:
    normalized_subset = validate_subset(subset)
    raw_df = load_training_frame(
        subset=normalized_subset,
        source=source,
        data_dir=data_dir,
        database_path=database_path,
    )

    clean_df = clean_dataset(raw_df)
    rul_df = compute_rul(clean_df)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_index, test_index = next(
        splitter.split(rul_df, groups=rul_df["engine_id"])
    )
    train_df = rul_df.iloc[train_index].copy()
    test_df = rul_df.iloc[test_index].copy()

    normalized_train, normalized_test, scaler = normalize_sensor_features(
        train_df, test_df
    )

    train_feature_df = build_model_features(normalized_train)
    test_feature_df = build_model_features(normalized_test)

    feature_columns = get_training_features(train_feature_df)
    feature_columns = drop_constant_features(train_feature_df, feature_columns)

    X_train = train_feature_df[feature_columns]
    y_train = train_feature_df["rul"]
    X_test = test_feature_df[feature_columns]
    y_test = test_feature_df["rul"]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=16,
        min_samples_split=6,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    test_predictions = test_feature_df[["engine_id", "cycle", "rul"]].copy()
    test_predictions["predicted_rul"] = predictions
    latest_test_predictions = (
        test_predictions.sort_values(["engine_id", "cycle"]).groupby("engine_id").tail(1)
    )
    latest_test_features = test_feature_df.loc[latest_test_predictions.index, feature_columns]
    lower, upper = estimate_tree_quantile_intervals(
        model,
        latest_test_features,
        lower_quantile=DEFAULT_LOWER_QUANTILE,
        upper_quantile=DEFAULT_UPPER_QUANTILE,
    )
    correction = conformal_correction(
        latest_test_predictions["rul"],
        lower,
        upper,
        alpha=DEFAULT_ALPHA,
    )
    interval_df = apply_conformal_interval(
        latest_test_predictions["predicted_rul"].to_numpy(),
        lower,
        upper,
        correction,
    ).drop(columns=["predicted_rul"])
    latest_test_predictions = latest_test_predictions.reset_index(drop=True)
    latest_test_predictions = pd.concat([latest_test_predictions, interval_df], axis=1)
    calibration_coverage = interval_coverage(
        latest_test_predictions["rul"],
        latest_test_predictions["rul_lower"],
        latest_test_predictions["rul_upper"],
    )

    metrics = {
        "cycle_level": {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
        },
        "latest_cycle": {
            "mae": float(
                mean_absolute_error(
                    latest_test_predictions["rul"],
                    latest_test_predictions["predicted_rul"],
                )
            ),
            "rmse": float(
                mean_squared_error(
                    latest_test_predictions["rul"],
                    latest_test_predictions["predicted_rul"],
                )
                ** 0.5
            ),
            "r2": float(
                r2_score(
                    latest_test_predictions["rul"],
                    latest_test_predictions["predicted_rul"],
                )
            ),
        },
        "uncertainty": {
            "method": "random_forest_tree_quantiles_conformal",
            "target_coverage": float(1 - DEFAULT_ALPHA),
            "calibration_coverage": float(calibration_coverage),
            "mean_interval_width": float(latest_test_predictions["interval_width"].mean()),
            "calibration_engine_count": int(len(latest_test_predictions)),
        },
    }

    feature_importance = (
        pd.DataFrame(
            {"feature": feature_columns, "importance": model.feature_importances_}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    subset_models_dir = models_dir / normalized_subset
    subset_models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, subset_models_dir / "random_forest_rul.joblib")
    joblib.dump(scaler, subset_models_dir / "sensor_scaler.joblib")
    joblib.dump(feature_columns, subset_models_dir / "feature_columns.joblib")
    uncertainty_config = {
        "method": "random_forest_tree_quantiles_conformal",
        "alpha": DEFAULT_ALPHA,
        "target_coverage": 1 - DEFAULT_ALPHA,
        "lower_quantile": DEFAULT_LOWER_QUANTILE,
        "upper_quantile": DEFAULT_UPPER_QUANTILE,
        "conformal_correction": correction,
        "calibration_coverage": calibration_coverage,
        "mean_interval_width": float(latest_test_predictions["interval_width"].mean()),
        "narrow_width_threshold": 20.0,
        "wide_width_threshold": 50.0,
        "calibration_engine_count": int(len(latest_test_predictions)),
    }
    joblib.dump(uncertainty_config, subset_models_dir / "uncertainty_config.joblib")
    feature_importance.to_csv(subset_models_dir / "feature_importance.csv", index=False)

    metadata = {
        "subset": normalized_subset,
        "source": source,
        "data_path": str(get_subset_paths(data_dir, normalized_subset)["train"]) if source == "text" else None,
        "database_path": str(database_path) if source == "sqlite" else None,
        "row_count": int(len(rul_df)),
        "train_engine_count": int(train_df["engine_id"].nunique()),
        "test_engine_count": int(test_df["engine_id"].nunique()),
        "feature_count": int(len(feature_columns)),
        "metrics": metrics,
    }
    (subset_models_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return metrics


def evaluate_on_official_test(
    subset: str = "FD001",
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    source: str = "text",
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> dict[str, float]:
    normalized_subset = validate_subset(subset)
    subset_models_dir = models_dir / normalized_subset
    model = joblib.load(subset_models_dir / "random_forest_rul.joblib")
    scaler = joblib.load(subset_models_dir / "sensor_scaler.joblib")
    feature_columns = joblib.load(subset_models_dir / "feature_columns.joblib")
    uncertainty_config = joblib.load(subset_models_dir / "uncertainty_config.joblib")

    if source == "sqlite":
        test_df = load_from_sqlite(
            f"test_{normalized_subset.lower()}",
            database_path=database_path,
        )
        rul_targets = load_from_sqlite(
            f"rul_{normalized_subset.lower()}",
            database_path=database_path,
        )
    else:
        subset_data = load_cmapss_subset(data_dir, normalized_subset)
        test_df = subset_data["test"]
        rul_targets = subset_data["rul"]

    normalized_test = apply_sensor_scaler(test_df, scaler)
    test_feature_df = build_model_features(normalized_test)
    latest_cycles = test_feature_df.groupby("engine_id", as_index=False)["cycle"].max()
    scoring_df = test_feature_df.merge(latest_cycles, on=["engine_id", "cycle"], how="inner")
    scoring_df["predicted_rul"] = model.predict(scoring_df[feature_columns])
    lower, upper = estimate_tree_quantile_intervals(
        model,
        scoring_df[feature_columns],
        lower_quantile=uncertainty_config["lower_quantile"],
        upper_quantile=uncertainty_config["upper_quantile"],
    )
    interval_df = apply_conformal_interval(
        scoring_df["predicted_rul"].to_numpy(),
        lower,
        upper,
        uncertainty_config["conformal_correction"],
    ).drop(columns=["predicted_rul"])
    scoring_df = pd.concat([scoring_df.reset_index(drop=True), interval_df], axis=1)

    evaluation_df = scoring_df[
        ["engine_id", "predicted_rul", "rul_lower", "rul_upper", "interval_width"]
    ].merge(
        rul_targets, on="engine_id", how="inner"
    )
    return {
        "mae": float(mean_absolute_error(evaluation_df["rul"], evaluation_df["predicted_rul"])),
        "rmse": float(mean_squared_error(evaluation_df["rul"], evaluation_df["predicted_rul"]) ** 0.5),
        "r2": float(r2_score(evaluation_df["rul"], evaluation_df["predicted_rul"])),
        "interval_coverage": interval_coverage(
            evaluation_df["rul"],
            evaluation_df["rul_lower"],
            evaluation_df["rul_upper"],
        ),
        "mean_interval_width": float(evaluation_df["interval_width"].mean()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the RUL model for one C-MAPSS subset."
    )
    parser.add_argument(
        "--subset",
        default="FD001",
        help="Subset to train: FD001, FD002, FD003, or FD004.",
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
        help="Where to save the trained model files.",
    )
    parser.add_argument(
        "--source",
        choices=["text", "sqlite"],
        default="text",
        help="Read training data from text files or SQLite.",
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="SQLite database path when --source sqlite is used.",
    )
    parser.add_argument(
        "--evaluate-official-test",
        action="store_true",
        help="Also score the official test split for the chosen subset.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    results = train_and_save_model(
        subset=arguments.subset,
        data_dir=arguments.data_dir,
        models_dir=arguments.models_dir,
        source=arguments.source,
        database_path=arguments.database_path,
    )
    print("Training complete")
    for scope, scope_metrics in results.items():
        print_metrics(f"{scope.replace('_', ' ').title()} Metrics", scope_metrics)
    if arguments.evaluate_official_test:
        official_metrics = evaluate_on_official_test(
            subset=arguments.subset,
            data_dir=arguments.data_dir,
            models_dir=arguments.models_dir,
            source=arguments.source,
            database_path=arguments.database_path,
        )
        print_metrics("Official Test Metrics", official_metrics)
