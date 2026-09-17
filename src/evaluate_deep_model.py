from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_loader import (
    DEFAULT_DATABASE_PATH,
    load_cmapss_subset,
    load_from_sqlite,
    validate_subset,
)
from deep_models import LSTMRULRegressor, TransformerRULRegressor
from sequence_data import apply_sequence_scaler, make_latest_engine_windows
from train_model import DATA_DIR, MODELS_DIR, print_metrics


def load_official_test_frame(
    subset: str,
    source: str,
    data_dir: Path,
    database_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if source == "sqlite":
        test_df = load_from_sqlite(f"test_{subset.lower()}", database_path=database_path)
        rul_df = load_from_sqlite(f"rul_{subset.lower()}", database_path=database_path)
        return test_df, rul_df

    dataset = load_cmapss_subset(data_dir, subset)
    return dataset["test"], dataset["rul"]


def load_deep_model(
    model_name: str,
    model_dir: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    checkpoint_path = model_dir / f"{model_name}_rul.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{model_name.upper()} checkpoint not found at {checkpoint_path}. "
            "Train it first with src/train_deep_model.py."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if model_name == "lstm":
        model = LSTMRULRegressor(
            input_size=int(checkpoint["input_size"]),
            hidden_size=int(checkpoint["hidden_size"]),
            num_layers=int(checkpoint.get("lstm_layers", checkpoint.get("num_layers", 1))),
            dropout=float(checkpoint["dropout"]),
        ).to(device)
    elif model_name == "transformer":
        model = TransformerRULRegressor(
            input_size=int(checkpoint["input_size"]),
            d_model=int(checkpoint["d_model"]),
            nhead=int(checkpoint["nhead"]),
            num_layers=int(checkpoint["transformer_layers"]),
            dim_feedforward=int(checkpoint["dim_feedforward"]),
            dropout=float(checkpoint["dropout"]),
            max_length=int(checkpoint["sequence_length"]),
        ).to(device)
    else:
        raise ValueError(f"Unsupported deep model: {model_name}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_deep_model(
    model: torch.nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start : start + batch_size]).float().to(device)
            predictions.append(model(batch).cpu().numpy())
    if not predictions:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(predictions)


def evaluate_deep_model_official_test(
    subset: str,
    model_name: str,
    source: str,
    data_dir: Path,
    database_path: Path,
    models_dir: Path,
    batch_size: int,
) -> dict[str, float]:
    normalized_subset = validate_subset(subset)
    normalized_model = model_name.lower()
    model_dir = models_dir / normalized_subset / normalized_model
    scaler_path = model_dir / "sequence_scaler.joblib"
    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Sequence scaler not found at {scaler_path}. "
            f"Train the {normalized_model.upper()} before evaluating it."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_deep_model(normalized_model, model_dir, device)
    scaler = joblib.load(scaler_path)

    test_df, rul_df = load_official_test_frame(
        normalized_subset,
        source,
        data_dir,
        database_path,
    )
    feature_columns = list(checkpoint["feature_columns"])
    sequence_length = int(checkpoint["sequence_length"])

    scaled_test = apply_sequence_scaler(test_df, scaler, feature_columns)
    latest_sequences = make_latest_engine_windows(
        scaled_test,
        sequence_length=sequence_length,
        feature_columns=feature_columns,
        pad_short=True,
    )
    if len(latest_sequences.X) == 0:
        raise ValueError("No official test sequences were created.")

    predictions = predict_deep_model(model, latest_sequences.X, device, batch_size)
    prediction_df = pd.DataFrame(
        {
            "engine_id": latest_sequences.engine_ids,
            "cycle": latest_sequences.end_cycles,
            "predicted_rul": predictions,
        }
    )
    actual_df = rul_df[["engine_id", "rul"]].rename(columns={"rul": "actual_rul"})
    scored = prediction_df.merge(actual_df, on="engine_id", how="inner")
    if scored.empty:
        raise ValueError("Predictions could not be matched to official RUL targets.")

    metrics = {
        "mae": float(mean_absolute_error(scored["actual_rul"], scored["predicted_rul"])),
        "rmse": float(
            mean_squared_error(scored["actual_rul"], scored["predicted_rul"]) ** 0.5
        ),
        "engine_count": int(len(scored)),
    }

    scored.to_csv(model_dir / "official_test_predictions.csv", index=False)
    (model_dir / "official_test_metrics.json").write_text(
        json.dumps(
            {
                "model": normalized_model,
                "subset": normalized_subset,
                "source": source,
                "sequence_length": sequence_length,
                "metrics": metrics,
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a deep sequence model on official C-MAPSS test data.")
    parser.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--source", choices=["text", "sqlite"], default="text")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = evaluate_deep_model_official_test(
        subset=args.subset,
        model_name=args.model,
        source=args.source,
        data_dir=args.data_dir,
        database_path=args.database_path,
        models_dir=args.models_dir,
        batch_size=args.batch_size,
    )
    print_metrics(f"{args.model.upper()} Official Test Metrics", results)
