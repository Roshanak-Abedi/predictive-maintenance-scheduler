from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data_loader import DEFAULT_DATABASE_PATH, validate_subset
from evaluate_deep_model import evaluate_deep_model_official_test
from train_model import DATA_DIR, MODELS_DIR, evaluate_on_official_test


def metric_file_for(models_dir: Path, subset: str, model_name: str) -> Path:
    return models_dir / subset / model_name / "official_test_metrics.json"


def load_or_evaluate_deep_metrics(
    subset: str,
    model_name: str,
    source: str,
    data_dir: Path,
    database_path: Path,
    models_dir: Path,
    batch_size: int,
) -> dict[str, float] | None:
    metric_path = metric_file_for(models_dir, subset, model_name)
    if metric_path.exists():
        payload = json.loads(metric_path.read_text(encoding="utf-8"))
        return payload["metrics"]

    checkpoint_path = models_dir / subset / model_name / f"{model_name}_rul.pt"
    scaler_path = models_dir / subset / model_name / "sequence_scaler.joblib"
    if not checkpoint_path.exists() or not scaler_path.exists():
        return None

    return evaluate_deep_model_official_test(
        subset=subset,
        model_name=model_name,
        source=source,
        data_dir=data_dir,
        database_path=database_path,
        models_dir=models_dir,
        batch_size=batch_size,
    )


def build_comparison_table(
    subset: str,
    source: str,
    data_dir: Path,
    database_path: Path,
    models_dir: Path,
    batch_size: int,
) -> pd.DataFrame:
    normalized_subset = validate_subset(subset)
    rows: list[dict[str, str | float]] = []

    rf_metrics = evaluate_on_official_test(
        subset=normalized_subset,
        data_dir=data_dir,
        models_dir=models_dir,
        source=source,
        database_path=database_path,
    )
    rows.append(
        {
            "Model": "Random Forest",
            "MAE": rf_metrics["mae"],
            "RMSE": rf_metrics["rmse"],
        }
    )

    for model_name, display_name in [
        ("lstm", "LSTM"),
        ("transformer", "Transformer"),
    ]:
        metrics = load_or_evaluate_deep_metrics(
            subset=normalized_subset,
            model_name=model_name,
            source=source,
            data_dir=data_dir,
            database_path=database_path,
            models_dir=models_dir,
            batch_size=batch_size,
        )
        rows.append(
            {
                "Model": display_name,
                "MAE": metrics["mae"] if metrics else "not trained",
                "RMSE": metrics["rmse"] if metrics else "not trained",
            }
        )

    return pd.DataFrame(rows)


def format_markdown_table(table: pd.DataFrame) -> str:
    formatted = table.copy()
    for column in ["MAE", "RMSE"]:
        formatted[column] = formatted[column].apply(
            lambda value: f"{value:.3f}" if isinstance(value, float) else value
        )
    lines = [
        "| Model | MAE | RMSE |",
        "| --- | ---: | ---: |",
    ]
    for row in formatted.to_dict(orient="records"):
        lines.append(f"| {row['Model']} | {row['MAE']} | {row['RMSE']} |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare official test metrics across models.")
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--source", choices=["text", "sqlite"], default="text")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    comparison = build_comparison_table(
        subset=args.subset,
        source=args.source,
        data_dir=args.data_dir,
        database_path=args.database_path,
        models_dir=args.models_dir,
        batch_size=args.batch_size,
    )
    markdown = format_markdown_table(comparison)
    print(markdown)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown + "\n", encoding="utf-8")
