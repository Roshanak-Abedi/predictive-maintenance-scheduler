from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_loader import DEFAULT_DATABASE_PATH, validate_subset
from deep_models import LSTMRULRegressor, TransformerRULRegressor
from sequence_data import build_train_validation_sequences
from train_model import DATA_DIR, MODELS_DIR, load_training_frame, print_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).float(),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_rows = 0

    for batch_X, batch_y in loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)

            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(batch_X)
        total_rows += len(batch_X)

    return total_loss / max(total_rows, 1)


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for batch_X, _ in loader:
            batch_X = batch_X.to(device)
            batch_predictions = model(batch_X).cpu().numpy()
            predictions.append(batch_predictions)
    if not predictions:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(predictions)


def build_deep_model(
    model_name: str,
    input_size: int,
    hidden_size: int,
    lstm_layers: int,
    d_model: int,
    nhead: int,
    transformer_layers: int,
    dim_feedforward: int,
    dropout: float,
    sequence_length: int,
) -> nn.Module:
    if model_name == "lstm":
        return LSTMRULRegressor(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=dropout,
        )
    if model_name == "transformer":
        return TransformerRULRegressor(
            input_size=input_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=transformer_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_length=sequence_length,
        )
    raise ValueError(f"Unsupported deep model: {model_name}")


def train_deep_model(
    subset: str,
    model_name: str,
    source: str,
    data_dir: Path,
    database_path: Path,
    models_dir: Path,
    sequence_length: int,
    validation_size: float,
    hidden_size: int,
    lstm_layers: int,
    d_model: int,
    nhead: int,
    transformer_layers: int,
    dim_feedforward: int,
    dropout: float,
    batch_size: int,
    learning_rate: float,
    max_epochs: int,
    patience: int,
    seed: int,
) -> dict[str, float]:
    set_seed(seed)
    normalized_subset = validate_subset(subset)
    normalized_model = model_name.lower()
    raw_df = load_training_frame(
        subset=normalized_subset,
        source=source,
        data_dir=data_dir,
        database_path=database_path,
    )

    train_sequences, validation_sequences, scaler, split = build_train_validation_sequences(
        raw_df,
        sequence_length=sequence_length,
        validation_size=validation_size,
        random_state=seed,
    )

    if len(train_sequences.X) == 0 or len(validation_sequences.X) == 0:
        raise ValueError("Sequence generation produced no train or validation windows.")

    train_loader = make_loader(train_sequences.X, train_sequences.y, batch_size, shuffle=True)
    validation_loader = make_loader(
        validation_sequences.X,
        validation_sequences.y,
        batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_deep_model(
        model_name=normalized_model,
        input_size=train_sequences.X.shape[-1],
        hidden_size=hidden_size,
        lstm_layers=lstm_layers,
        d_model=d_model,
        nhead=nhead,
        transformer_layers=transformer_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        sequence_length=sequence_length,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_validation_loss = float("inf")
    best_state = None
    wait = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, max_epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        validation_loss = run_epoch(model, validation_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "validation_loss": float(validation_loss),
            }
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.3f} "
            f"| validation_loss={validation_loss:.3f}"
        )
        if wait >= patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    validation_predictions = predict_loader(model, validation_loader, device)
    metrics = {
        "mae": float(mean_absolute_error(validation_sequences.y, validation_predictions)),
        "rmse": float(
            mean_squared_error(validation_sequences.y, validation_predictions) ** 0.5
        ),
    }

    output_dir = models_dir / normalized_subset / normalized_model
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_name": normalized_model,
            "input_size": train_sequences.X.shape[-1],
            "hidden_size": hidden_size,
            "lstm_layers": lstm_layers,
            "d_model": d_model,
            "nhead": nhead,
            "transformer_layers": transformer_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "sequence_length": sequence_length,
            "feature_columns": train_sequences.feature_columns,
        }
    torch.save(checkpoint, output_dir / f"{normalized_model}_rul.pt")
    joblib.dump(scaler, output_dir / "sequence_scaler.joblib")
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "model": normalized_model,
        "subset": normalized_subset,
        "source": source,
        "sequence_length": sequence_length,
        "train_windows": int(len(train_sequences.X)),
        "validation_windows": int(len(validation_sequences.X)),
        "train_engine_count": len(split.train_engines),
        "validation_engine_count": len(split.validation_engines),
        "metrics": metrics,
        "device": str(device),
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metrics


def train_lstm(
    subset: str,
    source: str,
    data_dir: Path,
    database_path: Path,
    models_dir: Path,
    sequence_length: int,
    validation_size: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    batch_size: int,
    learning_rate: float,
    max_epochs: int,
    patience: int,
    seed: int,
) -> dict[str, float]:
    return train_deep_model(
        subset=subset,
        model_name="lstm",
        source=source,
        data_dir=data_dir,
        database_path=database_path,
        models_dir=models_dir,
        sequence_length=sequence_length,
        validation_size=validation_size,
        hidden_size=hidden_size,
        lstm_layers=num_layers,
        d_model=64,
        nhead=4,
        transformer_layers=2,
        dim_feedforward=128,
        dropout=dropout,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a deep sequence RUL model.")
    parser.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--source", choices=["text", "sqlite"], default="text")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--database-path", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--dim-feedforward", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = train_deep_model(
        subset=args.subset,
        model_name=args.model,
        source=args.source,
        data_dir=args.data_dir,
        database_path=args.database_path,
        models_dir=args.models_dir,
        sequence_length=args.sequence_length,
        validation_size=args.validation_size,
        hidden_size=args.hidden_size,
        lstm_layers=args.num_layers,
        d_model=args.d_model,
        nhead=args.nhead,
        transformer_layers=args.transformer_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
    )
    print_metrics(f"{args.model.upper()} Validation Metrics", results)
