from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

torch = pytest.importorskip("torch")

from deep_models import LSTMRULRegressor, TransformerRULRegressor


def test_lstm_regressor_returns_one_prediction_per_sequence():
    model = LSTMRULRegressor(input_size=4, hidden_size=8)
    batch = torch.randn(3, 5, 4)

    predictions = model(batch)

    assert predictions.shape == (3,)


def test_transformer_regressor_returns_one_prediction_per_sequence():
    model = TransformerRULRegressor(
        input_size=4,
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        max_length=5,
    )
    batch = torch.randn(3, 5, 4)

    predictions = model(batch)

    assert predictions.shape == (3,)
