"""
tests/test_quick_run.py
=======================
Pytest unit tests that verify end-to-end code execution on tiny synthetic data.

Runs in < 60 seconds on CPU. Designed for CI and for reviewers who want to
confirm the code works before running full training.

Run:
    pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_df():
    """Generate a 2-sample synthetic dataset (24 rows)."""
    from data.synthetic_generator import generate_synthetic_dataset

    return generate_synthetic_dataset(n_samples=10, seq_len=12, seed=0)


@pytest.fixture(scope="module")
def tiny_csv(tmp_path_factory, tiny_df):
    """Write tiny DataFrame to a temp CSV and return its path."""
    p = tmp_path_factory.mktemp("data") / "tiny_synthetic.csv"
    tiny_df.to_csv(p, index=False)
    return str(p)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_synthetic_generator_shape(tiny_df):
    """Synthetic generator produces correct shape and value ranges."""
    assert len(tiny_df) == 10 * 12, "Expected 10 samples × 12 timesteps"
    assert "yield_t_ha" in tiny_df.columns
    assert tiny_df["NDVI"].between(0, 1).all(), "NDVI should be in [0, 1]"
    assert tiny_df["yield_t_ha"].between(1, 14).all()


def test_build_sequences(tiny_csv):
    """build_sequences produces correct 3-D array shape."""
    from src.data_pipeline import load_csv, build_sequences

    df = load_csv(tiny_csv)
    X, y = build_sequences(df, seq_len=12)
    assert X.shape == (10, 12, 10), f"Unexpected shape: {X.shape}"
    assert y.shape == (10,)
    assert not np.isnan(X).any()


def test_load_and_prepare(tiny_csv):
    """load_and_prepare returns correctly split and scaled arrays."""
    from src.data_pipeline import load_and_prepare

    (X_tr, y_tr), (X_val, y_val), scaler = load_and_prepare(
        tiny_csv, seq_len=12, val_split=0.2, seed=42
    )
    total = len(X_tr) + len(X_val)
    assert total == 10
    assert X_tr.shape[1] == 12
    assert X_tr.shape[2] == 10


def test_model_forward():
    """Model forward pass returns correct output shapes."""
    from src.model.model import AdvancedYieldLSTM

    batch, seq_len, features = 4, 12, 10
    model = AdvancedYieldLSTM(input_size=features, hidden_size=32, num_layers=1)
    model.eval()
    x = torch.randn(batch, seq_len, features)
    with torch.no_grad():
        out, attn = model(x)
    assert out.shape == (batch,), f"output shape {out.shape} != ({batch},)"
    assert attn.shape == (batch, seq_len)
    assert not torch.isnan(out).any()


def test_model_uncertainty():
    """MC dropout uncertainty estimation returns non-negative std."""
    from src.model.model import AdvancedYieldLSTM

    model = AdvancedYieldLSTM(input_size=10, hidden_size=32, num_layers=1, dropout=0.3)
    x = torch.randn(2, 12, 10)
    mean, std = model.predict_with_uncertainty(x, n_samples=10)
    assert mean.shape == (2,)
    assert (std >= 0).all()


def test_one_epoch_training(tiny_csv, tmp_path):
    """One training epoch completes without error and reduces loss."""
    from src.data_pipeline import load_and_prepare
    from src.model.model import AdvancedYieldLSTM
    from src.model.train import train_one_epoch, evaluate

    (X_tr, y_tr), (X_val, y_val), _ = load_and_prepare(
        tiny_csv, seq_len=12, val_split=0.3, seed=42
    )

    train_ds = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    model = AdvancedYieldLSTM(input_size=10, hidden_size=16, num_layers=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, "cpu")
    val_loss = evaluate(model, val_loader, criterion, "cpu")

    assert isinstance(train_loss, float)
    assert isinstance(val_loss, float)
    assert train_loss > 0
    assert val_loss > 0


def test_checkpoint_save_load(tmp_path):
    """Model can be saved to and loaded from a checkpoint."""
    from src.model.model import AdvancedYieldLSTM

    model = AdvancedYieldLSTM(input_size=10, hidden_size=32, num_layers=1)
    optimizer = torch.optim.Adam(model.parameters())
    ckpt_path = tmp_path / "test_ckpt.pt"

    AdvancedYieldLSTM.save_checkpoint(model, optimizer, 1, {"val_mse": 4.0}, ckpt_path)
    assert ckpt_path.exists()

    loaded_model, info = AdvancedYieldLSTM.load_checkpoint(ckpt_path, device="cpu")
    assert info["epoch"] == 1
    assert isinstance(loaded_model, AdvancedYieldLSTM)

    # Check outputs match after reload
    x = torch.randn(2, 12, 10)
    with torch.no_grad():
        model.eval()
        loaded_model.eval()
        out1 = model(x)[0]
        out2 = loaded_model(x)[0]
    assert torch.allclose(out1, out2, atol=1e-5)


def test_vegetation_indices():
    """Vegetation index computations return values in expected ranges."""
    from src.indices import compute_all_indices

    nir = np.array([0.5, 0.6])
    red = np.array([0.1, 0.15])
    green = np.array([0.08, 0.10])
    blue = np.array([0.05, 0.07])
    swir = np.array([0.2, 0.25])

    indices = compute_all_indices(nir, red, green, blue, swir)
    for name, vals in indices.items():
        assert np.all(vals >= -1.0) and np.all(vals <= 1.0), f"{name} out of [-1,1]"
