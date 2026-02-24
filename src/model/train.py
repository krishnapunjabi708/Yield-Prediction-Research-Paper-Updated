"""
src/model/train.py
==================
Training script for AdvancedYieldLSTM.

Corresponds to Methods §3.3 (Training Protocol) of the manuscript:
  "Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional
   Attention Enhanced LSTM"

Usage
-----
    python -m src.model.train --data_path data/synthetic.csv --epochs 50 --seed 42
    python -m src.model.train --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# Add project root to path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_pipeline import load_and_prepare
from src.model.model import AdvancedYieldLSTM
from src.utils import set_seed, get_device


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: AdvancedYieldLSTM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        preds, _ = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: AdvancedYieldLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> float:
    """Evaluate model on a DataLoader and return mean MSE loss."""
    model.eval()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        preds, _ = model(X_batch)
        loss = criterion(preds, y_batch)
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(cfg: dict) -> None:
    """Full training procedure with early stopping and checkpoint saving.

    Args:
        cfg: Configuration dictionary (from CLI args or YAML config).
    """
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "cpu"))
    save_dir = Path(cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print(f"[train] Loading data from: {cfg['data_path']}")
    (X_train, y_train), (X_val, y_val), scaler = load_and_prepare(
        cfg["data_path"],
        seq_len=cfg.get("seq_len", 12),
        val_split=cfg.get("val_split", 0.2),
        seed=cfg["seed"],
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

    input_size = X_train.shape[-1]
    print(f"[train] input_size={input_size}, train={len(train_ds)}, val={len(val_ds)}")

    # ------------------------------------------------------------------
    # Model, optimizer, scheduler
    # ------------------------------------------------------------------
    model = AdvancedYieldLSTM(
        input_size=input_size,
        hidden_size=cfg.get("hidden_size", 128),
        num_layers=cfg.get("num_layers", 2),
        dropout=cfg.get("dropout", 0.3),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )
    criterion = nn.MSELoss()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_val_loss = float("inf")
    patience_counter = 0
    early_stop_patience = cfg.get("early_stop_patience", 10)

    log_path = save_dir / "training_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "time_s"])

    print(f"[train] Starting training for up to {cfg['epochs']} epochs on {device}")
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch:>4}/{cfg['epochs']} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"lr={lr_now:.2e} | {elapsed:.1f}s"
        )

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, lr_now, elapsed])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            AdvancedYieldLSTM.save_checkpoint(
                model,
                optimizer,
                epoch,
                {"val_mse": val_loss},
                save_dir / "best_model.pt",
            )
            print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"[train] Early stopping triggered at epoch {epoch}.")
                break

    # Save final model as well
    AdvancedYieldLSTM.save_checkpoint(
        model, optimizer, epoch, {"val_mse": val_loss}, save_dir / "last_model.pt"
    )

    # Save scaler for inference
    import joblib
    joblib.dump(scaler, save_dir / "scaler.pkl")

    summary = {"best_val_mse": best_val_loss, "best_val_rmse": float(best_val_loss ** 0.5)}
    with open(save_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[train] Done. Best val RMSE: {summary['best_val_rmse']:.4f}")
    print(f"[train] Artifacts saved to: {save_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> dict:
    parser = argparse.ArgumentParser(
        description="Train AdvancedYieldLSTM on satellite crop yield data."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--data_path", type=str, default="data/synthetic.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="results/checkpoints")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seq_len", type=int, default=12)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--early_stop_patience", type=int, default=10)

    args = parser.parse_args()
    cfg = vars(args)

    # YAML overrides
    if args.config:
        with open(args.config) as f:
            yaml_cfg = yaml.safe_load(f)
        cfg.update({k: v for k, v in yaml_cfg.items() if v is not None})

    return cfg


if __name__ == "__main__":
    train(parse_args())
