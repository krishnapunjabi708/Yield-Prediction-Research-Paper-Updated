"""
src/evaluate.py
===============
Model evaluation: metrics, plots, and JSON output.

Computes RMSE, MAE, MAPE, R² on the held-out validation/test set.
Corresponds to Methods §3.4 (Evaluation Metrics) of the manuscript.

Usage
-----
    python -m src.evaluate \\
        --checkpoint results/checkpoints/best_model.pt \\
        --data_path data/synthetic.csv \\
        --out_dir results/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import load_and_prepare
from src.model.model import AdvancedYieldLSTM
from src.utils import set_seed


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics.

    Args:
        y_true: Ground-truth yield values.
        y_pred: Predicted yield values.

    Returns:
        Dict with R2, RMSE, MAE, MAPE.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # MAPE — guard against zero targets
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {"R2": round(r2, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4), "MAPE": round(mape, 4)}


# ---------------------------------------------------------------------------
# Evaluation pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model(
    checkpoint_path: str | Path,
    data_path: str | Path,
    out_dir: str | Path = "results/",
    seq_len: int = 12,
    val_split: float = 0.2,
    seed: int = 42,
    batch_size: int = 64,
    device_str: str = "cpu",
) -> dict:
    """Load checkpoint, run evaluation, save metrics and plots.

    Args:
        checkpoint_path: Path to .pt model checkpoint.
        data_path:       Path to data CSV.
        out_dir:         Directory to save metrics.json and plots.
        seq_len:         Sequence length used during training.
        val_split:       Validation split fraction.
        seed:            Random seed for reproducible data split.
        batch_size:      Inference batch size.
        device_str:      Device ('cpu' or 'cuda').

    Returns:
        metrics dict.
    """
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    _, (X_val, y_val), _ = load_and_prepare(
        data_path, seq_len=seq_len, val_split=val_split, seed=seed
    )

    # Load model
    model, info = AdvancedYieldLSTM.load_checkpoint(checkpoint_path, device=device_str)
    print(f"[evaluate] Loaded checkpoint from epoch {info['epoch']}")

    # Inference
    ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    preds_list, targets_list = [], []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device_str)
        p, _ = model(X_batch)
        preds_list.append(p.cpu().numpy())
        targets_list.append(y_batch.numpy())

    y_pred = np.concatenate(preds_list)
    y_true = np.concatenate(targets_list)

    metrics = compute_metrics(y_true, y_pred)
    print("[evaluate] Metrics:", json.dumps(metrics, indent=2))

    # Save metrics
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[evaluate] Saved metrics → {metrics_path}")

    # Save scatter plot
    _save_scatter_plot(y_true, y_pred, metrics, out_dir / "scatter_plot.png")
    _save_residual_plot(y_true, y_pred, out_dir / "residual_plot.png")

    return metrics


def _save_scatter_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict,
    path: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_true, y_pred, alpha=0.4, s=15, color="steelblue")
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1, label="1:1 line")
        ax.set_xlabel("Observed Yield (t/ha)")
        ax.set_ylabel("Predicted Yield (t/ha)")
        ax.set_title(
            f"Predicted vs Observed\nR²={metrics['R2']:.3f}  RMSE={metrics['RMSE']:.3f}"
        )
        ax.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[evaluate] Saved scatter plot → {path}")
    except Exception as e:
        print(f"[evaluate] Could not save scatter plot: {e}")


def _save_residual_plot(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt

        residuals = y_pred - y_true
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_pred, residuals, alpha=0.4, s=15, color="coral")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Predicted Yield (t/ha)")
        ax.set_ylabel("Residual (Pred − True)")
        ax.set_title("Residual Plot")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[evaluate] Saved residual plot → {path}")
    except Exception as e:
        print(f"[evaluate] Could not save residual plot: {e}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained AdvancedYieldLSTM.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_path", type=str, default="data/synthetic.csv")
    parser.add_argument("--out_dir", type=str, default="results/")
    parser.add_argument("--seq_len", type=int, default=12)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        out_dir=args.out_dir,
        seq_len=args.seq_len,
        val_split=args.val_split,
        seed=args.seed,
        batch_size=args.batch_size,
        device_str=args.device,
    )
