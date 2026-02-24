"""
src/model/model.py
==================
Bidirectional Attention-Enhanced LSTM for crop yield prediction.

Implements the AdvancedYieldLSTM architecture described in:
  "Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional
   Attention Enhanced LSTM" (Sec. 3.2 — Model Architecture).

The model processes temporal sequences of satellite-derived vegetation
indices (NDVI, EVI, SAVI, NDWI, LSWI) plus soil and climate covariates,
using a bidirectional LSTM with a learned temporal attention mechanism
followed by a multi-layer regression head.

Monte Carlo dropout inference is supported for uncertainty estimation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple


class TemporalAttention(nn.Module):
    """Scaled dot-product temporal attention over LSTM hidden states.

    Args:
        hidden_dim: Dimensionality of LSTM hidden state (×2 for BiLSTM).
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, lstm_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute attention-weighted context vector.

        Args:
            lstm_out: (batch, seq_len, hidden_dim) LSTM output.

        Returns:
            context: (batch, hidden_dim) weighted sum.
            weights: (batch, seq_len) attention weights.
        """
        # (batch, seq_len, 1) → (batch, seq_len)
        scores = self.attention(lstm_out).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        # (batch, hidden_dim)
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)
        return context, weights


class AdvancedYieldLSTM(nn.Module):
    """Bidirectional LSTM with temporal attention for crop yield regression.

    Architecture (Methods §3.2):
        Input → LayerNorm → BiLSTM (n_layers) → TemporalAttention
              → Dropout → FC layers → yield scalar

    Args:
        input_size:   Number of input features per timestep.
        hidden_size:  LSTM hidden units (per direction).
        num_layers:   Number of stacked LSTM layers.
        dropout:      Dropout probability (applied between LSTM layers
                      and in the FC head).
        fc_dims:      Sizes of fully-connected hidden layers after attention.
    """

    def __init__(
        self,
        input_size: int = 10,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        fc_dims: Tuple[int, ...] = (128, 64, 32),
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_p = dropout

        # Input normalisation
        self.input_norm = nn.LayerNorm(input_size)

        # Bidirectional LSTM — output dim = hidden_size * 2
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_size * 2  # bidirectional

        self.attention = TemporalAttention(lstm_out_dim)

        # Fully-connected regression head
        layers: list[nn.Module] = []
        in_dim = lstm_out_dim
        for out_dim in fc_dims:
            layers += [nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.fc_head = nn.Sequential(*layers)

    # ------------------------------------------------------------------
    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (batch, seq_len, input_size) feature tensor.

        Returns:
            output: (batch,) predicted yield values.
            attn_weights: (batch, seq_len) attention weights (for interpretation).
        """
        x = self.input_norm(x)
        lstm_out, _ = self.lstm(x)          # (batch, seq, hidden*2)
        context, attn_weights = self.attention(lstm_out)
        output = self.fc_head(context).squeeze(-1)  # (batch,)
        return output, attn_weights

    # ------------------------------------------------------------------
    def predict_with_uncertainty(
        self, x: torch.Tensor, n_samples: int = 50
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Monte Carlo dropout inference for uncertainty estimation.

        Keeps dropout active during inference and samples `n_samples`
        forward passes to estimate predictive mean and std deviation.

        Args:
            x:         (batch, seq_len, input_size) input tensor.
            n_samples: Number of stochastic forward passes.

        Returns:
            mean: (batch,) predictive mean.
            std:  (batch,) predictive standard deviation.
        """
        self.train()  # enable dropout
        preds = torch.stack(
            [self(x)[0] for _ in range(n_samples)], dim=0
        )  # (n_samples, batch)
        self.eval()
        return preds.mean(0), preds.std(0)

    # ------------------------------------------------------------------
    @staticmethod
    def save_checkpoint(
        model: "AdvancedYieldLSTM",
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: dict,
        path: str | Path,
    ) -> None:
        """Save model checkpoint.

        Args:
            model:     The model instance.
            optimizer: Optimizer state.
            epoch:     Current epoch number.
            metrics:   Dict of metrics (e.g., {'val_rmse': 2.1}).
            path:      File path to save checkpoint.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
                "model_config": {
                    "input_size": model.input_norm.normalized_shape[0],
                    "hidden_size": model.hidden_size,
                    "num_layers": model.num_layers,
                    "dropout": model.dropout_p,
                },
            },
            path,
        )

    @staticmethod
    def load_checkpoint(
        path: str | Path,
        device: str = "cpu",
        model: Optional["AdvancedYieldLSTM"] = None,
    ) -> Tuple["AdvancedYieldLSTM", dict]:
        """Load model from checkpoint.

        Args:
            path:   Path to .pt checkpoint file.
            device: Device string ('cpu' or 'cuda').
            model:  Optional pre-instantiated model (if None, built from config).

        Returns:
            model:     Loaded model in eval mode.
            ckpt_info: Dict with epoch and metrics.
        """
        ckpt = torch.load(path, map_location=device)
        if model is None:
            cfg = ckpt["model_config"]
            model = AdvancedYieldLSTM(**cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        return model, {"epoch": ckpt["epoch"], "metrics": ckpt.get("metrics", {})}
