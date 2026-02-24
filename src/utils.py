"""
src/utils.py
============
Miscellaneous helper utilities: seeding, device selection, file I/O.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Make cuDNN deterministic (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str = "cpu") -> str:
    """Resolve device string, falling back to CPU if unavailable.

    Args:
        device_str: 'cpu', 'cuda', or 'mps'.

    Returns:
        Resolved device string.
    """
    if device_str == "cuda":
        if not torch.cuda.is_available():
            print("[utils] CUDA not available, falling back to CPU.")
            return "cpu"
    elif device_str == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            print("[utils] MPS not available, falling back to CPU.")
            return "cpu"
    return device_str
