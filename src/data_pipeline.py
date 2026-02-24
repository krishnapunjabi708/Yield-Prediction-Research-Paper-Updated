"""
src/data_pipeline.py
=====================
Data loading, sequence construction, and preprocessing utilities.

Corresponds to Methods §3.1 (Data Preparation) of:
  "Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional
   Attention Enhanced LSTM"

Functions
---------
load_and_prepare     — entry point: CSV → train/val numpy arrays + scaler
load_csv             — load and validate raw CSV
build_sequences      — pivot long-format DataFrame into (N, seq_len, n_features)
prepare_field_data   — prepare real field + soil data for inference (from v6.py)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "NDVI", "EVI", "SAVI", "NDWI", "LSWI",
    "temperature", "precipitation", "humidity",
    "soil_moisture", "soil_organic_matter",
]
TARGET_COL = "yield_t_ha"


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load and minimally validate the raw long-format CSV.

    Args:
        path: Path to CSV with columns: sample_id, timestep, features…, yield_t_ha.

    Returns:
        Validated DataFrame.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    required = {"sample_id", "timestep", TARGET_COL} | set(FEATURE_COLS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in data: {missing}")
    return df


def build_sequences(
    df: pd.DataFrame,
    seq_len: int = 12,
    feature_cols: list[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pivot long-format DataFrame into 3-D sequence arrays.

    Each sample (grouped by sample_id) must have exactly seq_len timesteps.
    Samples with a different count are padded (zero) or truncated.

    Args:
        df:           Long-format DataFrame with sample_id, timestep, features.
        seq_len:      Target sequence length (number of timesteps).
        feature_cols: List of feature column names (defaults to FEATURE_COLS).

    Returns:
        X: (N, seq_len, n_features) float64 array.
        y: (N,) float64 array of yield values.
    """
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    X_list, y_list = [], []
    for sid, group in df.groupby("sample_id"):
        group = group.sort_values("timestep")
        feats = group[feature_cols].values  # (T, F)
        label = group[TARGET_COL].iloc[0]

        T, F = feats.shape
        if T >= seq_len:
            feats = feats[:seq_len]
        else:
            pad = np.zeros((seq_len - T, F))
            feats = np.vstack([feats, pad])

        X_list.append(feats)
        y_list.append(label)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def load_and_prepare(
    data_path: str | Path,
    seq_len: int = 12,
    val_split: float = 0.2,
    seed: int = 42,
    feature_cols: list[str] | None = None,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
    StandardScaler,
]:
    """End-to-end data preparation pipeline.

    Loads CSV, builds sequences, splits train/val, fits StandardScaler on
    training features only (prevents data leakage).

    Args:
        data_path:    Path to synthetic or real CSV.
        seq_len:      Sequence length (timesteps).
        val_split:    Fraction of data reserved for validation.
        seed:         Random seed for reproducible split.
        feature_cols: Override default FEATURE_COLS.

    Returns:
        (X_train, y_train), (X_val, y_val), fitted_scaler
    """
    df = load_csv(data_path)
    X, y = build_sequences(df, seq_len=seq_len, feature_cols=feature_cols)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=seed
    )

    # Standardise features: fit on train, transform both
    N_tr, T, F = X_train.shape
    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, F)
    X_val_2d = X_val.reshape(-1, F)
    X_train_2d = scaler.fit_transform(X_train_2d)
    X_val_2d = scaler.transform(X_val_2d)

    X_train = X_train_2d.reshape(N_tr, T, F)
    X_val = X_val_2d.reshape(-1, T, F)

    return (X_train, y_train), (X_val, y_val), scaler


def prepare_field_data(
    df: pd.DataFrame,
    soil_data: dict | None = None,
    seq_len: int = 12,
    scaler: StandardScaler | None = None,
) -> np.ndarray:
    """Prepare real field observation data for inference.

    Combines satellite-derived time series with optional soil covariate data
    and returns a scaled sequence array ready for model input.

    Args:
        df:        DataFrame with columns: timestep + vegetation index columns.
                   Derived from Google Earth Engine or sample_field_data.csv.
        soil_data: Dict with keys matching soil feature columns
                   (soil_moisture, soil_organic_matter). If None, defaults
                   of 0.3 and 2.0 are used.
        seq_len:   Target sequence length.
        scaler:    Fitted StandardScaler from training. If None, raw values used.

    Returns:
        X: (1, seq_len, n_features) float32 array ready for torch.
    """
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    # Build base feature matrix
    feats = df[feature_cols].values.astype(np.float32)

    # Pad / truncate to seq_len
    T, F = feats.shape
    if T >= seq_len:
        feats = feats[:seq_len]
    else:
        pad = np.zeros((seq_len - T, F))
        feats = np.vstack([feats, pad])

    # Fill any missing feature columns with defaults
    all_feats = []
    for col in FEATURE_COLS:
        if col in feature_cols:
            idx = feature_cols.index(col)
            all_feats.append(feats[:, idx : idx + 1])
        elif col in ("soil_moisture", "soil_organic_matter"):
            default = (soil_data or {}).get(col, 0.3 if col == "soil_moisture" else 2.0)
            all_feats.append(np.full((seq_len, 1), default, dtype=np.float32))
        else:
            all_feats.append(np.zeros((seq_len, 1), dtype=np.float32))

    X = np.concatenate(all_feats, axis=1)[np.newaxis]  # (1, seq_len, F)

    if scaler is not None:
        N, T2, F2 = X.shape
        X = scaler.transform(X.reshape(-1, F2)).reshape(N, T2, F2).astype(np.float32)

    return X
