"""
data/synthetic_generator.py
============================
Generates the synthetic crop yield dataset used in the manuscript:
  "Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional
   Attention Enhanced LSTM"

Dataset description (Methods §3.1):
  - 2000 simulated field-season samples
  - 12 monthly timesteps per sample
  - Features per timestep: NDVI, EVI, SAVI, NDWI, LSWI (5 vegetation indices)
    + temperature, precipitation, humidity (3 climate vars)
    + soil moisture, soil organic matter (2 soil vars) = 10 features
  - Target: seasonal crop yield in t/ha (range ~2–12)

Seed 42 reproduces the exact dataset used for reported paper metrics.

Usage
-----
    python data/synthetic_generator.py --seed 42 --n_samples 2000 --out data/synthetic.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "NDVI", "EVI", "SAVI", "NDWI", "LSWI",
    "temperature", "precipitation", "humidity",
    "soil_moisture", "soil_organic_matter",
]


def generate_synthetic_dataset(
    n_samples: int = 2000,
    seq_len: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic satellite + yield dataset.

    Args:
        n_samples: Number of field-season samples.
        seq_len:   Number of monthly timesteps.
        seed:      Random seed for reproducibility.

    Returns:
        DataFrame with columns: sample_id, timestep, NDVI, EVI, SAVI, NDWI,
        LSWI, temperature, precipitation, humidity, soil_moisture,
        soil_organic_matter, yield_t_ha.
    """
    rng = np.random.default_rng(seed)

    records = []
    for s in range(n_samples):
        # Base yield driven by hidden soil quality factor
        soil_quality = rng.uniform(0.4, 1.0)
        base_yield = 3.0 + 8.0 * soil_quality + rng.normal(0, 0.5)

        # Seasonal phenology envelope (Gaussian peak at mid-season)
        t_axis = np.arange(seq_len)
        peak = rng.integers(4, 9)
        width = rng.uniform(2.0, 4.0)
        phenology = np.exp(-0.5 * ((t_axis - peak) / width) ** 2)

        for t in range(seq_len):
            ph = phenology[t]

            # Vegetation indices — correlated with phenology and soil quality
            ndvi = np.clip(0.2 + 0.6 * ph * soil_quality + rng.normal(0, 0.05), 0, 1)
            evi = np.clip(0.1 + 0.5 * ph * soil_quality + rng.normal(0, 0.04), 0, 1)
            savi = np.clip(ndvi * 0.85 + rng.normal(0, 0.03), 0, 1)
            ndwi = np.clip(-0.1 + 0.4 * ph + rng.normal(0, 0.05), -1, 1)
            lswi = np.clip(-0.05 + 0.35 * ph + rng.normal(0, 0.04), -1, 1)

            # Climate variables — seasonal pattern
            temperature = 15 + 10 * np.sin(np.pi * t / seq_len) + rng.normal(0, 1.5)
            precipitation = max(0.0, 50 + 30 * ph + rng.normal(0, 10))
            humidity = np.clip(40 + 30 * ph + rng.normal(0, 5), 20, 95)

            # Soil variables — relatively stable within a season
            soil_moisture = np.clip(
                0.3 * soil_quality + 0.1 * ph + rng.normal(0, 0.02), 0.05, 0.6
            )
            soil_om = np.clip(soil_quality * 4.0 + rng.normal(0, 0.1), 0.5, 6.0)

            records.append(
                {
                    "sample_id": s,
                    "timestep": t,
                    "NDVI": round(float(ndvi), 4),
                    "EVI": round(float(evi), 4),
                    "SAVI": round(float(savi), 4),
                    "NDWI": round(float(ndwi), 4),
                    "LSWI": round(float(lswi), 4),
                    "temperature": round(float(temperature), 2),
                    "precipitation": round(float(precipitation), 2),
                    "humidity": round(float(humidity), 2),
                    "soil_moisture": round(float(soil_moisture), 4),
                    "soil_organic_matter": round(float(soil_om), 4),
                    "yield_t_ha": round(float(np.clip(base_yield, 1.5, 13.0)), 3),
                }
            )

    df = pd.DataFrame(records)
    return df


def write_sample_csv(out_path: str | Path, n_rows: int = 10) -> None:
    """Write a small sample CSV (10 rows) for quick inspection."""
    df = generate_synthetic_dataset(n_samples=n_rows // 12 + 1, seed=42)
    df.head(n_rows).to_csv(out_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic crop yield dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_samples", type=int, default=2000)
    parser.add_argument("--seq_len", type=int, default=12)
    parser.add_argument("--out", type=str, default="data/synthetic.csv")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.n_samples} samples (seed={args.seed}) …")
    df = generate_synthetic_dataset(args.n_samples, args.seq_len, args.seed)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows → {out_path}")
    print(df[["NDVI", "EVI", "temperature", "yield_t_ha"]].describe().round(3))
