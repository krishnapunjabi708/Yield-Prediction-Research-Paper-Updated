"""
src/indices.py
==============
Vegetation and water index computation helpers for numpy arrays.

Used when computing indices locally (e.g., from downloaded reflectance
bands) rather than via Google Earth Engine server-side operations.

Indices implemented (Methods §2.2):
  - NDVI  : Normalized Difference Vegetation Index
  - EVI   : Enhanced Vegetation Index
  - SAVI  : Soil-Adjusted Vegetation Index
  - NDWI  : Normalized Difference Water Index
  - LSWI  : Land Surface Water Index
"""

from __future__ import annotations

import numpy as np


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - RED) / (NIR + RED).

    Args:
        nir: Near-infrared reflectance (0–1 or 0–10000 DN).
        red: Red reflectance.

    Returns:
        NDVI array clipped to [-1, 1].
    """
    denom = nir + red
    result = np.where(denom != 0, (nir - red) / denom, 0.0)
    return np.clip(result, -1.0, 1.0)


def evi(
    nir: np.ndarray,
    red: np.ndarray,
    blue: np.ndarray,
    G: float = 2.5,
    C1: float = 6.0,
    C2: float = 7.5,
    L: float = 1.0,
) -> np.ndarray:
    """EVI = G * (NIR - RED) / (NIR + C1*RED - C2*BLUE + L).

    Args:
        nir, red, blue: Band reflectance values (0–1 scale).
        G, C1, C2, L:  EVI coefficients.

    Returns:
        EVI array clipped to [-1, 1].
    """
    denom = nir + C1 * red - C2 * blue + L
    result = np.where(denom != 0, G * (nir - red) / denom, 0.0)
    return np.clip(result, -1.0, 1.0)


def savi(nir: np.ndarray, red: np.ndarray, L: float = 0.5) -> np.ndarray:
    """SAVI = 1.5 * (NIR - RED) / (NIR + RED + L).

    Args:
        nir: Near-infrared reflectance.
        red: Red reflectance.
        L:   Soil brightness correction factor (default 0.5).

    Returns:
        SAVI array.
    """
    denom = nir + red + L
    result = np.where(denom != 0, 1.5 * (nir - red) / denom, 0.0)
    return result


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDWI = (GREEN - NIR) / (GREEN + NIR).

    Args:
        green: Green band reflectance.
        nir:   Near-infrared reflectance.

    Returns:
        NDWI array clipped to [-1, 1].
    """
    denom = green + nir
    result = np.where(denom != 0, (green - nir) / denom, 0.0)
    return np.clip(result, -1.0, 1.0)


def lswi(nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """LSWI = (NIR - SWIR) / (NIR + SWIR).

    Args:
        nir:  Near-infrared reflectance.
        swir: Short-wave infrared reflectance (e.g., Sentinel-2 B11).

    Returns:
        LSWI array clipped to [-1, 1].
    """
    denom = nir + swir
    result = np.where(denom != 0, (nir - swir) / denom, 0.0)
    return np.clip(result, -1.0, 1.0)


def compute_all_indices(
    nir: np.ndarray,
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    swir: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all five vegetation/water indices at once.

    Args:
        nir, red, green, blue, swir: Band reflectance arrays (same shape).

    Returns:
        Dict mapping index name → array.
    """
    return {
        "NDVI": ndvi(nir, red),
        "EVI": evi(nir, red, blue),
        "SAVI": savi(nir, red),
        "NDWI": ndwi(green, nir),
        "LSWI": lswi(nir, swir),
    }
