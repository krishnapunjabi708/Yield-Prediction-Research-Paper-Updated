"""
src/ee_utils.py
===============
Google Earth Engine initialisation and satellite data retrieval helpers.

Before using GEE, authenticate once:

    $ earthengine authenticate
    $ earthengine set_project YOUR_GCP_PROJECT_ID

If EE is unavailable or authentication fails, all functions fall back to
loading data from data/sample_field_data.csv automatically.

References: Methods §2.2 (Remote Sensing Data) of the manuscript.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# ------------------------------------------------------------------
# GEE availability check (lazy import)
# ------------------------------------------------------------------
_EE_AVAILABLE = False
try:
    import ee  # type: ignore
    _EE_AVAILABLE = True
except ImportError:
    warnings.warn(
        "earthengine-api not installed. Running in offline/sample-data mode.",
        ImportWarning,
        stacklevel=2,
    )


def is_ee_available() -> bool:
    """Return True if the earthengine-api package is installed."""
    return _EE_AVAILABLE


def initialize_ee(project: Optional[str] = None) -> bool:
    """Initialise Earth Engine. Returns True on success, False on failure.

    Args:
        project: GCP project ID. If None, uses previously authenticated default.

    Returns:
        True if EE was successfully initialised.
    """
    if not _EE_AVAILABLE:
        return False
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        return True
    except Exception as exc:
        warnings.warn(f"EE initialisation failed: {exc}", RuntimeWarning, stacklevel=2)
        return False


def fetch_vegetation_indices(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    buffer_m: int = 500,
) -> pd.DataFrame:
    """Fetch monthly mean vegetation indices for a point from Sentinel-2.

    Returns a DataFrame with monthly NDVI, EVI, SAVI, NDWI, LSWI values.
    Falls back to sample data if EE is unavailable.

    Args:
        lat:        Latitude of field centre.
        lon:        Longitude of field centre.
        start_date: ISO date string, e.g. '2023-01-01'.
        end_date:   ISO date string, e.g. '2023-12-31'.
        buffer_m:   Buffer radius around point (metres).

    Returns:
        DataFrame with columns: timestep, NDVI, EVI, SAVI, NDWI, LSWI,
        temperature, precipitation, humidity.
    """
    if not _EE_AVAILABLE:
        return _load_sample_fallback()

    try:
        point = ee.Geometry.Point([lon, lat]).buffer(buffer_m)

        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(point)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
            .map(_compute_indices)
        )

        monthly = _aggregate_monthly(collection, point, start_date, end_date)
        df = pd.DataFrame(monthly)
        df["timestep"] = range(len(df))
        return df

    except Exception as exc:
        warnings.warn(
            f"EE fetch failed: {exc}. Using sample fallback data.", RuntimeWarning
        )
        return _load_sample_fallback()


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _compute_indices(img: "ee.Image") -> "ee.Image":  # type: ignore
    """Add vegetation index bands to a Sentinel-2 image."""
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    evi = img.expression(
        "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
        {"NIR": img.select("B8"), "RED": img.select("B4"), "BLUE": img.select("B2")},
    ).rename("EVI")
    savi = img.expression(
        "1.5 * (NIR - RED) / (NIR + RED + 0.5)",
        {"NIR": img.select("B8"), "RED": img.select("B4")},
    ).rename("SAVI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    lswi = img.normalizedDifference(["B8", "B11"]).rename("LSWI")
    return img.addBands([ndvi, evi, savi, ndwi, lswi])


def _aggregate_monthly(
    collection: "ee.ImageCollection",  # type: ignore
    region: "ee.Geometry",  # type: ignore
    start_date: str,
    end_date: str,
) -> list[dict]:
    """Aggregate image collection to monthly means (server-side EE call)."""
    import datetime

    start = datetime.date.fromisoformat(start_date)
    end = datetime.date.fromisoformat(end_date)

    records = []
    current = start.replace(day=1)
    while current <= end:
        next_month = (current.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
        monthly = collection.filterDate(
            current.isoformat(), min(next_month, end).isoformat()
        )
        means = (
            monthly.mean()
            .reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=region,
                scale=10,
                maxPixels=1e9,
            )
            .getInfo()
        )
        records.append(
            {
                "date": current.isoformat(),
                "NDVI": means.get("NDVI", np.nan),
                "EVI": means.get("EVI", np.nan),
                "SAVI": means.get("SAVI", np.nan),
                "NDWI": means.get("NDWI", np.nan),
                "LSWI": means.get("LSWI", np.nan),
                "temperature": np.nan,
                "precipitation": np.nan,
                "humidity": np.nan,
            }
        )
        current = next_month

    return records


def _load_sample_fallback() -> pd.DataFrame:
    """Load built-in sample data when EE is unavailable."""
    sample_path = Path(__file__).parents[1] / "data" / "sample_field_data.csv"
    if sample_path.exists():
        df = pd.read_csv(sample_path)
        # Return the first sample's time series
        first_id = df["sample_id"].iloc[0]
        sample = df[df["sample_id"] == first_id].copy()
        sample = sample.reset_index(drop=True)
        sample["timestep"] = range(len(sample))
        return sample
    # Absolute fallback: synthetic single sample
    from data.synthetic_generator import generate_synthetic_dataset
    df = generate_synthetic_dataset(n_samples=1, seed=0)
    return df
