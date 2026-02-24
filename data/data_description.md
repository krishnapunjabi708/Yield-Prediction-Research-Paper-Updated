# Data Description

## Dataset Overview

The repository includes two CSV datasets:

### 1. `synthetic.csv` (generated via `data/synthetic_generator.py`)

Full training/evaluation dataset (2000 samples × 12 timesteps = 24,000 rows).

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `sample_id` | int | 0–1999 | Unique field-season identifier |
| `timestep` | int | 0–11 | Monthly timestep (0=January) |
| `NDVI` | float | [0, 1] | Normalized Difference Vegetation Index |
| `EVI` | float | [0, 1] | Enhanced Vegetation Index |
| `SAVI` | float | [0, 1] | Soil-Adjusted Vegetation Index |
| `NDWI` | float | [-1, 1] | Normalized Difference Water Index |
| `LSWI` | float | [-1, 1] | Land Surface Water Index |
| `temperature` | float | ~5–40 °C | Monthly mean temperature |
| `precipitation` | float | 0–150 mm | Monthly total precipitation |
| `humidity` | float | 20–95% | Monthly mean relative humidity |
| `soil_moisture` | float | 0.05–0.60 | Volumetric soil water content |
| `soil_organic_matter` | float | 0.5–6.0% | Soil organic matter content |
| `yield_t_ha` | float | 1.5–13.0 | Crop yield (tonnes per hectare) |

### 2. `sample_field_data.csv`

One 12-timestep field record (12 rows) used as the Streamlit app fallback when
Google Earth Engine is unavailable. Same schema as `synthetic.csv`.

## Generation

```bash
python data/synthetic_generator.py --seed 42 --n_samples 2000 --out data/synthetic.csv
```

The synthetic generation procedure follows the description in Methods §3.1 of
the manuscript, with a phenology-driven vegetation index seasonal cycle
modulated by a latent soil quality factor that controls final yield.

## Real Data (GEE mode)

When running in GEE mode, the app fetches:
- **Sentinel-2 SR** (10 m, COPERNICUS/S2_SR_HARMONIZED) for NDVI/EVI/SAVI/NDWI/LSWI
- **ERA5-Land** for temperature/precipitation/humidity (via Google Earth Engine)
- **SoilGrids** API or user-supplied soil parameters
