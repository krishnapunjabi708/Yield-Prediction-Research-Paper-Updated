# Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional Attention Enhanced LSTM

[![CI](https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## Project Summary

This repository provides the full implementation of a **Bidirectional Attention-Enhanced LSTM** (BiLSTM) model for crop yield prediction using multi-temporal satellite-derived vegetation indices (NDVI, EVI, SAVI, NDWI, LSWI) combined with soil and climate covariates. The model is trained on sequences of remote sensing features to predict end-of-season crop yield (t/ha). An interactive **Streamlit** web application allows field-level prediction without requiring a Google Earth Engine account (sample synthetic data fallback included). This work accompanies the manuscript:

> **"Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional Attention Enhanced LSTM"**  
> *Submitted to Computers & Geosciences* (Previous Manuscript No.: CAGEO-XXXX)

---

## Repository Structure

```
Advanced-Satellite-Yield-Prediction/
├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── requirements.txt
├── environment.yml
├── Dockerfile
├── run_all.sh
├── setup.sh
├── setup.py
├── configs/
│   └── default.yaml
├── .github/workflows/ci.yml
├── data/
│   ├── synthetic_generator.py
│   ├── sample_field_data.csv
│   └── data_description.md
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── ee_utils.py
│   ├── indices.py
│   ├── model/
│   │   ├── __init__.py
│   │   ├── model.py
│   │   └── train.py
│   ├── data_pipeline.py
│   ├── evaluate.py
│   └── utils.py
├── notebooks/
│   └── reproduce_results.ipynb
├── tests/
│   └── test_quick_run.py
├── results/
│   └── .gitkeep
└── docs/
    └── reproducibility.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction.git
cd Advanced-Satellite-Yield-Prediction
```

### 2. Create and activate the environment (Conda — recommended)

```bash
conda env create -f environment.yml
conda activate sat-yield
```

Or using pip only:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 3. Run tests

```bash
pytest tests/ -v
```

Expected output: all tests pass in < 60 seconds on CPU.

### 4. Generate synthetic training data

```bash
python data/synthetic_generator.py --seed 42 --n_samples 2000 --out data/synthetic.csv
```

### 5. Train the model

```bash
python -m src.model.train \
    --data_path data/synthetic.csv \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.001 \
    --seed 42 \
    --save_dir results/checkpoints
```

Or using the config file:

```bash
python -m src.model.train --config configs/default.yaml
```

### 6. Evaluate the model

```bash
python -m src.evaluate \
    --checkpoint results/checkpoints/best_model.pt \
    --data_path data/synthetic.csv \
    --out_dir results/
```

This saves `results/metrics.json` and plots.

### 7. Launch the Streamlit app

```bash
streamlit run src/app.py
```

The app opens at `http://localhost:8501`. Toggle **"Use sample data (no GEE)"** in the sidebar to run without Google Earth Engine credentials.

### 8. Run everything at once

```bash
bash run_all.sh
```

---

## Reproducing Paper Figures & Metrics

Open and run the notebook end-to-end:

```bash
jupyter notebook notebooks/reproduce_results.ipynb
```

Expected approximate metrics on the synthetic validation set (seed=42):

| Metric | Expected Value |
|--------|---------------|
| R²     | ~0.87         |
| RMSE   | ~2.15 t/ha    |
| MAE    | ~1.65 t/ha    |
| MAPE   | ~8.3%         |

> **Note**: Exact values may vary slightly with hardware/OS due to floating-point differences. Set `--seed 42` and use the same PyTorch version for maximal reproducibility.

---

## Google Earth Engine Setup

To use live satellite data instead of the synthetic fallback:

```bash
earthengine authenticate
```

Follow the browser-based OAuth flow. Then set your project:

```bash
earthengine set_project YOUR_GCP_PROJECT_ID
```

In the Streamlit app, uncheck **"Use sample data (no GEE)"** and enter your field coordinates.

If EE is unavailable, the app automatically falls back to `data/sample_field_data.csv`.

---

## Hardware Requirements

- **Minimum**: CPU-only, 8 GB RAM (training on synthetic data ~5 min for 50 epochs).
- **Recommended**: NVIDIA GPU with CUDA 11.8+, 16 GB RAM (training < 1 min).
- Set `--device cuda` to enable GPU; defaults to `cpu`.

---

## Docker

```bash
docker build -t sat-yield .
docker run -p 8501:8501 sat-yield
```

---

## Manuscript Submission Reference

This repository accompanies the manuscript submitted to **Computers & Geosciences**.  
Previous submission number: **CAGEO-XXXX** (replace with actual number).

When resubmitting, include in the cover letter:

> "The full source code, trained model checkpoints, and instructions to reproduce all results are available at: https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction (DOI: YOUR_ZENODO_DOI)"

To generate a Zenodo DOI, push a release tag and link the repo to Zenodo via https://zenodo.org/account/settings/github/.

---

## Source Files Used to Build This Repo

This repository was built using the following source files from the original research project:

- **`v6.py`** — Streamlit application logic, model definition (`AdvancedYieldLSTM`), training loop, vegetation index computation, and Earth Engine integration.
- **`Yield_Prediction.txt`** — Synthetic data generation logic, field data preprocessing (`prepare_field_data`), and evaluation utilities.
- **Manuscript DOCX** — Methods section descriptions of the BiLSTM architecture, attention mechanism, vegetation indices, and reported performance metrics.

---

## Citation

If you use this code, please cite:

```bibtex
@article{author2024satellite,
  title   = {Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional Attention Enhanced LSTM},
  author  = {Last, First and Last2, First2},
  journal = {Computers \& Geosciences},
  year    = {2024},
  note    = {Under review}
}
```

See also `CITATION.cff`.

---

## License

MIT — see [LICENSE](LICENSE).
