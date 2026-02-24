# Reproducibility Checklist

**Manuscript:** Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional Attention Enhanced LSTM  
**Journal:** Computers & Geosciences | Previous MS No.: CAGEO-XXXX

---

## Step-by-Step Reproduction

### 1. Environment Setup

```bash
# Recommended: conda
conda env create -f environment.yml
conda activate sat-yield

# Alternative: pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**Tested configurations:**
- Python 3.10.x, PyTorch 2.1.0, Ubuntu 22.04 / macOS 13+
- CPU-only: ~5 min for 50 epochs on 2000 synthetic samples
- NVIDIA A100 GPU: <30 seconds

---

### 2. Generate Data

```bash
python data/synthetic_generator.py --seed 42 --n_samples 2000 --out data/synthetic.csv
```

This creates the exact 2000-sample dataset from the manuscript (Methods §3.1).  
The generator uses `numpy.random.default_rng(42)` for full reproducibility.

---

### 3. Run Tests

```bash
pytest tests/ -v
```

Expected: **7 tests pass** in < 60 seconds on CPU.

---

### 4. Train Model

```bash
python -m src.model.train --config configs/default.yaml
```

Or with explicit arguments:

```bash
python -m src.model.train \
    --data_path data/synthetic.csv \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.001 \
    --seed 42 \
    --hidden_size 128 \
    --num_layers 2 \
    --dropout 0.3 \
    --save_dir results/checkpoints
```

Training produces:
- `results/checkpoints/best_model.pt`
- `results/checkpoints/last_model.pt`
- `results/checkpoints/training_log.csv`
- `results/checkpoints/train_summary.json`

---

### 5. Evaluate

```bash
python -m src.evaluate \
    --checkpoint results/checkpoints/best_model.pt \
    --data_path data/synthetic.csv \
    --out_dir results/ \
    --seed 42
```

**Expected approximate metrics** (seed=42, synthetic validation set):

| Metric | Expected Value | Acceptable Range |
|--------|---------------|-----------------|
| R²     | 0.87          | 0.84 – 0.90     |
| RMSE   | 2.15 t/ha     | 1.9 – 2.4       |
| MAE    | 1.65 t/ha     | 1.4 – 1.9       |
| MAPE   | 8.3%          | 7.0 – 10.0%     |

> **Note:** Small variations are expected due to floating-point differences
> across hardware and OS. Values should fall within the "Acceptable Range"
> column. If results deviate significantly, verify:
> 1. Same random seed (`--seed 42`)
> 2. Same PyTorch version (`torch==2.1.0`)
> 3. `torch.backends.cudnn.deterministic = True` (set in `src/utils.py`)

---

### 6. Reproduce Paper Figures

Open and run the Jupyter notebook:

```bash
jupyter notebook notebooks/reproduce_results.ipynb
```

The notebook executes all cells top-to-bottom, producing:
- Training/validation loss curves
- Predicted vs Observed scatter plot (Figure 4 in manuscript)
- Temporal attention weight heatmap (Figure 5)
- Table of evaluation metrics

---

### 7. Run the Streamlit App

```bash
streamlit run src/app.py
```

Open http://localhost:8501.  
Toggle **"Use sample data (no GEE)"** to run without GEE credentials.

---

### 8. Run Everything at Once

```bash
bash run_all.sh         # full run (50 epochs)
bash run_all.sh --quick # smoke test (5 epochs, skips app launch)
```

---

## Submitting to Computers & Geosciences

When preparing the revised submission, include in the **cover letter**:

> "All source code, trained model checkpoints (seed=42), and step-by-step
> instructions to reproduce all results in this manuscript are publicly
> available at:
>
> https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction
> (Zenodo DOI: https://doi.org/YOUR_ZENODO_DOI)
>
> This repository reproduces the reported metrics (R²=0.87, RMSE=2.15 t/ha)
> on the synthetic validation set using the commands in `run_all.sh`."

To generate a Zenodo DOI:
1. Link your GitHub repo at https://zenodo.org/account/settings/github/
2. Create a tagged release: `git tag v1.0.0 && git push origin v1.0.0`
3. Zenodo will auto-archive and assign a DOI.

---

## Reproducibility Seed & Hardware Log

| Parameter       | Value                  |
|----------------|------------------------|
| Python seed     | 42                     |
| NumPy seed      | 42                     |
| PyTorch seed    | 42                     |
| cuDNN deterministic | True              |
| Training hardware | CPU (reference)      |
| n_samples       | 2000                   |
| val_split       | 0.2                    |
| epochs          | 50 (early stop at ~35) |
| batch_size      | 32                     |
| optimizer       | AdamW (lr=1e-3, wd=1e-4)|
| LR scheduler    | ReduceLROnPlateau      |
