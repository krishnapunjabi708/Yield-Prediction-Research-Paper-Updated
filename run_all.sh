#!/usr/bin/env bash
# =============================================================================
# run_all.sh — Full reproduction pipeline
# =============================================================================
# Sequential script to reproduce training, evaluation, and launch the app.
# Usage:
#   bash run_all.sh [--quick]   (--quick reduces epochs to 5 for CI/testing)
# =============================================================================

set -euo pipefail

QUICK=0
for arg in "$@"; do
  [ "$arg" == "--quick" ] && QUICK=1
done

EPOCHS=50
[ "$QUICK" -eq 1 ] && EPOCHS=5

echo "========================================================"
echo "  Satellite Crop Yield Prediction — Reproduction Script"
echo "  Epochs: $EPOCHS | Quick mode: $QUICK"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 0: Environment check
# ---------------------------------------------------------------------------
echo ""
echo ">>> [0/5] Checking Python environment..."
python --version
python -c "import torch; print('PyTorch:', torch.__version__)"

# ---------------------------------------------------------------------------
# Step 1: Generate synthetic dataset
# ---------------------------------------------------------------------------
echo ""
echo ">>> [1/5] Generating synthetic dataset (seed=42, n=2000)..."
python data/synthetic_generator.py --seed 42 --n_samples 2000 --out data/synthetic.csv
echo "    ✓ Saved: data/synthetic.csv"

# Also write sample CSV for the Streamlit app fallback
python data/synthetic_generator.py --seed 42 --n_samples 10 --out data/sample_field_data.csv
echo "    ✓ Saved: data/sample_field_data.csv"

# ---------------------------------------------------------------------------
# Step 2: Run tests
# ---------------------------------------------------------------------------
echo ""
echo ">>> [2/5] Running unit tests..."
pytest tests/ -v --tb=short
echo "    ✓ All tests passed"

# ---------------------------------------------------------------------------
# Step 3: Train model
# ---------------------------------------------------------------------------
echo ""
echo ">>> [3/5] Training AdvancedYieldLSTM (epochs=$EPOCHS, seed=42)..."
python -m src.model.train \
    --data_path data/synthetic.csv \
    --epochs "$EPOCHS" \
    --batch_size 32 \
    --lr 0.001 \
    --seed 42 \
    --hidden_size 128 \
    --num_layers 2 \
    --dropout 0.3 \
    --save_dir results/checkpoints \
    --device cpu

echo "    ✓ Checkpoint saved: results/checkpoints/best_model.pt"

# ---------------------------------------------------------------------------
# Step 4: Evaluate
# ---------------------------------------------------------------------------
echo ""
echo ">>> [4/5] Evaluating model on validation set..."
python -m src.evaluate \
    --checkpoint results/checkpoints/best_model.pt \
    --data_path data/synthetic.csv \
    --out_dir results/ \
    --seed 42

echo "    ✓ Metrics saved: results/metrics.json"
echo "    ✓ Plots saved:   results/scatter_plot.png, results/residual_plot.png"

# Print metrics
echo ""
echo "    Evaluation Metrics:"
python -c "
import json, sys
m = json.load(open('results/metrics.json'))
for k, v in m.items():
    print(f'      {k}: {v}')
"

# ---------------------------------------------------------------------------
# Step 5: Launch Streamlit app (optional)
# ---------------------------------------------------------------------------
echo ""
if [ "$QUICK" -eq 1 ]; then
    echo ">>> [5/5] Skipping Streamlit launch in quick mode."
else
    echo ">>> [5/5] Launching Streamlit app (background)..."
    echo "    Access at: http://localhost:8501"
    echo "    Stop with: pkill -f 'streamlit run'"
    streamlit run src/app.py --server.headless true &
    STREAMLIT_PID=$!
    sleep 5
    if kill -0 "$STREAMLIT_PID" 2>/dev/null; then
        echo "    ✓ Streamlit running (PID=$STREAMLIT_PID)"
    else
        echo "    ✗ Streamlit failed to start. Run manually: streamlit run src/app.py"
    fi
fi

echo ""
echo "========================================================"
echo "  ✓ Reproduction complete!"
echo "  Results directory: results/"
echo "  Key files:"
echo "    - results/checkpoints/best_model.pt"
echo "    - results/metrics.json"
echo "    - results/scatter_plot.png"
echo "========================================================"
