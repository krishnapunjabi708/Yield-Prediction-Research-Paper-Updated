#!/usr/bin/env bash
# setup.sh — One-shot environment setup helper
set -euo pipefail

echo "Setting up sat-yield environment..."

if command -v conda &>/dev/null; then
    conda env create -f environment.yml --force
    echo "✓ Conda env 'sat-yield' created."
    echo "  Activate with: conda activate sat-yield"
    conda run -n sat-yield pip install -e .
else
    echo "Conda not found — using pip + venv"
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
    pip install -e .
    echo "✓ venv created at .venv/"
    echo "  Activate with: source .venv/bin/activate"
fi

echo ""
echo "Setup complete. Run: bash run_all.sh"
