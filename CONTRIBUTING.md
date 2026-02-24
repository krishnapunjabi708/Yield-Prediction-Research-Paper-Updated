# Contributing

Thank you for your interest in contributing to this project!

## How to Re-run Experiments

1. Fork and clone the repository
2. Create a conda environment: `conda env create -f environment.yml`
3. Run `bash run_all.sh` to verify everything works end-to-end
4. Make your changes, then run `pytest tests/ -v` before submitting a PR

## Citing This Work

If you build on this repository, please cite the manuscript:

```bibtex
@article{author2024satellite,
  title   = {Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional Attention Enhanced LSTM},
  author  = {PLACEHOLDER_AUTHOR},
  journal = {Computers \& Geosciences},
  year    = {2024},
  note    = {Under review}
}
```

## Code Style

- Follow PEP 8
- Add type hints for public functions
- Add docstrings referencing the relevant Methods section
- Run `pytest` before submitting PRs

## Reporting Issues

Open a GitHub issue with:
- Your OS and Python version
- Output of `pip freeze`
- The exact error message
