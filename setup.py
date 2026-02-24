"""
setup.py — Minimal package setup for pip install -e .
"""
from setuptools import setup, find_packages

setup(
    name="sat-yield",
    version="1.0.0",
    description="Bidirectional Attention-Enhanced LSTM for Satellite Crop Yield Prediction",
    author="PLACEHOLDER_AUTHOR",
    author_email="PLACEHOLDER_EMAIL",
    license="MIT",
    packages=find_packages(include=["src", "src.*", "data", "data.*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.26.0",
        "pandas>=2.1.1",
        "torch>=2.1.0",
        "scikit-learn>=1.3.0",
        "streamlit>=1.28.0",
        "plotly>=5.18.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "joblib>=1.3.0",
        "matplotlib>=3.8.0",
    ],
    extras_require={
        "gee": ["earthengine-api>=0.1.374"],
        "geo": ["geopandas>=0.14.0", "folium>=0.14.0", "streamlit-folium>=0.15.0"],
        "report": ["fpdf>=1.7.2"],
        "dev": ["pytest>=8.4.3"],
    },
)
