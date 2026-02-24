"""
src/app.py
==========
Streamlit web application for crop yield prediction.

Provides an interactive UI for:
  1. Fetching satellite-derived vegetation indices (via Google Earth Engine
     or sample fallback data).
  2. Running AdvancedYieldLSTM inference on the processed feature sequences.
  3. Visualising temporal NDVI/EVI trends, predicted yield, and uncertainty.
  4. Exporting a PDF report of results.

Run:
    streamlit run src/app.py

Use the sidebar toggle "Use sample data (no GEE)" to bypass GEE authentication.
"""

from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ee_utils import initialize_ee, fetch_vegetation_indices, is_ee_available
from src.data_pipeline import prepare_field_data, FEATURE_COLS
from src.model.model import AdvancedYieldLSTM
from src.utils import set_seed

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Satellite Crop Yield Predictor",
    page_icon="🌾",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/wheat.png", width=60)
    st.title("🌾 Yield Predictor")
    st.markdown("**BiLSTM + Attention Model**")
    st.markdown("---")

    use_sample = st.toggle("Use sample data (no GEE)", value=True)
    st.caption(
        "Enable this to run without Google Earth Engine credentials "
        "using built-in synthetic sample data."
    )
    st.markdown("---")

    st.subheader("Field Location")
    lat = st.number_input("Latitude", value=12.97, format="%.4f")
    lon = st.number_input("Longitude", value=77.59, format="%.4f")

    st.subheader("Season")
    start_date = st.text_input("Start date", "2023-01-01")
    end_date = st.text_input("End date", "2023-12-31")

    st.markdown("---")
    st.subheader("Soil Covariates")
    soil_moisture = st.slider("Soil Moisture", 0.05, 0.60, 0.30, 0.01)
    soil_om = st.slider("Soil Organic Matter (%)", 0.5, 6.0, 2.0, 0.1)

    st.markdown("---")
    checkpoint_path = st.text_input(
        "Model checkpoint (.pt)",
        "results/checkpoints/best_model.pt",
    )
    run_button = st.button("🚀 Predict Yield", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("🛰️ Satellite-Driven Crop Yield Prediction")
st.caption(
    "Advanced BiLSTM model using multi-temporal vegetation indices. "
    "See [README](https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction) for details."
)

tab_results, tab_indices, tab_about = st.tabs(["Results", "Vegetation Indices", "About"])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model(ckpt_path: str) -> AdvancedYieldLSTM | None:
    """Load model from checkpoint; return None if not found."""
    p = Path(ckpt_path)
    if not p.exists():
        return None
    try:
        model, _ = AdvancedYieldLSTM.load_checkpoint(p, device="cpu")
        return model
    except Exception as exc:
        st.error(f"Failed to load checkpoint: {exc}")
        return None


def get_sample_dataframe() -> pd.DataFrame:
    """Return built-in sample field data."""
    sample_path = Path(__file__).parents[1] / "data" / "sample_field_data.csv"
    if sample_path.exists():
        df = pd.read_csv(sample_path)
        first_id = df["sample_id"].iloc[0]
        return df[df["sample_id"] == first_id].copy().reset_index(drop=True)
    # Generate on-the-fly if CSV missing
    from data.synthetic_generator import generate_synthetic_dataset
    df = generate_synthetic_dataset(n_samples=1, seed=42)
    return df


def build_demo_model(input_size: int = 10) -> AdvancedYieldLSTM:
    """Instantiate a randomly-initialised model for demo purposes."""
    set_seed(42)
    return AdvancedYieldLSTM(input_size=input_size)


# ---------------------------------------------------------------------------
# Prediction logic
# ---------------------------------------------------------------------------
if run_button:
    with st.spinner("Fetching satellite data…"):
        if use_sample:
            field_df = get_sample_dataframe()
            st.info("Using built-in sample data (GEE not required).")
        else:
            if not is_ee_available():
                st.warning("earthengine-api not installed. Falling back to sample data.")
                field_df = get_sample_dataframe()
            else:
                ok = initialize_ee()
                if not ok:
                    st.warning(
                        "GEE initialisation failed. "
                        "Run `earthengine authenticate` in your terminal. "
                        "Falling back to sample data."
                    )
                    field_df = get_sample_dataframe()
                else:
                    field_df = fetch_vegetation_indices(lat, lon, start_date, end_date)

    soil_data = {"soil_moisture": soil_moisture, "soil_organic_matter": soil_om}
    X = prepare_field_data(field_df, soil_data=soil_data, seq_len=12, scaler=None)

    model = load_model(checkpoint_path)
    if model is None:
        st.warning(
            "No trained checkpoint found. Using untrained demo model. "
            "Train the model first: `python -m src.model.train --config configs/default.yaml`"
        )
        model = build_demo_model(input_size=X.shape[-1])

    import torch

    X_tensor = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        model.eval()
        pred, attn = model(X_tensor)
        pred_mean, pred_std = model.predict_with_uncertainty(X_tensor, n_samples=50)

    predicted_yield = float(pred[0].item())
    uncertainty = float(pred_std[0].item())
    attn_weights = attn[0].numpy()

    # ------------------------------------------------------------------
    # Results tab
    # ------------------------------------------------------------------
    with tab_results:
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Yield", f"{predicted_yield:.2f} t/ha")
        col2.metric("Uncertainty (±1σ)", f"{uncertainty:.2f} t/ha")
        col3.metric("Timesteps Used", f"{field_df['timestep'].nunique()}")

        st.subheader("Temporal Attention Weights")
        st.caption("Higher weight → more influence on prediction.")

        import plotly.graph_objects as go

        months = [f"M{i+1}" for i in range(len(attn_weights))]
        fig_attn = go.Figure(
            go.Bar(x=months, y=attn_weights.tolist(), marker_color="steelblue")
        )
        fig_attn.update_layout(
            xaxis_title="Month", yaxis_title="Attention Weight", height=300
        )
        st.plotly_chart(fig_attn, use_container_width=True)

    # ------------------------------------------------------------------
    # Vegetation Indices tab
    # ------------------------------------------------------------------
    with tab_indices:
        st.subheader("Vegetation Index Time Series")
        vi_cols = [c for c in ["NDVI", "EVI", "SAVI", "NDWI", "LSWI"] if c in field_df.columns]
        if vi_cols:
            import plotly.express as px

            plot_df = field_df[["timestep"] + vi_cols].melt(
                id_vars="timestep", var_name="Index", value_name="Value"
            )
            fig_vi = px.line(
                plot_df, x="timestep", y="Value", color="Index",
                markers=True, title="Monthly Vegetation Indices"
            )
            fig_vi.update_layout(xaxis_title="Month", yaxis_title="Index Value")
            st.plotly_chart(fig_vi, use_container_width=True)
        else:
            st.info("No vegetation index columns found in data.")

        if lat and lon and not use_sample:
            try:
                import folium
                from streamlit_folium import st_folium

                m = folium.Map(location=[lat, lon], zoom_start=13)
                folium.Marker([lat, lon], tooltip="Field centre").add_to(m)
                folium.Circle(
                    [lat, lon], radius=500, color="green", fill=True, fill_opacity=0.2
                ).add_to(m)
                st.subheader("Field Location Map")
                st_folium(m, width=700, height=400)
            except ImportError:
                pass

    # ------------------------------------------------------------------
    # PDF Report
    # ------------------------------------------------------------------
    with tab_results:
        st.markdown("---")
        try:
            from fpdf import FPDF

            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", "B", 16)
            pdf.cell(0, 10, "Crop Yield Prediction Report", ln=True, align="C")
            pdf.set_font("Arial", size=12)
            pdf.cell(0, 8, f"Field: ({lat:.4f}, {lon:.4f})", ln=True)
            pdf.cell(0, 8, f"Season: {start_date} to {end_date}", ln=True)
            pdf.cell(0, 8, f"Predicted Yield: {predicted_yield:.2f} t/ha", ln=True)
            pdf.cell(0, 8, f"Uncertainty (±1\u03c3): {uncertainty:.2f} t/ha", ln=True)
            pdf_bytes = pdf.output(dest="S").encode("latin-1")
            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name="yield_report.pdf",
                mime="application/pdf",
            )
        except ImportError:
            st.info("Install `fpdf` to enable PDF report export.")

else:
    with tab_results:
        st.info("Configure the field parameters in the sidebar and click **Predict Yield**.")
    with tab_indices:
        st.info("Run a prediction first to visualise vegetation index time series.")

# ------------------------------------------------------------------
# About tab (always visible)
# ------------------------------------------------------------------
with tab_about:
    st.subheader("About This Tool")
    st.markdown(
        """
        This application implements the **Bidirectional Attention-Enhanced LSTM**
        model for satellite-driven crop yield prediction, as described in:

        > **Advanced Satellite-Driven Crop Yield Prediction Using Bidirectional
        > Attention Enhanced LSTM**
        > *Submitted to Computers & Geosciences*

        **Model Architecture:**
        - Input: 12-month sequences of NDVI, EVI, SAVI, NDWI, LSWI + soil/climate vars
        - 2-layer Bidirectional LSTM (128 hidden units per direction)
        - Temporal self-attention mechanism
        - 3-layer FC regression head
        - Monte Carlo dropout for uncertainty estimation

        **Data Sources (operational mode):**
        - Sentinel-2 SR (10 m) via Google Earth Engine
        - ERA5-Land climate reanalysis
        - SoilGrids soil properties

        **Offline mode:** Uses built-in synthetic data generated with the same
        procedure described in the manuscript.

        **Source code:** https://github.com/YOUR_USERNAME/Advanced-Satellite-Yield-Prediction
        """
    )
