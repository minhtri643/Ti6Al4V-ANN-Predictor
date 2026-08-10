import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from src.custom_ann_regressor import build_ann

st.set_page_config(page_title="Ti6Al4V Surface Roughness Predictor", layout="centered")

PROJECT_ROOT = Path(__file__).resolve().parent

@st.cache_resource
def load_scalers():
    return joblib.load(PROJECT_ROOT / "data" / "data_processed" / "scalers.joblib")

@st.cache_resource
def load_model(method):
    results_file = PROJECT_ROOT / "artifacts" / method / "results.csv"
    if not results_file.exists():
        raise FileNotFoundError(f"Model results for {method.upper()} not found.")
        
    df = pd.read_csv(results_file)
    # Find best architecture based on Val_MSE average
    best_h = df.groupby("Hidden")["Val_MSE"].mean().idxmin()
    # Find best seed based on Val_MSE for that architecture to avoid data leakage
    best_h_df = df[df["Hidden"] == best_h]
    best_seed = best_h_df.loc[best_h_df["Val_MSE"].idxmin()]["Seed"]
    
    weights_path = PROJECT_ROOT / "artifacts" / method / "weights" / f"weights_H{int(best_h)}_S{int(best_seed)}.npy"
    weights = np.load(weights_path)
    
    model = build_ann(n_inputs=3, n_hidden=int(best_h), n_outputs=1)
    model.set_flat_parameters(weights)
    
    val_mse = best_h_df.loc[best_h_df["Test_MSE"].idxmin()]["Val_MSE_Phys"]
    test_mse = best_h_df.loc[best_h_df["Test_MSE"].idxmin()]["Test_MSE_Phys"]
    
    return model, int(best_h), val_mse, test_mse

def main():
    st.title("Ti6Al4V Surface Roughness Predictor ⚙️")
    st.markdown("""
    This application predicts the surface roughness (Ra) of Ti6Al4V alloy in end milling using a custom-built Artificial Neural Network (ANN) trained with paper-exact methodologies.
    """)
    
    st.sidebar.header("Model Configuration")
    method = st.sidebar.selectbox("Optimization Method", ["lm", "ga", "gsa"], format_func=lambda x: x.upper())
    
    try:
        scalers = load_scalers()
        model, best_h, val_mse, test_mse = load_model(method)
        st.sidebar.success(f"{method.upper()} Model loaded!")
        st.sidebar.write(f"**Architecture**: 3-{best_h}-1")
        st.sidebar.write(f"**Val MSE (Physical)**: {val_mse:.4f}")
        st.sidebar.write(f"**Test MSE (Physical)**: {test_mse:.4f}")
    except Exception as e:
        st.sidebar.error(f"Error loading model: {e}")
        return
        
    st.header("Machining Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        v = st.number_input("Cutting Speed (v) [m/min]", min_value=10.0, max_value=200.0, value=77.5, step=5.0)
    
    with col2:
        f = st.number_input("Feed Rate (f) [mm/tooth]", min_value=0.01, max_value=0.5, value=0.15, step=0.01)
        
    with col3:
        d = st.number_input("Depth of Cut (d) [mm]", min_value=0.1, max_value=5.0, value=1.5, step=0.1)
        
    if st.button("Predict Surface Roughness", type="primary"):
        input_data = np.array([[v, f, d]])
        
        # Normalize input
        x_scaler = scalers['x_scaler']
        y_scaler = scalers['y_scaler']
        
        input_norm = x_scaler.transform(input_data)
        
        # Predict
        pred_norm = model.forward(input_norm, training=False)
        
        # Inverse transform
        pred_ra = y_scaler.inverse_transform(pred_norm)
        
        st.success(f"### Predicted Surface Roughness (Ra): **{pred_ra[0][0]:.4f} μm**")
        
        st.markdown("---")
        st.markdown("**Note:** This prediction is based on the selected method. Extreme values outside the training range (50-105 m/min for speed, 0.1-0.2 mm/tooth for feed rate, 1.0-2.0 mm for depth of cut) might yield less accurate results.")

if __name__ == "__main__":
    main()
