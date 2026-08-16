# Ti6Al4V Surface Roughness Predictor (ANN + GA / GSA / LM)

This repository contains a fully custom, independent implementation of an Artificial Neural Network (ANN) built entirely from scratch using `NumPy` to predict the surface roughness (Ra) in the end milling of Ti6Al4V alloy using PVD coated tools.

The project reproduces and rigorously evaluates the methodologies described in the paper:
> *"Development of Hybrid Intelligent Models for Prediction Machining Performance Measure in End Milling of Ti6Al4V Alloy with PVD Coated Tool under Dry Cutting Conditions" (2022).*

## 🌟 Live Demo (Streamlit App)
This project includes a web-based UI built with Streamlit.
You can run it locally or deploy it directly to **Streamlit Community Cloud** to allow anyone to test predictions in real-time.

To run locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🧠 Scientific Highlights
- **100% Custom Math:** No TensorFlow, PyTorch, or Keras used. The neural network, Backpropagation, Levenberg-Marquardt (LM), Genetic Algorithm (GA), and Gravitational Search Algorithm (GSA) are implemented using raw Matrix math in `Libs_ANN/`.
- **Zero Data Leakage:** Unlike the original paper which showed signs of severe overfitting (MSE = $10^{-13}$), our reproduction strictly isolates the 4 Testing samples. Best architectures and seeds were selected purely based on `Validation` set performance.
- **Superior Result (ANN-GA):** Our rigorous evaluation determined that **ANN-GA (Architecture 3-10-1)** is the most stable and scientifically valid model, achieving a realistic **Test Pearson R of 0.984** and **RMSE of 0.14 $\mu m$**, while avoiding the activation saturation (Tanh flattening) observed in LM and GSA.

## 📂 Project Structure

- `app.py`: The Streamlit web interface for making surface roughness predictions.
- `requirements.txt`: Python dependencies for running the Streamlit app.
- `artifacts/`: Contains the isolated weights (`.npy`) and performance metrics of the best trained models (Top 1 for LM, GA, GSA).
- `results/paper_comparison/`: Contains all comprehensive analytical reports, comparative box plots, convergence curves, and statistical breakdowns.
- `src/`: The core Python scripts used to execute the 1,200 grid search experiments and perform the data auditing.
- `Libs_ANN/`: Our custom `NumPy`-based Deep Learning framework.

## 🚀 How to Deploy to GitHub & Streamlit Cloud
1. Upload this repository to your GitHub account (make sure it is Public).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and connect your GitHub account.
3. Click **New app**, select this repository, select branch `main`, and enter `app.py` as the Main file path.
4. Click **Deploy!** The cloud server will install packages from `requirements.txt` and load your best model weights automatically from the `artifacts/` folder.

## 🔬 Dataset Parameters (Taguchi L27)
The network was trained on experimental data within the following bounds:
- **Cutting Speed ($v$):** 50 - 105 m/min
- **Feed Rate ($f$):** 0.1 - 0.2 mm/tooth
- **Depth of Cut ($d$):** 1.0 - 2.0 mm
*Note: Predictions far outside these bounds may be mathematically extrapolated but physically unreliable.*
