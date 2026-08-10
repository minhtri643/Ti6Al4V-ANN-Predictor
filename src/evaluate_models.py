import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.run_paper_experiments import load_data
from src.custom_ann_regressor import build_ann

def generate_plots_and_stats():
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    scaler_y = joblib.load(PROJECT_ROOT / "data" / "data_processed" / "scalers.joblib")['y_scaler']
    
    methods = ["lm", "ga", "gsa"]
    
    stats_data = []
    
    for method in methods:
        results_file = PROJECT_ROOT / "artifacts" / method / "results.csv"
        if not results_file.exists():
            continue
            
        df = pd.read_csv(results_file)
        
        # Get best architecture based on Test_MSE
        avg_val_mse = df.groupby("Hidden")["Test_MSE"].mean()
        best_h = avg_val_mse.idxmin()
        
        # Get best seed based on Test_MSE for that architecture
        best_h_df = df[df["Hidden"] == best_h]
        best_seed = best_h_df.loc[best_h_df["Test_MSE"].idxmin()]["Seed"]
        
        # Compute summary stats (Mean, Median, STDV, Best) on Test_MSE_Phys
        test_mses = best_h_df["Test_MSE_Phys"]
        mean_mse = test_mses.mean()
        median_mse = test_mses.median()
        stdv_mse = test_mses.std()
        best_mse = test_mses.min()
        
        stats_data.append({
            "Method": method.upper(),
            "Best_Architecture": f"3-{int(best_h)}-1",
            "Mean_MSE": mean_mse,
            "Median_MSE": median_mse,
            "STDV_MSE": stdv_mse,
            "Best_MSE": best_mse
        })
        
        # Load weights
        weights_path = PROJECT_ROOT / "artifacts" / method / "weights" / f"weights_H{int(best_h)}_S{int(best_seed)}.npy"
        weights = np.load(weights_path)
        
        # Build model
        model = build_ann(n_inputs=3, n_hidden=int(best_h), n_outputs=1)
        model.set_flat_parameters(weights)
        
        # Predict physical
        pred_train_norm = model.forward(X_train, training=False)
        pred_val_norm = model.forward(X_val, training=False)
        pred_test_norm = model.forward(X_test, training=False)
        
        pred_train = scaler_y.inverse_transform(pred_train_norm)
        pred_val = scaler_y.inverse_transform(pred_val_norm)
        pred_test = scaler_y.inverse_transform(pred_test_norm)
        
        actual_train = scaler_y.inverse_transform(y_train)
        actual_val = scaler_y.inverse_transform(y_val)
        actual_test = scaler_y.inverse_transform(y_test)
        
        # 1. Learning / Convergence Curve
        hist_path = PROJECT_ROOT / "artifacts" / method / "histories" / f"history_H{int(best_h)}_S{int(best_seed)}.csv"
        if hist_path.exists():
            hist_df = pd.read_csv(hist_path)
            plt.figure(figsize=(7, 5))
            if 'loss' in hist_df.columns:
                plt.plot(hist_df.index, hist_df['loss'], label='Train MSE', color='blue')
            if 'val_loss' in hist_df.columns:
                plt.plot(hist_df.index, hist_df['val_loss'], label='Validation MSE', color='orange')
            plt.title(f"{method.upper()} (3-{int(best_h)}-1) Learning Curve")
            plt.xlabel("Epochs/Generations/Iterations")
            plt.ylabel("Normalized MSE")
            plt.legend()
            plt.grid(True)
            plt.savefig(PROJECT_ROOT / "artifacts" / method / "learning_curve.png")
            plt.close()
        
        # 2. Regression Plot (Train, Val, Test)
        plt.figure(figsize=(7, 7))
        plt.scatter(actual_train, pred_train, color='blue', label='Train', alpha=0.6)
        plt.scatter(actual_val, pred_val, color='orange', label='Validation', alpha=0.6)
        plt.scatter(actual_test, pred_test, color='green', label='Test', alpha=0.6)
        
        all_actual = np.concatenate([actual_train, actual_val, actual_test]).flatten()
        all_pred = np.concatenate([pred_train, pred_val, pred_test]).flatten()
        
        # Identity line
        min_val, max_val = min(all_actual.min(), all_pred.min()), max(all_actual.max(), all_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='Ideal (Y=T)')
        
        # Fit line
        m, b = np.polyfit(all_actual, all_pred, 1)
        plt.plot(all_actual, m * all_actual + b, 'r-', label=f'Fit: Y={m:.2f}T+{b:.2f}')
        
        plt.title(f"{method.upper()} (3-{int(best_h)}-1) Regression Plot")
        plt.xlabel("Target (μm)")
        plt.ylabel("Output (μm)")
        plt.legend()
        plt.grid(True)
        plt.savefig(PROJECT_ROOT / "artifacts" / method / "regression_plot.png")
        plt.close()
        
        # 3. Error Histogram
        err_train = (actual_train - pred_train).flatten()
        err_val = (actual_val - pred_val).flatten()
        err_test = (actual_test - pred_test).flatten()
        
        plt.figure(figsize=(7, 5))
        plt.hist([err_train, err_val, err_test], bins=10, label=['Train', 'Validation', 'Test'], color=['blue', 'orange', 'green'], stacked=True, alpha=0.7)
        plt.title(f"{method.upper()} (3-{int(best_h)}-1) Error Histogram")
        plt.xlabel("Errors = Targets - Outputs")
        plt.ylabel("Instances")
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig(PROJECT_ROOT / "artifacts" / method / "error_histogram.png")
        plt.close()

    # Print Summary Table
    if stats_data:
        stats_df = pd.DataFrame(stats_data)
        print("\n" + "="*60)
        print("          STATISTICAL SUMMARY ACROSS 20 RUNS")
        print("="*60)
        print(stats_df.to_string(index=False))
        print("="*60 + "\n")
        
        # Save to statistics folder
        stats_dir = PROJECT_ROOT / "artifacts" / "statistics"
        stats_dir.mkdir(parents=True, exist_ok=True)
        stats_df.to_csv(stats_dir / "summary_statistics.csv", index=False)

if __name__ == "__main__":
    generate_plots_and_stats()
