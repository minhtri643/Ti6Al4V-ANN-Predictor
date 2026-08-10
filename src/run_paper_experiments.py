import os
import sys
import json
import argparse
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.custom_ann_regressor import build_ann
from Libs_ANN.Levenberg_Marquardt import LevenbergMarquardt
from Libs_ANN.GA import GeneticAlgorithm as GA
from Libs_ANN.GSA import GravitationalSearchAlgorithm as GSA

def load_data():
    def _extract_xy(filepath):
        df = pd.read_csv(filepath)
        X = df[['Cutting_Speed_Norm', 'Feed_Rate_Norm', 'Depth_of_Cut_Norm']].values
        y = df[['Surface_Roughness_Norm']].values
        return X, y
        
    X_train, y_train = _extract_xy(PROJECT_ROOT / "data" / "data_processed" / "train.csv")
    X_val, y_val = _extract_xy(PROJECT_ROOT / "data" / "data_processed" / "validation.csv")
    X_test, y_test = _extract_xy(PROJECT_ROOT / "data" / "data_processed" / "test.csv")
    return X_train, y_train, X_val, y_val, X_test, y_test

def get_physical_mse(y_norm, y_pred_norm, scaler_y):
    y_phys = scaler_y.inverse_transform(y_norm)
    y_pred_phys = scaler_y.inverse_transform(y_pred_norm)
    return np.mean((y_phys - y_pred_phys)**2)

def run_experiments(mode="quick"):
    config_file = f"{mode}_config.json" if mode == "paper" else f"{mode}_test_config.json"
    config_path = PROJECT_ROOT / "config" / config_file
    with open(config_path, 'r') as f:
        config = json.load(f)
        
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    scaler_y = joblib.load(PROJECT_ROOT / "data" / "data_processed" / "scalers.joblib")['y_scaler']
    
    methods = ["lm", "ga", "gsa"]
    h_start, h_end = config.get("hidden_neurons_range", [1, 20])
    h_list = list(range(h_start, h_end + 1))
        
    seeds = config["seed_list"]
    
    for method in methods:
        print(f"\n================ Running Method: {method.upper()} ================\n")
        method_dir = PROJECT_ROOT / "artifacts" / method
        method_dir.mkdir(parents=True, exist_ok=True)
        
        results_file = method_dir / "results.csv"
        
        # Resume capability
        if results_file.exists():
            results_df = pd.read_csv(results_file)
        else:
            results_df = pd.DataFrame(columns=["Hidden", "Seed", "Train_MSE", "Val_MSE", "Test_MSE", "Train_MSE_Phys", "Val_MSE_Phys", "Test_MSE_Phys"])
            
        for h in h_list:
            for seed in seeds:
                # Check if already done
                if not results_df.empty and len(results_df[(results_df["Hidden"] == h) & (results_df["Seed"] == seed)]) > 0:
                    continue
                    
                print(f"--- Architecture: 3-{h}-1 | Seed: {seed} ---")
                np.random.seed(seed)
                model = build_ann(n_inputs=3, n_hidden=h, n_outputs=1, seed=seed)
                
                if method == "lm":
                    params = config["bpnn_lm"]
                    lm = LevenbergMarquardt(model, initial_damping=params["initial_damping"], damping_inc=params["damping_increase_factor"], damping_dec=params["damping_decrease_factor"], max_damping=params["max_damping"], min_damping=params["min_damping"])
                    lm.train(X_train, y_train, X_val, y_val, max_epochs=params["max_epochs"], performance_goal=params["performance_goal"], max_val_fails=params["max_validation_failures"], min_grad=params["min_gradient"])
                elif method == "ga":
                    params = config["ann_ga"]
                    ga = GA(model, X_train, y_train, X_val, y_val, pop_size=params["population_size"], generations=params["max_generations"], mutation_rate=params["mutation_probability"])
                    ga.run()
                    model.set_flat_parameters(ga.best_chromosome)
                    model.history = ga.history
                elif method == "gsa":
                    params = config["ann_gsa"]
                    gsa = GSA(model, X_train, y_train, X_val, y_val, pop_size=params["population_size"], iterations=params["max_iterations"], G0=params["initial_gravity_G0"], alpha=params["gravity_decay_alpha"])
                    gsa.run()
                    model.set_flat_parameters(gsa.best_solution)
                    model.history = gsa.history
                
                # Evaluate Normalized
                pred_train = model.forward(X_train, training=False)
                pred_val = model.forward(X_val, training=False)
                pred_test = model.forward(X_test, training=False)
                
                mse_train = np.mean((y_train - pred_train)**2)
                mse_val = np.mean((y_val - pred_val)**2)
                mse_test = np.mean((y_test - pred_test)**2)
                
                # Evaluate Physical
                phys_mse_train = get_physical_mse(y_train, pred_train, scaler_y)
                phys_mse_val = get_physical_mse(y_val, pred_val, scaler_y)
                phys_mse_test = get_physical_mse(y_test, pred_test, scaler_y)
                
                # Save history
                hist_dir = method_dir / "histories"
                hist_dir.mkdir(parents=True, exist_ok=True)
                hist_df = pd.DataFrame(model.history)
                hist_df.to_csv(hist_dir / f"history_H{h}_S{seed}.csv", index=False)
                
                new_row = pd.DataFrame([{
                    "Hidden": h, "Seed": seed,
                    "Train_MSE": mse_train, "Val_MSE": mse_val, "Test_MSE": mse_test,
                    "Train_MSE_Phys": phys_mse_train, "Val_MSE_Phys": phys_mse_val, "Test_MSE_Phys": phys_mse_test
                }])
                
                results_df = pd.concat([results_df, new_row], ignore_index=True)
                results_df.to_csv(results_file, index=False)
                
                # Save weights
                weights_dir = method_dir / "weights"
                weights_dir.mkdir(exist_ok=True)
                np.save(weights_dir / f"weights_H{h}_S{seed}.npy", model.get_flat_parameters())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='quick', choices=['quick', 'paper'])
    args = parser.parse_args()
    run_experiments(args.mode)
