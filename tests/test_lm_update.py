import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.custom_ann_regressor import build_ann
from Libs_ANN.Levenberg_Marquardt import LevenbergMarquardt

def test_lm_update():
    np.random.seed(42)
    model = build_ann(n_inputs=1, n_hidden=5, n_outputs=1, seed=42)
    
    # Simple synthetic sine wave
    X = np.linspace(-1, 1, 20).reshape(-1, 1)
    y = np.sin(X * np.pi)
    
    lm = LevenbergMarquardt(model, initial_damping=0.01)
    
    initial_mse = lm.evaluate_mse(X, y)
    print(f"Initial MSE: {initial_mse:.6f}")
    
    # Run a few epochs of LM
    lm.train(X, y, X, y, max_epochs=20, performance_goal=1e-5)
    
    final_mse = lm.evaluate_mse(X, y)
    print(f"Final MSE: {final_mse:.6f}")
    
    assert final_mse < initial_mse, "LM update failed to reduce MSE."
    print("LM successfully minimized the synthetic regression dataset.")

if __name__ == "__main__":
    test_lm_update()
