import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.custom_ann_regressor import build_ann
from Libs_ANN.Levenberg_Marquardt import LevenbergMarquardt

def test_analytic_vs_fd_jacobian():
    # 1. Setup a simple model
    model = build_ann(n_inputs=3, n_hidden=2, n_outputs=1, seed=42)
    
    # 2. Setup dummy data
    X = np.array([
        [0.1, 0.2, -0.3],
        [-0.5, 0.8, 0.9],
        [1.0, -1.0, 0.5]
    ])
    y = np.array([
        [0.5],
        [-0.2],
        [0.8]
    ])
    
    lm = LevenbergMarquardt(model)
    
    # 3. Compute both Jacobians
    J_analytic = lm.compute_jacobian_analytic(X)
    J_fd = lm.compute_jacobian_fd(X, y, epsilon=1e-5)
    
    # 4. Assert they are very close
    np.testing.assert_allclose(J_analytic, J_fd, rtol=1e-4, atol=1e-4)
    print("Analytic Jacobian matches Finite-Difference Jacobian successfully!")
    
    # 5. Check shape
    N = X.shape[0]
    n_params = len(model.get_flat_parameters())
    assert J_analytic.shape == (N, n_params), f"Expected shape {(N, n_params)}, got {J_analytic.shape}"
    print("Jacobian shape is correct!")

if __name__ == "__main__":
    test_analytic_vs_fd_jacobian()
