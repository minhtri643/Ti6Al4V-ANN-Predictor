import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.custom_ann_regressor import build_ann

def test_param_count():
    for H in range(1, 21):
        model = build_ann(n_inputs=3, n_hidden=H, n_outputs=1)
        flat_params = model.get_flat_parameters()
        n_params = len(flat_params)
        
        expected_params = 5 * H + 1
        
        assert n_params == expected_params, f"H={H}: Expected {expected_params} parameters, but got {n_params}."
        print(f"Architecture 3-{H}-1 has exactly {n_params} parameters. [PASS]")

if __name__ == "__main__":
    test_param_count()
