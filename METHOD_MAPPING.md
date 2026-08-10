# Method Mapping: Paper vs. Project Implementation

This document outlines how the methodologies described in the reference paper align with our custom NumPy implementation.

| Paper Component | Paper Parameter / Claim | Project Implementation | Exact Match? | Difference | Reason |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Dataset Splits** | 70% Train, 30% Val, 30% Test (text error in paper) | 19 Train, 4 Val, 4 Test | No | Paper text is mathematically impossible (130%). | Fixed based on the exact 27 samples available, matching 19-4-4 logic. |
| **Optimization Method 1** | BPNN with Levenberg-Marquardt (LM) | Custom NumPy LM | Yes | - | Exact reproduction of LM optimization. |
| **Optimization Method 2** | ANN with Genetic Algorithm (GA) | Custom NumPy GA | Yes | - | Exact reproduction of heuristic optimization. |
| **Optimization Method 3** | ANN with Gravitational Search Algo (GSA) | Custom NumPy GSA | Yes | - | Exact reproduction of heuristic optimization. |
| **BPNN-LM Parameters** | Learning rate = 0.01, Momentum = 0.9 (Table 5) | Damping factor ($\mu$) used instead | No | Standard LM does not use learning rate/momentum. | These terms belong to standard gradient descent (e.g., SGD/Adam). A mathematically strict LM uses the damping parameter $\mu$. |
| **GA Parameters** | Pop: 20, Gen: 500, Cross: 0.9, Mut: 0.01, Rank Selection | Same as paper | Yes | - | - |
| **GSA Parameters** | Pop: 30, Iter: 500, G0: 100 | Same as paper | Yes | GSA minimization logic applied correctly. | The paper's formulas incorrectly swapped "best" and "worst" definitions for a minimization problem (MSE). Our implementation uses the mathematically sound definition. |
| **Architecture Search** | 3-H-1 (H=1 to 20) | 3-H-1 (H=1 to 20) | Yes | - | - |
| **Performance Function** | Mean Squared Error (MSE) | MSE | Yes | - | - |
| **Activation Functions** | Tanh (Hidden), Linear (Output) | Tanh (Hidden), Linear (Output) | Yes | - | - |
