# Reproduction Assumptions

The original research paper omits several crucial implementation details. This document explicitly outlines the mathematical and programmatic assumptions made to ensure a fully functional, scientifically sound reproduction.

* **No Provided Source Code:** The original authors did not provide open-source code for their implementation. This project is a completely independent reimplementation built from scratch using `NumPy`.
* **Random Seed Uncertainty:** The random seeds used for initial weight generation in the paper are unknown. We have standardized on a fixed list of 20 seeds (e.g., 42 to 61) to allow for reproducible 20 independent runs.
* **Dataset Splits Identification:** The exact rows assigned to Training, Validation, and Testing sets in the paper are unknown. We have locked a specific 19-4-4 split to ensure fair comparison across all algorithms.
* **LM Damping Schedule:** The paper lists "Learning Rate = 0.01" and "Momentum = 0.9" for the LM algorithm (Table 5). This is mathematically inconsistent for standard Levenberg-Marquardt, which relies on a damping parameter ($\mu$). We assumed standard LM damping parameters: Initial $\mu=0.001$, Increase factor=10, Decrease factor=0.1.
* **GA Genetic Operators:** The paper specifies "Ranking" selection but does not disclose the specific Crossover mechanism (e.g., Single-point, Uniform) or the Mutation distribution. We assumed Single-point crossover and Gaussian mutation bounded to realistic weight scales.
* **GSA Gravity Decay:** The paper does not provide the decay constant $\alpha$ for the gravitational constant $G(t) = G_0 e^{-\alpha t / T}$. We assumed $\alpha = 20$, a standard default in GSA literature.
* **GSA Logic Inconsistency:** The paper contains formulas that erroneously swap `best` and `worst` definitions when applied to minimization problems (like MSE). We corrected this to strictly enforce `best = minimum fitness` and `worst = maximum fitness` to ensure the algorithm functions mathematically.
* **MSE Reporting Scale:** It is unclear if the MSE values reported in the paper tables are normalized (dimensionless) or physical (e.g., $\mu m^2$). Our reproduction outputs both Normalized and Physical metrics strictly separated to prevent ambiguity.

Because of these omissions, this project is defined as an **"independent, paper-aligned reimplementation using a custom NumPy ANN"** rather than a 1:1 exact reproduction.
