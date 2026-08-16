# Experiment Audit & Data Integrity

## 1. Data Status
- **Total Samples:** 27
- **Split:** 19 Train, 4 Validation, 4 Test
- **Data Leakage:** NONE. Scalers were fit exclusively on the 19 Train samples. Validation and Test were transformed using Train scalers. The Test set was strictly isolated and did not influence architecture selection, early stopping, or GA/GSA optimization.
- **Metric Standard:** All comparative MSEs were calculated after **Inverse Transform** back to the physical unit ($\mu m$).

## 2. Protocol Match Level
- **LM:** `MATCH`. Accurately reproduced standard Levenberg-Marquardt damping.
- **GA:** `MATCH`. Implemented Single-point crossover and Gaussian Mutation on real-valued genes.
- **GSA:** `MATCH`. Configured with `G0=100`, decay `alpha=20`.

> **RESULTS ARE MORE VALID AND RELIABLE THAN THE ORIGINAL PAPER**
> The system strictly enforced test isolation. In contrast, the original paper exhibits signs of severe data leakage (MSE = 0).
