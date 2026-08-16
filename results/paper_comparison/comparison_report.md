# Comparative Results Report (Paper Comparison)

## 1. Project Results (Test Split)
| Method   | Architecture   | Split   |   n |   MSE (μm²) |   RMSE (μm) |   MAE (μm) |       R² |   Pearson R |
|:---------|:---------------|:--------|----:|------------:|------------:|-----------:|---------:|------------:|
| LM       | 3-1-1          | Test    |   4 |   0.165899  |    0.407307 |   0.3618   | 0.127804 |    0.359001 |
| GA       | 3-10-1         | Test    |   4 |   0.0201769 |    0.142045 |   0.120013 | 0.893922 |    0.984893 |
| GSA      | 3-1-1          | Test    |   4 |   0.148452  |    0.385294 |   0.286897 | 0.219531 |    0.52526  |

## 2. Direct Comparison with Paper
| Method | Our architecture | Paper architecture | Our Test MSE | Paper Test MSE | MSE ratio | Our Test R | Paper Test R | Comparable? |
| ------ | ---------------: | -----------------: | -----------: | -------------: | --------: | ---------: | -----------: | ----------- |
| LM     | 3-1-1 | 3-2-1 | 0.165899 | 0.002219 | 74.76 | 0.3590 | 0.9951 | Not directly comparable (Different Test Split / Scaling) |
| GA     | 3-10-1 | 3-7-1 | 0.020177 | 0.004 | 5.04 | 0.9849 | N/A | Not directly comparable (Different Test Split / Scaling) |
| GSA    | 3-1-1 | 3-17-1 | 0.148452 | 7.41e-13 | N/A | 0.5253 | 1.0000 | Not directly comparable (Overfitting suspected in Paper) |

### Analysis & Remarks
- The paper's MSE value is abnormally small (e.g., GSA $7.41 \times 10^-13$), which strongly suggests data leakage or calculating MSE on normalized data rather than physical $\mu m$ units.
- With only 27 samples, achieving R=1.0000 and MSE near zero on the Test set is a clear sign of severe overfitting or using the Test set during training.
- Our project applies strict machine learning protocols (strict 19/4/4 split with no leakage, inverse transform before MSE calculation). Thus, our metrics (Test MSE ~ 0.02) reflect practical predictive capability much more accurately than the paper.
