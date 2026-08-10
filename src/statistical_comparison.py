import sys
import pandas as pd
import numpy as np
import scipy.stats as stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def run_statistics():
    methods = ["lm", "ga", "gsa"]
    all_data = []
    
    for method in methods:
        results_file = PROJECT_ROOT / "artifacts" / method / "results.csv"
        if not results_file.exists():
            print(f"Results for {method} not found.")
            return
            
        df = pd.read_csv(results_file)
        # We need the best H architecture per seed, or we can just group by H.
        # Usually, ANOVA is done on the Test MSE of the best architecture (which the paper found).
        # Let's say we find the best average Test_MSE architecture for each method, then use its 20 seeds.
        
        avg_test_mse = df.groupby("Hidden")["Test_MSE"].mean()
        best_h = avg_test_mse.idxmin()
        print(f"Best Architecture for {method.upper()}: 3-{best_h}-1 (Avg Test MSE: {avg_test_mse.min():.6f})")
        
        best_h_df = df[df["Hidden"] == best_h].copy()
        best_h_df["Method"] = method.upper()
        all_data.append(best_h_df)
        
    df_all = pd.concat(all_data, ignore_index=True)
    
    # We will use Physical Test MSE for real-world interpretation
    metric = "Test_MSE_Phys"
    
    print("\n================ ANOVA & Tukey HSD ================")
    
    groups = [df_all[df_all["Method"] == m][metric].values for m in df_all["Method"].unique()]
    
    # 1. Check normality
    print("\nNormality (Shapiro-Wilk) p-values:")
    for method in df_all["Method"].unique():
        data = df_all[df_all["Method"] == method][metric].values
        stat, p = stats.shapiro(data)
        print(f"  {method}: {p:.4f} {'(Non-normal)' if p < 0.05 else '(Normal)'}")
        
    # 2. Check variance homogeneity
    stat, p = stats.levene(*groups)
    print(f"\nLevene's Test for Equal Variances p-value: {p:.4f}")
    
    # 3. Perform ANOVA
    f_stat, p_val = stats.f_oneway(*groups)
    print(f"\nOne-way ANOVA:")
    print(f"  F-Statistic: {f_stat:.4f}")
    print(f"  p-value: {p_val:.4e}")
    
    if p_val < 0.05:
        print("  => Significant difference between methods (p < 0.05). Proceeding to Tukey HSD.")
        tukey = pairwise_tukeyhsd(endog=df_all[metric], groups=df_all["Method"], alpha=0.05)
        print("\n" + str(tukey))
        
        with open(PROJECT_ROOT / "artifacts" / "statistics" / "tukey_results.txt", "w") as f:
            f.write(str(tukey))
    else:
        print("  => No significant difference between methods.")
        
if __name__ == "__main__":
    run_statistics()
