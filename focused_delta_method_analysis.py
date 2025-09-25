"""
Focused analysis of weighted vs unweighted delta method.

This script provides a detailed comparison focusing specifically on the
performance differences between weighted and unweighted delta methods.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load the comprehensive results
df = pd.read_csv('results/comprehensive_delta_method_results.csv')

# Filter to only delta methods
delta_df = df[df['method'].str.startswith('Delta')].copy()

print("=" * 70)
print("WEIGHTED vs UNWEIGHTED DELTA METHOD COMPARISON")
print("=" * 70)

# Basic statistics
print(f"Total delta method runs: {len(delta_df)}")
print(f"Runs per method per scenario: {len(delta_df) // 8}")
print()

# Define true parameters
true_sigma2_a = 0.25
true_sigma2_b = 0.16

# Calculate performance metrics
delta_df['sigma2_a_bias'] = (delta_df['sigma2_a'] / true_sigma2_a - 1) * 100
delta_df['sigma2_b_bias'] = (delta_df['sigma2_b'] / true_sigma2_b - 1) * 100
delta_df['sigma2_a_abs_bias'] = np.abs(delta_df['sigma2_a_bias'])
delta_df['sigma2_b_abs_bias'] = np.abs(delta_df['sigma2_b_bias'])

# Calculate RMSE
delta_df['sigma2_a_rmse'] = np.sqrt((delta_df['sigma2_a'] - true_sigma2_a)**2)
delta_df['sigma2_b_rmse'] = np.sqrt((delta_df['sigma2_b'] - true_sigma2_b)**2)

# Performance comparison by scenario
print("PERFORMANCE BY SCENARIO")
print("=" * 40)

performance_summary = delta_df.groupby(['method', 'scenario']).agg({
    'sigma2_a_bias': ['mean', 'std'],
    'sigma2_b_bias': ['mean', 'std'],
    'sigma2_a_abs_bias': 'mean',
    'sigma2_b_abs_bias': 'mean',
    'sigma2_a_rmse': 'mean',
    'sigma2_b_rmse': 'mean',
    'A_corr': 'mean',
    'B_corr': 'mean'
}).round(3)

print(performance_summary)
print()

# Hypothesis tests for each scenario
print("STATISTICAL SIGNIFICANCE TESTS")
print("=" * 40)
print("H0: Weighted and unweighted methods have equal performance")
print("H1: Methods have different performance (two-tailed)")
print()

scenarios = delta_df['scenario'].unique()

for scenario in scenarios:
    print(f"--- {scenario} ---")
    
    scenario_data = delta_df[delta_df['scenario'] == scenario]
    weighted = scenario_data[scenario_data['method'] == 'Delta_Weighted']
    unweighted = scenario_data[scenario_data['method'] == 'Delta_Unweighted']
    
    if len(weighted) > 0 and len(unweighted) > 0:
        # Paired t-tests (same random seeds were used)
        
        # σ²_a absolute bias
        t_stat_a, p_val_a = stats.ttest_rel(weighted['sigma2_a_abs_bias'], unweighted['sigma2_a_abs_bias'])
        mean_diff_a = weighted['sigma2_a_abs_bias'].mean() - unweighted['sigma2_a_abs_bias'].mean()
        
        # σ²_b absolute bias  
        t_stat_b, p_val_b = stats.ttest_rel(weighted['sigma2_b_abs_bias'], unweighted['sigma2_b_abs_bias'])
        mean_diff_b = weighted['sigma2_b_abs_bias'].mean() - unweighted['sigma2_b_abs_bias'].mean()
        
        # Effect correlations
        t_stat_A, p_val_A = stats.ttest_rel(weighted['A_corr'], unweighted['A_corr'])
        mean_diff_A = weighted['A_corr'].mean() - unweighted['A_corr'].mean()
        
        t_stat_B, p_val_B = stats.ttest_rel(weighted['B_corr'], unweighted['B_corr'])
        mean_diff_B = weighted['B_corr'].mean() - unweighted['B_corr'].mean()
        
        print(f"σ²_a absolute bias: Δ={mean_diff_a:.3f}% (t={t_stat_a:.3f}, p={p_val_a:.4f})")
        print(f"σ²_b absolute bias: Δ={mean_diff_b:.3f}% (t={t_stat_b:.3f}, p={p_val_b:.4f})")
        print(f"A correlation:      Δ={mean_diff_A:.4f}  (t={t_stat_A:.3f}, p={p_val_A:.4f})")
        print(f"B correlation:      Δ={mean_diff_B:.4f}  (t={t_stat_B:.3f}, p={p_val_B:.4f})")
        
        # Overall assessment
        significant_improvements = sum([
            p_val_a < 0.05 and mean_diff_a < 0,  # Lower absolute bias is better
            p_val_b < 0.05 and mean_diff_b < 0,
            p_val_A < 0.05 and mean_diff_A > 0,  # Higher correlation is better
            p_val_B < 0.05 and mean_diff_B > 0
        ])
        
        if significant_improvements > 0:
            print(f">>> Weighted method shows {significant_improvements} significant improvements")
        else:
            print(">>> No significant differences detected")
    
    print()

# Overall recommendation
print("OVERALL ASSESSMENT")
print("=" * 40)

# Aggregate across all scenarios
overall_weighted = delta_df[delta_df['method'] == 'Delta_Weighted']
overall_unweighted = delta_df[delta_df['method'] == 'Delta_Unweighted']

print("Mean performance across all scenarios:")
print(f"Weighted   - σ²_a abs bias: {overall_weighted['sigma2_a_abs_bias'].mean():.2f}%, σ²_b abs bias: {overall_unweighted['sigma2_b_abs_bias'].mean():.2f}%")
print(f"Unweighted - σ²_a abs bias: {overall_unweighted['sigma2_a_abs_bias'].mean():.2f}%, σ²_b abs bias: {overall_unweighted['sigma2_b_abs_bias'].mean():.2f}%")
print()

print(f"Mean effect correlations:")
print(f"Weighted   - A: {overall_weighted['A_corr'].mean():.4f}, B: {overall_weighted['B_corr'].mean():.4f}")
print(f"Unweighted - A: {overall_unweighted['A_corr'].mean():.4f}, B: {overall_unweighted['B_corr'].mean():.4f}")
print()

# Effect size calculation (Cohen's d)
def cohens_d(x1, x2):
    """Calculate Cohen's d effect size"""
    pooled_std = np.sqrt(((len(x1) - 1) * np.var(x1, ddof=1) + (len(x2) - 1) * np.var(x2, ddof=1)) / (len(x1) + len(x2) - 2))
    return (np.mean(x1) - np.mean(x2)) / pooled_std

d_sigma2_a = cohens_d(overall_weighted['sigma2_a_abs_bias'], overall_unweighted['sigma2_a_abs_bias'])
d_sigma2_b = cohens_d(overall_weighted['sigma2_b_abs_bias'], overall_unweighted['sigma2_b_abs_bias'])
d_A_corr = cohens_d(overall_weighted['A_corr'], overall_unweighted['A_corr'])
d_B_corr = cohens_d(overall_weighted['B_corr'], overall_unweighted['B_corr'])

print("Effect sizes (Cohen's d, negative means weighted is better):")
print(f"σ²_a absolute bias: d = {d_sigma2_a:.3f}")
print(f"σ²_b absolute bias: d = {d_sigma2_b:.3f}")
print(f"A correlation:      d = {d_A_corr:.3f}")
print(f"B correlation:      d = {d_B_corr:.3f}")
print()

# Interpretation of effect sizes
def interpret_effect_size(d):
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"

print("Effect size interpretation:")
print(f"σ²_a: {interpret_effect_size(d_sigma2_a)} effect")
print(f"σ²_b: {interpret_effect_size(d_sigma2_b)} effect")
print(f"A correlation: {interpret_effect_size(d_A_corr)} effect")
print(f"B correlation: {interpret_effect_size(d_B_corr)} effect")
print()

# Stability analysis (coefficient of variation)
print("STABILITY ANALYSIS")
print("=" * 40)

weighted_cv_a = overall_weighted['sigma2_a'].std() / overall_weighted['sigma2_a'].mean()
unweighted_cv_a = overall_unweighted['sigma2_a'].std() / overall_unweighted['sigma2_a'].mean()

weighted_cv_b = overall_weighted['sigma2_b'].std() / overall_weighted['sigma2_b'].mean()
unweighted_cv_b = overall_unweighted['sigma2_b'].std() / overall_unweighted['sigma2_b'].mean()

print("Coefficient of Variation (lower is more stable):")
print(f"σ²_a estimates - Weighted: {weighted_cv_a:.4f}, Unweighted: {unweighted_cv_a:.4f}")
print(f"σ²_b estimates - Weighted: {weighted_cv_b:.4f}, Unweighted: {unweighted_cv_b:.4f}")
print()

# Final recommendation
print("RECOMMENDATION")
print("=" * 40)

if d_sigma2_a < -0.1 or d_sigma2_b < -0.1 or d_A_corr > 0.1 or d_B_corr > 0.1:
    print("✓ WEIGHTED delta method is recommended")
    print("  Reasons:")
    if d_sigma2_a < -0.1:
        print(f"  - Lower σ²_a absolute bias (effect size: {d_sigma2_a:.3f})")
    if d_sigma2_b < -0.1:
        print(f"  - Lower σ²_b absolute bias (effect size: {d_sigma2_b:.3f})")  
    if d_A_corr > 0.1:
        print(f"  - Better row effect recovery (effect size: {d_A_corr:.3f})")
    if d_B_corr > 0.1:
        print(f"  - Better column effect recovery (effect size: {d_B_corr:.3f})")
else:
    print("≈ BOTH methods perform similarly")
    print("  - No meaningful performance differences detected")
    print("  - Choose based on computational preference:")
    print("    * Weighted: Theoretically motivated, accounts for heteroscedasticity")  
    print("    * Unweighted: Simpler, faster computation")

print()
print("Note: Weighted method uses inverse-variance weighting to account for")
print("heteroscedasticity in pseudo-residuals, which is theoretically sound")
print("for probit models with varying success probabilities.")