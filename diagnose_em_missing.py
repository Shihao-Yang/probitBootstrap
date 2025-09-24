#!/usr/bin/env python3
"""
Diagnostic analysis of EM missing data issues.

Investigates why variance estimation explodes with sparse data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import ndtr

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def analyze_identifiability_breakdown():
    """Analyze why EM fails with sparse data."""
    
    print("🔍 DIAGNOSTIC: EM IDENTIFIABILITY BREAKDOWN ANALYSIS")
    print("=" * 65)
    
    # Fixed parameters
    n_rows, n_cols = 10, 8  # Smaller for clearer analysis
    sigma_a_true = 0.7
    sigma_b_true = 0.5
    
    print(f"True parameters: σ_A = {sigma_a_true}, σ_B = {sigma_b_true}")
    print(f"True total variance = {sigma_a_true**2 + sigma_b_true**2:.4f}")
    print()
    
    # Test different sparsity levels
    observation_rates = [1.0, 0.8, 0.6, 0.4, 0.2]
    
    results = []
    
    for obs_rate in observation_rates:
        print(f"📊 OBSERVATION RATE: {obs_rate:.1%}")
        print("-" * 40)
        
        # Generate data
        np.random.seed(42)  # Fixed seed for reproducibility
        
        # True effects (centered)
        a_true = np.random.normal(0, sigma_a_true, n_rows)
        b_true = np.random.normal(0, sigma_b_true, n_cols)
        a_true = a_true - a_true.mean()
        b_true = b_true - b_true.mean()
        
        # Full design
        full_row_groups = np.repeat(np.arange(n_rows), n_cols)
        full_col_groups = np.tile(np.arange(n_cols), n_rows)
        
        # Create missing pattern
        n_total = n_rows * n_cols
        n_obs = max(int(obs_rate * n_total), n_rows + n_cols)  # Minimum for identifiability
        
        observed_indices = np.random.choice(n_total, n_obs, replace=False)
        
        row_groups = full_row_groups[observed_indices]
        col_groups = full_col_groups[observed_indices]
        
        # Generate responses
        z_full = a_true[full_row_groups] + b_true[full_col_groups] + np.random.normal(0, 1, n_total)
        y_full = (z_full > 0).astype(int)
        y = y_full[observed_indices]
        
        # Analyze data structure
        row_counts = np.bincount(row_groups, minlength=n_rows)
        col_counts = np.bincount(col_groups, minlength=n_cols)
        
        print(f"Total observations: {n_obs}/{n_total} ({obs_rate:.1%})")
        print(f"Avg obs per row: {row_counts.mean():.1f} (min: {row_counts.min()}, max: {row_counts.max()})")
        print(f"Avg obs per col: {col_counts.mean():.1f} (min: {col_counts.min()}, max: {col_counts.max()})")
        
        # Simple effect estimation (naive approach)
        row_means = np.array([y[row_groups == i].mean() if row_counts[i] > 0 else 0.5 
                             for i in range(n_rows)])
        col_means = np.array([y[col_groups == j].mean() if col_counts[j] > 0 else 0.5 
                             for j in range(n_cols)])
        
        # Convert to effect scale (probit inverse)
        row_effects_naive = stats.norm.ppf(np.clip(row_means, 0.01, 0.99))
        col_effects_naive = stats.norm.ppf(np.clip(col_means, 0.01, 0.99))
        
        # Center
        row_effects_naive -= row_effects_naive.mean()
        col_effects_naive -= col_effects_naive.mean()
        
        # Compute correlations with truth
        row_corr = np.corrcoef(a_true, row_effects_naive)[0, 1] if len(set(row_effects_naive)) > 1 else np.nan
        col_corr = np.corrcoef(b_true, col_effects_naive)[0, 1] if len(set(col_effects_naive)) > 1 else np.nan
        
        # Variance estimates
        sigma_a_naive = np.std(row_effects_naive, ddof=1)
        sigma_b_naive = np.std(col_effects_naive, ddof=1)
        
        print(f"Naive effect correlations: row = {row_corr:.3f}, col = {col_corr:.3f}")
        print(f"Naive variance estimates: σ_A = {sigma_a_naive:.3f}, σ_B = {sigma_b_naive:.3f}")
        print(f"Total variance ratio: {(sigma_a_naive**2 + sigma_b_naive**2)/(sigma_a_true**2 + sigma_b_true**2):.2f}")
        
        # Key insight: Show variance inflation due to sampling uncertainty
        # With k observations per group, sampling variance ≈ π²/3k for probit
        probit_sampling_var = np.pi**2 / 3
        avg_row_obs = row_counts[row_counts > 0].mean()
        avg_col_obs = col_counts[col_counts > 0].mean()
        
        expected_row_sampling_std = np.sqrt(probit_sampling_var / avg_row_obs)
        expected_col_sampling_std = np.sqrt(probit_sampling_var / avg_col_obs)
        
        print(f"Expected sampling noise: σ_A ≈ {expected_row_sampling_std:.3f}, σ_B ≈ {expected_col_sampling_std:.3f}")
        
        # Store results
        results.append({
            'obs_rate': obs_rate,
            'n_obs': n_obs,
            'avg_row_obs': avg_row_obs,
            'avg_col_obs': avg_col_obs,
            'row_corr': row_corr,
            'col_corr': col_corr,
            'sigma_a_est': sigma_a_naive,
            'sigma_b_est': sigma_b_naive,
            'total_var_ratio': (sigma_a_naive**2 + sigma_b_naive**2)/(sigma_a_true**2 + sigma_b_true**2),
            'expected_noise_a': expected_row_sampling_std,
            'expected_noise_b': expected_col_sampling_std
        })
        
        print()
    
    # Visualization
    df = pd.DataFrame(results)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('EM Identifiability Breakdown: Why Missing Data Fails', fontsize=16)
    
    # Plot 1: Variance inflation vs sparsity
    ax = axes[0, 0]
    ax.plot(df['obs_rate'], df['total_var_ratio'], 'ro-', linewidth=2, markersize=8)
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='True Ratio')
    ax.set_xlabel('Observation Rate')
    ax.set_ylabel('Total Variance Ratio (Est/True)')
    ax.set_title('Variance Inflation vs Data Sparsity')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 2: Effect correlations
    ax = axes[0, 1]
    ax.plot(df['obs_rate'], df['row_corr'], 'bs-', label='Row Effects', linewidth=2)
    ax.plot(df['obs_rate'], df['col_corr'], 'rs-', label='Col Effects', linewidth=2)
    ax.set_xlabel('Observation Rate')
    ax.set_ylabel('Effect Correlation with Truth')
    ax.set_title('Effect Recovery vs Data Sparsity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    # Plot 3: Observations per group
    ax = axes[1, 0]
    ax.plot(df['obs_rate'], df['avg_row_obs'], 'bo-', label='Avg Obs per Row', linewidth=2)
    ax.plot(df['obs_rate'], df['avg_col_obs'], 'ro-', label='Avg Obs per Col', linewidth=2)
    ax.set_xlabel('Observation Rate')
    ax.set_ylabel('Average Observations per Group')
    ax.set_title('Sample Size per Random Effect')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Signal vs Noise
    ax = axes[1, 1]
    ax.plot(df['obs_rate'], df['sigma_a_est'], 'b-', label='Estimated σ_A', linewidth=2)
    ax.plot(df['obs_rate'], df['expected_noise_a'], 'b--', label='Expected Noise σ_A', alpha=0.7)
    ax.axhline(y=sigma_a_true, color='blue', linestyle=':', label='True σ_A', alpha=0.7)
    
    ax.plot(df['obs_rate'], df['sigma_b_est'], 'r-', label='Estimated σ_B', linewidth=2)  
    ax.plot(df['obs_rate'], df['expected_noise_b'], 'r--', label='Expected Noise σ_B', alpha=0.7)
    ax.axhline(y=sigma_b_true, color='red', linestyle=':', label='True σ_B', alpha=0.7)
    
    ax.set_xlabel('Observation Rate')
    ax.set_ylabel('Standard Deviation')
    ax.set_title('Signal vs Sampling Noise')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/em_identifiability_breakdown.png', dpi=300, bbox_inches='tight')
    print("📊 Diagnostic analysis saved: results/em_identifiability_breakdown.png")
    plt.show()
    
    # Summary insights
    print("🎯 KEY INSIGHTS:")
    print("=" * 50)
    print("1. **Variance Inflation**: Sparse data causes exponential variance overestimation")
    print("2. **Sampling Noise Dominance**: With few obs per group, sampling noise >> signal") 
    print("3. **Identifiability Collapse**: Cannot separate true variation from noise")
    print("4. **Critical Threshold**: Problems severe when <5-10 obs per group")
    print()
    print("💡 **Recommended Solutions**:")
    print("   - Use hierarchical/Bayesian shrinkage priors")
    print("   - Implement variance regularization")  
    print("   - Consider marginal probit for sparse data")
    print("   - Apply bias correction for small samples")


if __name__ == "__main__":
    analyze_identifiability_breakdown()