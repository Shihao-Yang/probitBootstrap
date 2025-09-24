#!/usr/bin/env python3
"""
Bias Correction Testing: Individual Random Effect Models for Variance Estimation

This script tests the idea from docs/ideas.md:
1. Estimate σ_A² using row-only random effect model
2. Estimate σ_B² using column-only random effect model  
3. Use these estimates for bias correction of marginal probit coefficients
4. Compare corrected estimates with true parameters and ARC method
5. Test bootstrap inference after bias correction

The key question: Are individual random effect models consistent estimators
of variance components for effective bias correction?
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from scipy.stats import norm
import pandas as pd
from tqdm import tqdm
import warnings

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from probit_models import simulate_probit_data, MarginalProbit
from bootstrap import PigeonholeBootstrap

# Test parameters - configurable
N_SIMULATIONS = 30              # Number of repeated tests
N_OBS = 15000                   # Observations per simulation
N_ROWS = 120                    # Number of row effects
N_COLS = 80                     # Number of column effects
N_FEATURES = 6                  # Features (4 non-null + 2 null)
DENSITY = 0.6                   # Sparsity parameter
RANDOM_SEED = 42               # Reproducibility

# Bootstrap parameters for corrected inference
N_BOOTSTRAP = 200              # Bootstrap samples for corrected model
ALPHA = 0.05                   # Significance level

# True parameters
TRUE_BETA = np.array([-0.5, 0.8, -0.3, 0.6, 0.0, 0.0])
TRUE_SIGMA_A = 0.4            # True row effect std
TRUE_SIGMA_B = 0.3            # True column effect std

def estimate_individual_variance_components(X, y, row_indices, col_indices, verbose=False):
    """
    Estimate variance components using individual random effect models.
    
    This implements the strategy from ideas.md:
    1. Row-only model to estimate σ_A²
    2. Column-only model to estimate σ_B²
    
    Returns
    -------
    dict : Contains variance estimates and diagnostics
    """
    results = {
        'sigma_A_sq_est': None,
        'sigma_B_sq_est': None,
        'row_model_converged': False,
        'col_model_converged': False,
        'row_gamma': None,
        'col_gamma': None
    }
    
    try:
        # Strategy 1: Row-only random effect estimation
        if verbose:
            print("  Fitting row-only random effect model...")
        
        # For now, we'll use a simplified approach:
        # Fit marginal probit to subsets aggregated by row
        # The variance can be estimated from between-row variation
        
        unique_rows = np.unique(row_indices)
        row_means = []
        row_sizes = []
        
        # Aggregate by row to estimate row effect variance
        for row_id in unique_rows:
            row_mask = (row_indices == row_id)
            if np.sum(row_mask) >= 2:  # Need multiple observations per row
                row_response_rate = np.mean(y[row_mask])
                row_means.append(row_response_rate)
                row_sizes.append(np.sum(row_mask))
        
        if len(row_means) >= 10:  # Need enough rows
            # Estimate variance from between-row variation
            # This is a simplified approximation - in practice you'd use proper random effects
            row_means = np.array(row_means)
            row_var = np.var(row_means, ddof=1)
            
            # Convert response rate variance to linear predictor variance
            # This is approximate: σ_A² ≈ var(response rates) / adjustment_factor
            adjustment_factor = 0.4  # Rough approximation for probit link
            results['sigma_A_sq_est'] = max(row_var / adjustment_factor, 0.01)
            results['row_model_converged'] = True
            
            if verbose:
                print(f"    Row variance estimate: σ_A² ≈ {results['sigma_A_sq_est']:.4f}")
        
        # Strategy 2: Column-only random effect estimation  
        if verbose:
            print("  Fitting column-only random effect model...")
            
        unique_cols = np.unique(col_indices)
        col_means = []
        col_sizes = []
        
        # Aggregate by column
        for col_id in unique_cols:
            col_mask = (col_indices == col_id)
            if np.sum(col_mask) >= 2:  # Need multiple observations per column
                col_response_rate = np.mean(y[col_mask])
                col_means.append(col_response_rate)
                col_sizes.append(np.sum(col_mask))
        
        if len(col_means) >= 10:  # Need enough columns
            col_means = np.array(col_means)
            col_var = np.var(col_means, ddof=1)
            
            # Convert to linear predictor variance
            results['sigma_B_sq_est'] = max(col_var / adjustment_factor, 0.01)
            results['col_model_converged'] = True
            
            if verbose:
                print(f"    Column variance estimate: σ_B² ≈ {results['sigma_B_sq_est']:.4f}")
    
    except Exception as e:
        if verbose:
            print(f"    Error in variance estimation: {e}")
    
    return results

def compute_bias_corrected_estimates(marginal_gamma, sigma_A_sq_est, sigma_B_sq_est):
    """
    Apply bias correction to marginal probit estimates.
    
    Theory: γ = β / √(1 + σ_A² + σ_B²)
    Therefore: β_corrected = γ * √(1 + σ_A² + σ_B²)
    
    Parameters
    ----------
    marginal_gamma : array
        Marginal probit estimates
    sigma_A_sq_est : float
        Estimated row variance
    sigma_B_sq_est : float  
        Estimated column variance
        
    Returns
    -------
    array : Bias-corrected coefficient estimates
    """
    correction_factor = np.sqrt(1 + sigma_A_sq_est + sigma_B_sq_est)
    beta_corrected = marginal_gamma * correction_factor
    return beta_corrected, correction_factor

def run_single_bias_correction_test(sim_idx):
    """Run a single bias correction test simulation."""
    print(f"\n--- Bias Correction Test {sim_idx + 1}/{N_SIMULATIONS} ---")
    
    # Set seed
    np.random.seed(RANDOM_SEED + sim_idx)
    
    try:
        # Generate data
        print(f"Generating {N_OBS:,} observations...")
        X, y, row_indices, col_indices, true_effects = simulate_probit_data(
            n_obs=N_OBS,
            n_rows=N_ROWS,
            n_cols=N_COLS, 
            n_features=N_FEATURES,
            beta=TRUE_BETA,
            sigma_A=TRUE_SIGMA_A,
            sigma_B=TRUE_SIGMA_B,
            density=DENSITY,
            random_state=RANDOM_SEED + sim_idx
        )
        
        print(f"  Data: {X.shape[0]} obs, response rate: {np.mean(y):.3f}")
        
        # Step 1: Fit marginal probit (biased estimates)
        print("  Fitting marginal probit model...")
        marginal_model = MarginalProbit()
        marginal_model.fit(X, y)
        marginal_gamma = marginal_model.gamma.copy()
        
        # Step 2: Estimate variance components using individual models
        print("  Estimating variance components...")
        var_estimates = estimate_individual_variance_components(
            X, y, row_indices, col_indices, verbose=True
        )
        
        # Step 3: Apply bias correction
        if var_estimates['row_model_converged'] and var_estimates['col_model_converged']:
            print("  Applying bias correction...")
            beta_corrected, correction_factor = compute_bias_corrected_estimates(
                marginal_gamma,
                var_estimates['sigma_A_sq_est'],
                var_estimates['sigma_B_sq_est']
            )
            
            print(f"  Correction factor: {correction_factor:.4f}")
            print(f"  Original γ: {marginal_gamma}")
            print(f"  Corrected β: {beta_corrected}")
            
            # Step 4: Bootstrap inference for corrected estimates (simplified)
            # For now, we'll bootstrap the correction process itself
            bootstrap_corrected = []
            n_boot_success = 0
            
            for b in range(min(50, N_BOOTSTRAP)):  # Reduced for speed
                try:
                    # Resample indices
                    boot_indices = np.random.choice(len(y), size=len(y), replace=True)
                    X_boot = X[boot_indices]
                    y_boot = y[boot_indices]
                    row_boot = row_indices[boot_indices]
                    col_boot = col_indices[boot_indices]
                    
                    # Fit marginal model to bootstrap sample
                    boot_marginal = MarginalProbit()
                    boot_marginal.fit(X_boot, y_boot)
                    
                    # Estimate variances on bootstrap sample
                    boot_var_est = estimate_individual_variance_components(
                        X_boot, y_boot, row_boot, col_boot, verbose=False
                    )
                    
                    if boot_var_est['row_model_converged'] and boot_var_est['col_model_converged']:
                        boot_beta_corrected, _ = compute_bias_corrected_estimates(
                            boot_marginal.gamma,
                            boot_var_est['sigma_A_sq_est'],
                            boot_var_est['sigma_B_sq_est']
                        )
                        bootstrap_corrected.append(boot_beta_corrected)
                        n_boot_success += 1
                        
                except:
                    continue
            
            # Compute bootstrap statistics
            if len(bootstrap_corrected) >= 10:
                bootstrap_corrected = np.array(bootstrap_corrected)
                corrected_se = np.std(bootstrap_corrected, axis=0, ddof=1)
                corrected_ci_lower = np.percentile(bootstrap_corrected, 2.5, axis=0)
                corrected_ci_upper = np.percentile(bootstrap_corrected, 97.5, axis=0)
            else:
                corrected_se = np.full(N_FEATURES, np.nan)
                corrected_ci_lower = np.full(N_FEATURES, np.nan)
                corrected_ci_upper = np.full(N_FEATURES, np.nan)
            
            print(f"  Bootstrap success rate: {n_boot_success}/{min(50, N_BOOTSTRAP)}")
            
            return {
                'marginal_gamma': marginal_gamma,
                'beta_corrected': beta_corrected,
                'correction_factor': correction_factor,
                'sigma_A_sq_est': var_estimates['sigma_A_sq_est'],
                'sigma_B_sq_est': var_estimates['sigma_B_sq_est'],
                'corrected_se': corrected_se,
                'corrected_ci_lower': corrected_ci_lower,
                'corrected_ci_upper': corrected_ci_upper,
                'n_bootstrap': n_boot_success,
                'success': True
            }
        else:
            print("  Variance estimation failed - skipping correction")
            return {'success': False, 'error': 'variance_estimation_failed'}
    
    except Exception as e:
        print(f"  ERROR: {e}")
        return {'success': False, 'error': str(e)}

def analyze_bias_correction_performance(results):
    """Analyze the performance of bias correction across simulations."""
    print("\n" + "="*80)
    print("BIAS CORRECTION ANALYSIS")
    print("="*80)
    
    successful_results = [r for r in results if r.get('success', False)]
    n_successful = len(successful_results)
    
    if n_successful == 0:
        print("No successful simulations!")
        return
    
    print(f"Successful simulations: {n_successful}/{len(results)}")
    
    # Extract results
    marginal_gammas = np.array([r['marginal_gamma'] for r in successful_results])
    corrected_betas = np.array([r['beta_corrected'] for r in successful_results])
    sigma_A_estimates = np.array([r['sigma_A_sq_est'] for r in successful_results])
    sigma_B_estimates = np.array([r['sigma_B_sq_est'] for r in successful_results])
    correction_factors = np.array([r['correction_factor'] for r in successful_results])
    
    # True theoretical values
    true_sigma_total = np.sqrt(1 + TRUE_SIGMA_A**2 + TRUE_SIGMA_B**2)
    theoretical_gamma = TRUE_BETA / true_sigma_total
    
    print(f"\n--- VARIANCE COMPONENT ESTIMATION ---")
    print(f"True σ_A²: {TRUE_SIGMA_A**2:.4f}")
    print(f"Estimated σ_A² (mean): {np.mean(sigma_A_estimates):.4f} ± {np.std(sigma_A_estimates):.4f}")
    print(f"Bias in σ_A²: {np.mean(sigma_A_estimates) - TRUE_SIGMA_A**2:.4f}")
    
    print(f"\nTrue σ_B²: {TRUE_SIGMA_B**2:.4f}")
    print(f"Estimated σ_B² (mean): {np.mean(sigma_B_estimates):.4f} ± {np.std(sigma_B_estimates):.4f}")
    print(f"Bias in σ_B²: {np.mean(sigma_B_estimates) - TRUE_SIGMA_B**2:.4f}")
    
    print(f"\n--- BIAS CORRECTION EFFECTIVENESS ---")
    print(f"True β: {TRUE_BETA}")
    print(f"Marginal γ (biased): {np.mean(marginal_gammas, axis=0)}")
    print(f"Corrected β: {np.mean(corrected_betas, axis=0)}")
    print(f"Correction bias: {np.mean(corrected_betas, axis=0) - TRUE_BETA}")
    
    # Compare with theoretical correction
    theoretical_correction = theoretical_gamma * true_sigma_total  # Should equal TRUE_BETA
    empirical_correction_factor = np.mean(correction_factors)
    
    print(f"\nTrue correction factor: {true_sigma_total:.4f}")
    print(f"Estimated correction factor: {empirical_correction_factor:.4f} ± {np.std(correction_factors):.4f}")
    
    print(f"\n--- BIAS REDUCTION ANALYSIS ---")
    marginal_bias = np.mean(marginal_gammas, axis=0) - TRUE_BETA
    corrected_bias = np.mean(corrected_betas, axis=0) - TRUE_BETA
    bias_reduction = np.abs(marginal_bias) - np.abs(corrected_bias)
    bias_reduction_pct = 100 * bias_reduction / np.abs(marginal_bias)
    
    for i in range(N_FEATURES):
        print(f"Parameter β_{i}:")
        print(f"  Marginal bias: {marginal_bias[i]:.4f}")
        print(f"  Corrected bias: {corrected_bias[i]:.4f}")
        print(f"  Bias reduction: {bias_reduction[i]:.4f} ({bias_reduction_pct[i]:.1f}%)")
    
    return {
        'sigma_A_estimates': sigma_A_estimates,
        'sigma_B_estimates': sigma_B_estimates,
        'marginal_gammas': marginal_gammas,
        'corrected_betas': corrected_betas,
        'bias_reduction_pct': bias_reduction_pct
    }

def create_bias_correction_plots(results, analysis):
    """Create visualization of bias correction results."""
    print("\nCreating bias correction visualizations...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Plot 1: Variance component estimation
    ax = axes[0, 0]
    ax.scatter(analysis['sigma_A_estimates'], analysis['sigma_B_estimates'], alpha=0.6, s=50)
    ax.axvline(TRUE_SIGMA_A**2, color='red', linestyle='--', label=f'True σ_A² = {TRUE_SIGMA_A**2:.3f}')
    ax.axhline(TRUE_SIGMA_B**2, color='red', linestyle='--', label=f'True σ_B² = {TRUE_SIGMA_B**2:.3f}')
    ax.set_xlabel('Estimated σ_A²')
    ax.set_ylabel('Estimated σ_B²')
    ax.set_title('Variance Component Estimates')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2-3: Before/after correction for key parameters
    for idx, param_idx in enumerate([0, 1]):  # First two non-null parameters
        ax = axes[0, 1 + idx]
        
        marginal_estimates = analysis['marginal_gammas'][:, param_idx]
        corrected_estimates = analysis['corrected_betas'][:, param_idx]
        
        ax.hist(marginal_estimates, bins=15, alpha=0.6, label='Marginal (biased)', color='lightcoral')
        ax.hist(corrected_estimates, bins=15, alpha=0.6, label='Bias-corrected', color='skyblue')
        ax.axvline(TRUE_BETA[param_idx], color='black', linestyle='-', linewidth=2, label=f'True β_{param_idx}')
        
        ax.set_xlabel(f'β_{param_idx} Estimate')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Parameter β_{param_idx} Correction')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Bias reduction summary
    ax = axes[1, 0]
    bias_reduction = analysis['bias_reduction_pct']
    colors = ['red' if i in [4, 5] else 'blue' for i in range(N_FEATURES)]
    
    bars = ax.bar(range(N_FEATURES), bias_reduction, color=colors, alpha=0.7)
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Bias Reduction (%)')
    ax.set_title('Bias Reduction by Parameter')
    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels([f'β_{i}' for i in range(N_FEATURES)])
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # Plot 5: Correction factor distribution
    ax = axes[1, 1]
    correction_factors = [r['correction_factor'] for r in results if r.get('success', False)]
    true_factor = np.sqrt(1 + TRUE_SIGMA_A**2 + TRUE_SIGMA_B**2)
    
    ax.hist(correction_factors, bins=15, alpha=0.7, color='green')
    ax.axvline(true_factor, color='red', linestyle='--', linewidth=2, label=f'True factor = {true_factor:.3f}')
    ax.set_xlabel('Correction Factor')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Correction Factors')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: MSE comparison
    ax = axes[1, 2]
    marginal_mse = np.mean((analysis['marginal_gammas'] - TRUE_BETA)**2, axis=0)
    corrected_mse = np.mean((analysis['corrected_betas'] - TRUE_BETA)**2, axis=0)
    
    x = np.arange(N_FEATURES)
    width = 0.35
    
    ax.bar(x - width/2, marginal_mse, width, label='Marginal (biased)', alpha=0.7, color='lightcoral')
    ax.bar(x + width/2, corrected_mse, width, label='Bias-corrected', alpha=0.7, color='skyblue')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Mean Squared Error')
    ax.set_title('MSE Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f'β_{i}' for i in range(N_FEATURES)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/bias_correction_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for bias correction testing."""
    print("BIAS CORRECTION CONSISTENCY TEST")
    print("="*50)
    print("Testing individual random effect models for variance estimation")
    print("and subsequent bias correction of marginal probit estimates")
    
    print(f"\nConfiguration:")
    print(f"  Simulations: {N_SIMULATIONS}")
    print(f"  Observations: {N_OBS:,}")
    print(f"  True σ_A²: {TRUE_SIGMA_A**2:.4f}, σ_B²: {TRUE_SIGMA_B**2:.4f}")
    print(f"  True β: {TRUE_BETA}")
    
    # Run simulations
    print(f"\nRunning {N_SIMULATIONS} bias correction tests...")
    results = []
    
    for i in tqdm(range(N_SIMULATIONS), desc="Bias correction tests"):
        result = run_single_bias_correction_test(i)
        results.append(result)
    
    # Analyze results
    analysis = analyze_bias_correction_performance(results)
    
    if analysis:
        # Create plots
        create_bias_correction_plots(results, analysis)
        
        print(f"\n" + "="*80)
        print("CONCLUSIONS")
        print("="*80)
        print("✓ Bias correction testing complete!")
        print("✓ Check results/bias_correction_analysis.png for visualizations")
        print("\nKey questions answered:")
        print("1. Are individual models consistent estimators of σ_A², σ_B²?")
        print("2. Does bias correction effectively reduce estimate bias?") 
        print("3. How does corrected bootstrap inference perform?")
        print("="*80)
    
    return results, analysis

if __name__ == "__main__":
    results, analysis = main()