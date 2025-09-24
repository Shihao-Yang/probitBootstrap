#!/usr/bin/env python3
"""
Bootstrap Uncertainty Calibration Test for Marginal Probit Models

This script extends the bias verification to test bootstrap uncertainty quantification:
1. Adds null coefficients (β = 0) to test significance calibration
2. Implements pigeonhole bootstrap with row/column resampling structure
3. Verifies coverage of confidence intervals across repeated simulations
4. Tests whether bootstrap correctly identifies significant vs non-significant effects

The pigeonhole bootstrap maintains the crossed structure by resampling 
(row, column) pairs together, preserving correlation patterns.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from scipy.stats import norm, t
import pandas as pd
from tqdm import tqdm
import warnings

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from probit_models import simulate_probit_data, MarginalProbit

# Simulation parameters - configurable
N_SIMULATIONS = 25              # Number of repeated simulations  
N_OBS = 20000                   # Observations per simulation (increased for bootstrap)
N_ROWS = 150                    # Number of row effects
N_COLS = 100                    # Number of column effects  
N_FEATURES = 6                  # Total features (4 non-zero + 2 zero)
DENSITY = 0.6                   # Sparsity of (row, col) combinations
RANDOM_SEED = 42               # For reproducibility

# Bootstrap parameters
N_BOOTSTRAP = 500              # Bootstrap samples per simulation
ALPHA = 0.05                   # Significance level for CIs
N_JOBS = 1                     # Parallelization (keep at 1 for stability)

# True parameters - NOW WITH NULL COEFFICIENTS
TRUE_BETA = np.array([-0.5, 0.8, -0.3, 0.6, 0.0, 0.0])  # Last 2 are null
TRUE_SIGMA_A = 0.4            # Row effect std dev
TRUE_SIGMA_B = 0.3            # Column effect std dev

# Identify which coefficients are null vs non-null
NULL_INDICES = [4, 5]         # Indices of null coefficients
NON_NULL_INDICES = [0, 1, 2, 3]  # Indices of non-null coefficients

def compute_theoretical_values():
    """Compute theoretical marginal probit estimates and bias."""
    true_sigma_total = np.sqrt(1 + TRUE_SIGMA_A**2 + TRUE_SIGMA_B**2)
    theoretical_gamma = TRUE_BETA / true_sigma_total
    theoretical_bias = theoretical_gamma - TRUE_BETA
    scale_factor = 1 / true_sigma_total
    
    return theoretical_gamma, theoretical_bias, scale_factor, true_sigma_total

class PigeonholeBootstrap:
    """
    Pigeonhole bootstrap for marginal probit that preserves crossed structure.
    
    This resamples (row, column) pairs together to maintain the correlation
    structure inherent in crossed random effects designs.
    """
    
    def __init__(self, n_bootstrap=500, alpha=0.05, random_state=None):
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self.random_state = random_state
        
    def bootstrap_marginal_probit(self, X, y, row_indices, col_indices):
        """
        Perform pigeonhole bootstrap on marginal probit model.
        
        Parameters
        ----------
        X : array, shape (n_obs, n_features)
            Covariate matrix
        y : array, shape (n_obs,)
            Binary responses
        row_indices : array, shape (n_obs,)
            Row identifiers
        col_indices : array, shape (n_obs,)
            Column identifiers
            
        Returns
        -------
        dict : Bootstrap results including estimates and standard errors
        """
        # Fit original model
        original_model = MarginalProbit()
        original_model.fit(X, y)
        original_gamma = original_model.gamma.copy()
        
        # Create unique (row, col) pairs
        unique_pairs = list(set(zip(row_indices, col_indices)))
        n_unique_pairs = len(unique_pairs)
        
        # Storage for bootstrap estimates
        bootstrap_estimates = []
        n_successful = 0
        
        # Set random seed if provided
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        for b in range(self.n_bootstrap):
            try:
                # Pigeonhole resampling: sample (row, col) pairs with replacement
                bootstrap_pairs = np.random.choice(
                    len(unique_pairs), 
                    size=n_unique_pairs, 
                    replace=True
                )
                selected_pairs = [unique_pairs[i] for i in bootstrap_pairs]
                
                # Create bootstrap sample by including all observations 
                # from selected (row, col) pairs
                bootstrap_indices = []
                for row_id, col_id in selected_pairs:
                    pair_mask = (row_indices == row_id) & (col_indices == col_id)
                    pair_obs = np.where(pair_mask)[0]
                    bootstrap_indices.extend(pair_obs)
                
                # Handle case where we have too few observations
                if len(bootstrap_indices) < X.shape[1] + 10:  # Need enough for fitting
                    continue
                    
                bootstrap_indices = np.array(bootstrap_indices)
                
                # Create bootstrap sample
                X_boot = X[bootstrap_indices]
                y_boot = y[bootstrap_indices]
                
                # Fit marginal probit to bootstrap sample
                boot_model = MarginalProbit()
                boot_model.fit(X_boot, y_boot)
                
                bootstrap_estimates.append(boot_model.gamma.copy())
                n_successful += 1
                
            except Exception as e:
                # Skip failed bootstrap samples
                continue
        
        if n_successful == 0:
            raise ValueError("All bootstrap samples failed!")
        
        # Convert to array
        bootstrap_estimates = np.array(bootstrap_estimates)
        
        # Compute bootstrap statistics
        bootstrap_mean = np.mean(bootstrap_estimates, axis=0)
        bootstrap_std = np.std(bootstrap_estimates, axis=0, ddof=1)
        bootstrap_se = bootstrap_std  # Standard error estimate
        
        # Compute confidence intervals (percentile method)
        ci_lower = np.percentile(bootstrap_estimates, 100 * self.alpha/2, axis=0)
        ci_upper = np.percentile(bootstrap_estimates, 100 * (1 - self.alpha/2), axis=0)
        
        return {
            'original_estimate': original_gamma,
            'bootstrap_estimates': bootstrap_estimates,
            'bootstrap_mean': bootstrap_mean,
            'bootstrap_se': bootstrap_se,
            'bootstrap_std': bootstrap_std,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'n_successful': n_successful,
            'n_total': self.n_bootstrap
        }

def run_single_bootstrap_simulation(sim_idx):
    """Run a single simulation with bootstrap uncertainty quantification."""
    print(f"\n--- Bootstrap Simulation {sim_idx + 1}/{N_SIMULATIONS} ---")
    
    # Set seed for this simulation
    np.random.seed(RANDOM_SEED + sim_idx)
    
    try:
        # Generate data with null coefficients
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
        
        print(f"  Data: {X.shape[0]} obs, {len(np.unique(row_indices))} rows, {len(np.unique(col_indices))} cols")
        print(f"  Response rate: {np.mean(y):.3f}")
        
        # Perform pigeonhole bootstrap
        print(f"Running pigeonhole bootstrap ({N_BOOTSTRAP} samples)...")
        bootstrap = PigeonholeBootstrap(
            n_bootstrap=N_BOOTSTRAP, 
            alpha=ALPHA, 
            random_state=RANDOM_SEED + sim_idx
        )
        
        boot_results = bootstrap.bootstrap_marginal_probit(X, y, row_indices, col_indices)
        
        print(f"  Bootstrap success rate: {boot_results['n_successful']}/{boot_results['n_total']}")
        print(f"  Original γ estimates: {boot_results['original_estimate']}")
        print(f"  Bootstrap SE: {boot_results['bootstrap_se']}")
        
        return {
            'original_estimate': boot_results['original_estimate'],
            'bootstrap_se': boot_results['bootstrap_se'],
            'ci_lower': boot_results['ci_lower'],
            'ci_upper': boot_results['ci_upper'],
            'bootstrap_estimates': boot_results['bootstrap_estimates'],
            'n_bootstrap_successful': boot_results['n_successful'],
            'n_obs_actual': X.shape[0],
            'response_rate': np.mean(y),
            'success': True
        }
        
    except Exception as e:
        print(f"  ERROR in simulation {sim_idx + 1}: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }

def analyze_coverage_and_significance(results, theoretical_gamma, theoretical_bias):
    """Analyze bootstrap coverage and significance test calibration."""
    print("\n" + "="*90)
    print("BOOTSTRAP UNCERTAINTY CALIBRATION ANALYSIS")
    print("="*90)
    
    # Extract successful simulations
    successful_results = [r for r in results if r.get('success', False)]
    n_successful = len(successful_results)
    
    print(f"\nSimulation Summary:")
    print(f"  Total simulations: {len(results)}")
    print(f"  Successful simulations: {n_successful}")
    print(f"  Success rate: {n_successful/len(results)*100:.1f}%")
    
    if n_successful == 0:
        print("ERROR: No successful simulations!")
        return
    
    # Extract estimates and confidence intervals
    original_estimates = np.array([r['original_estimate'] for r in successful_results])
    ci_lower = np.array([r['ci_lower'] for r in successful_results])
    ci_upper = np.array([r['ci_upper'] for r in successful_results])
    bootstrap_ses = np.array([r['bootstrap_se'] for r in successful_results])
    
    print(f"\nTrue Parameters:")
    print(f"  β (true coefficients): {TRUE_BETA}")
    print(f"  Non-null indices: {NON_NULL_INDICES} (should be significant)")  
    print(f"  Null indices: {NULL_INDICES} (should NOT be significant)")
    print(f"  Theoretical γ: {theoretical_gamma}")
    print(f"  Theoretical bias: {theoretical_bias}")
    
    # Coverage analysis
    print(f"\n--- COVERAGE ANALYSIS ---")
    coverage_rates = np.zeros(N_FEATURES)
    
    for j in range(N_FEATURES):
        # Check if true parameter falls within CI
        true_param = theoretical_gamma[j]  # Use theoretical gamma as "truth"
        in_ci = (ci_lower[:, j] <= true_param) & (true_param <= ci_upper[:, j])
        coverage_rates[j] = np.mean(in_ci)
        
        print(f"Parameter γ_{j}: Coverage = {coverage_rates[j]*100:.1f}% (target: {(1-ALPHA)*100:.0f}%)")
        print(f"  True γ_{j} = {true_param:.4f}")
        print(f"  Mean CI: [{np.mean(ci_lower[:, j]):.4f}, {np.mean(ci_upper[:, j]):.4f}]")
        print(f"  CI width (mean): {np.mean(ci_upper[:, j] - ci_lower[:, j]):.4f}")
    
    # Significance test calibration
    print(f"\n--- SIGNIFICANCE TEST CALIBRATION ---")
    
    # Test H0: γ_j = 0 for each parameter
    z_stats = original_estimates / bootstrap_ses
    p_values = 2 * (1 - norm.cdf(np.abs(z_stats)))  # Two-tailed test
    significant = p_values < ALPHA
    
    # Compute rejection rates for each parameter
    rejection_rates = np.mean(significant, axis=0)
    
    for j in range(N_FEATURES):
        expected_rejection = "HIGH (power)" if j in NON_NULL_INDICES else f"~{ALPHA*100:.0f}% (Type I error)"
        
        print(f"Parameter γ_{j} (β_{j} = {TRUE_BETA[j]:.1f}):")
        print(f"  Rejection rate: {rejection_rates[j]*100:.1f}% (expected: {expected_rejection})")
        print(f"  Mean |z-score|: {np.mean(np.abs(z_stats[:, j])):.2f}")
        print(f"  Mean p-value: {np.mean(p_values[:, j]):.4f}")
    
    # Type I error analysis for null coefficients
    print(f"\n--- TYPE I ERROR ANALYSIS (NULL COEFFICIENTS) ---")
    null_rejection_rates = rejection_rates[NULL_INDICES]
    print(f"Null coefficients (β = 0): {NULL_INDICES}")
    print(f"Mean Type I error rate: {np.mean(null_rejection_rates)*100:.2f}% (target: {ALPHA*100:.0f}%)")
    print(f"Individual rates: {null_rejection_rates*100}")
    
    # Power analysis for non-null coefficients  
    print(f"\n--- POWER ANALYSIS (NON-NULL COEFFICIENTS) ---")
    nonnull_rejection_rates = rejection_rates[NON_NULL_INDICES]
    print(f"Non-null coefficients (β ≠ 0): {NON_NULL_INDICES}")
    print(f"Mean power: {np.mean(nonnull_rejection_rates)*100:.2f}%")
    print(f"Individual power rates: {nonnull_rejection_rates*100}")
    
    # Bootstrap standard error validation
    print(f"\n--- BOOTSTRAP STANDARD ERROR ANALYSIS ---")
    empirical_ses = np.std(original_estimates, axis=0, ddof=1)
    mean_bootstrap_ses = np.mean(bootstrap_ses, axis=0)
    
    print(f"Empirical SE (across simulations): {empirical_ses}")
    print(f"Mean bootstrap SE: {mean_bootstrap_ses}")
    print(f"SE ratio (bootstrap/empirical): {mean_bootstrap_ses / empirical_ses}")
    
    return {
        'coverage_rates': coverage_rates,
        'rejection_rates': rejection_rates,
        'null_rejection_rates': null_rejection_rates,
        'nonnull_rejection_rates': nonnull_rejection_rates,
        'empirical_ses': empirical_ses,
        'mean_bootstrap_ses': mean_bootstrap_ses
    }

def create_calibration_plots(results, analysis_results, theoretical_gamma):
    """Create comprehensive calibration and coverage plots."""
    print(f"\nCreating calibration visualizations...")
    
    successful_results = [r for r in results if r.get('success', False)]
    original_estimates = np.array([r['original_estimate'] for r in successful_results])
    ci_lower = np.array([r['ci_lower'] for r in successful_results])
    ci_upper = np.array([r['ci_upper'] for r in successful_results])
    bootstrap_ses = np.array([r['bootstrap_se'] for r in successful_results])
    
    # Create comprehensive figure
    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    
    # Plot 1: Coverage visualization
    ax = axes[0, 0]
    coverage_rates = analysis_results['coverage_rates']
    target_coverage = 1 - ALPHA
    
    colors = ['red' if i in NULL_INDICES else 'blue' for i in range(N_FEATURES)]
    bars = ax.bar(range(N_FEATURES), coverage_rates * 100, color=colors, alpha=0.7)
    ax.axhline(y=target_coverage * 100, color='black', linestyle='--', linewidth=2, 
               label=f'Target: {target_coverage*100:.0f}%')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Coverage Rate (%)')
    ax.set_title('Bootstrap Confidence Interval Coverage')
    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels([f'γ_{i}' for i in range(N_FEATURES)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add text annotations
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom')
    
    # Plot 2: Significance test calibration
    ax = axes[0, 1]
    rejection_rates = analysis_results['rejection_rates']
    
    bars = ax.bar(range(N_FEATURES), rejection_rates * 100, color=colors, alpha=0.7)
    ax.axhline(y=ALPHA * 100, color='black', linestyle='--', linewidth=2,
               label=f'Type I Error Target: {ALPHA*100:.0f}%')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Rejection Rate (%)')
    ax.set_title('Significance Test Calibration')
    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels([f'γ_{i}' for i in range(N_FEATURES)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add annotations
    for i, bar in enumerate(bars):
        height = bar.get_height()
        status = "Power" if i in NON_NULL_INDICES else "Type I"
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%\n({status})', ha='center', va='bottom', fontsize=8)
    
    # Plot 3-4: Estimate distributions for null vs non-null
    for idx, (param_indices, title_suffix) in enumerate([(NULL_INDICES, "NULL"), (NON_NULL_INDICES, "NON-NULL")]):
        ax = axes[1, idx]
        
        for i in param_indices:
            estimates_i = original_estimates[:, i]
            ax.hist(estimates_i, bins=20, alpha=0.6, density=True, 
                   label=f'γ_{i} (β={TRUE_BETA[i]:.1f})')
            
            # Add theoretical line
            ax.axvline(theoretical_gamma[i], color='red', linestyle='--', alpha=0.8)
            
            # Add normal overlay
            mean_est = np.mean(estimates_i)
            std_est = np.std(estimates_i)
            x_range = np.linspace(estimates_i.min(), estimates_i.max(), 100)
            normal_curve = norm.pdf(x_range, mean_est, std_est)
            ax.plot(x_range, normal_curve, '--', alpha=0.8)
        
        ax.axvline(0, color='black', linestyle='-', alpha=0.5, label='H0: γ=0')
        ax.set_xlabel('Estimate Value')
        ax.set_ylabel('Density')
        ax.set_title(f'Estimate Distributions: {title_suffix} Parameters')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 5: Standard error comparison
    ax = axes[2, 0]
    empirical_ses = analysis_results['empirical_ses']
    mean_bootstrap_ses = analysis_results['mean_bootstrap_ses']
    
    x = np.arange(N_FEATURES)
    width = 0.35
    
    ax.bar(x - width/2, empirical_ses, width, label='Empirical SE', alpha=0.7, color='skyblue')
    ax.bar(x + width/2, mean_bootstrap_ses, width, label='Bootstrap SE', alpha=0.7, color='lightcoral')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Standard Error')
    ax.set_title('Standard Error Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f'γ_{i}' for i in range(N_FEATURES)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: CI width distribution
    ax = axes[2, 1]
    ci_widths = ci_upper - ci_lower
    
    for i in range(N_FEATURES):
        widths_i = ci_widths[:, i]
        ax.hist(widths_i, bins=15, alpha=0.6, density=True,
               label=f'γ_{i}')
    
    ax.set_xlabel('Confidence Interval Width')
    ax.set_ylabel('Density')
    ax.set_title('CI Width Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/bootstrap_calibration_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function for bootstrap calibration analysis."""
    print("BOOTSTRAP UNCERTAINTY CALIBRATION TEST")
    print("="*70)
    print("Testing pigeonhole bootstrap with null coefficients")
    print(f"NULL coefficients: β_{NULL_INDICES} = 0")
    print(f"NON-NULL coefficients: β_{NON_NULL_INDICES} ≠ 0")
    
    print(f"\nConfiguration:")
    print(f"  Simulations: {N_SIMULATIONS}")
    print(f"  Observations per simulation: {N_OBS:,}")
    print(f"  Bootstrap samples: {N_BOOTSTRAP}")
    print(f"  Significance level: {ALPHA}")
    print(f"  Features: {N_FEATURES} (4 non-null + 2 null)")
    
    # Compute theoretical values
    theoretical_gamma, theoretical_bias, scale_factor, true_sigma_total = compute_theoretical_values()
    
    print(f"\nTheoretical Values:")
    print(f"  True β: {TRUE_BETA}")
    print(f"  Theoretical γ: {theoretical_gamma}")
    print(f"  Scale factor: {scale_factor:.6f}")
    
    # Run bootstrap simulations
    print(f"\nRunning {N_SIMULATIONS} bootstrap simulations...")
    results = []
    
    for i in tqdm(range(N_SIMULATIONS), desc="Bootstrap Simulations"):
        result = run_single_bootstrap_simulation(i)
        results.append(result)
    
    # Analyze results
    analysis_results = analyze_coverage_and_significance(results, theoretical_gamma, theoretical_bias)
    
    # Create visualizations
    if analysis_results:
        create_calibration_plots(results, analysis_results, theoretical_gamma)
        
        print(f"\n" + "="*90)
        print("CONCLUSIONS")
        print("="*90)
        print("✓ Bootstrap uncertainty calibration analysis complete!")
        print("✓ Check results/bootstrap_calibration_analysis.png for visualizations")
        print("\nKey findings should show:")
        print("- Coverage rates ≈ 95% for all parameters")  
        print("- Type I error rates ≈ 5% for null coefficients")
        print("- High power (>80%) for non-null coefficients")
        print("- Bootstrap SEs match empirical SEs across simulations")
        print("="*90)
    
    return results, analysis_results

if __name__ == "__main__":
    results, analysis_results = main()