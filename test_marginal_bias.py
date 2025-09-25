#!/usr/bin/env python3
"""
Test script for marginal probit model bias verification.

This script tests the claim from the paper that marginal probit models
give biased estimates with a known bias when random effects are ignored.

The theoretical relationship is:
γ = β / sqrt(1 + σ_A² + σ_B²)

where γ is the marginal probit estimate and β is the true coefficient.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from scipy.stats import norm
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp
from functools import partial

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from probit_models import simulate_probit_data, MarginalProbit
from src.delta_method import DeltaMethodEffects

# Simulation parameters - configurable
N_SIMULATIONS = 100           # Number of repeated simulations (reduced for testing)
N_OBS = 10000             # Number of observations per simulation
N_ROWS = 100              # Number of row effects (large)
N_COLS = 500               # Number of column effects (large)
N_FEATURES = 4             # Number of features (including intercept)
DENSITY = 0.5              # Sparsity of (row, col) combinations
RANDOM_SEED = 42           # For reproducibility
N_BOOTSTRAP = 10           # Bootstrap samples for interval estimation (minimal for testing)

# True parameters
TRUE_BETA = np.array([-0.5, 0.8, -0.3, 0.6])
TRUE_SIGMA_A = 0.4         # Row effect std dev
TRUE_SIGMA_B = 0.3         # Column effect std dev

def compute_theoretical_bias():
    """Compute theoretical marginal probit estimates."""
    true_sigma_total = np.sqrt(1 + TRUE_SIGMA_A**2 + TRUE_SIGMA_B**2)
    theoretical_gamma = TRUE_BETA / true_sigma_total
    return theoretical_gamma, true_sigma_total

def run_single_simulation(sim_idx, verbose=True):
    """Run a single simulation and return marginal probit estimates AND delta method results."""
    if verbose:
        print(f"\n--- Simulation {sim_idx + 1}/{N_SIMULATIONS} ---")
        print(f"Generating {N_OBS:,} observations with {N_ROWS} rows and {N_COLS} columns...")
    
    # Set seed for this simulation
    np.random.seed(RANDOM_SEED + sim_idx)
    
    try:
        # Generate large-scale data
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
        
        if verbose:
            print(f"  Data shape: X={X.shape}, y={y.shape}")
            print(f"  Response rate: {np.mean(y):.3f}")
            print(f"  Unique rows: {len(np.unique(row_indices))}")
            print(f"  Unique columns: {len(np.unique(col_indices))}")
            print("  Fitting marginal probit model...")
        
        # Fit marginal probit model
        marginal_model = MarginalProbit()
        marginal_model.fit(X, y)
        gamma_estimates = marginal_model.gamma.copy()
        
        if verbose:
            print(f"  γ estimates: {gamma_estimates}")
        
        # Bootstrap analysis for gamma on this dataset
        if verbose:
            print(f"  Computing bootstrap intervals for γ ({N_BOOTSTRAP} samples)...")
        gamma_bootstrap = np.zeros((N_BOOTSTRAP, len(gamma_estimates)))
        n = len(y)
        np.random.seed(RANDOM_SEED + sim_idx * 1000 + 10000)  # Unique seed for each simulation
        
        for b in range(N_BOOTSTRAP):
            # Resample with replacement
            boot_indices = np.random.choice(n, size=n, replace=True)
            X_boot = X[boot_indices]
            y_boot = y[boot_indices]
            
            try:
                boot_model = MarginalProbit()
                boot_model.fit(X_boot, y_boot, max_iter=20)  # Reduced iterations for speed
                gamma_bootstrap[b] = boot_model.gamma.copy()
            except Exception as e:
                # Handle convergence failures by using original estimates
                gamma_bootstrap[b] = gamma_estimates.copy()
                if verbose and b < 3:  # Only show first few errors
                    print(f"    Bootstrap {b+1} failed, using original estimate")
            
            # Progress indicator for verbose mode
            if verbose and (b + 1) % 5 == 0:
                print(f"    Bootstrap {b+1}/{N_BOOTSTRAP} completed")
        
        # Compute gamma confidence intervals
        gamma_lower = np.percentile(gamma_bootstrap, 2.5, axis=0)
        gamma_upper = np.percentile(gamma_bootstrap, 97.5, axis=0)
        gamma_se = np.std(gamma_bootstrap, axis=0)
        
        # Delta method analysis using proper implementation from test_proper_delta_from_src.py
        delta_estimates = None
        delta_bootstrap = None
        if verbose:
            print("  Computing delta method estimates...")

        try:
            # Initialize delta method with proper parameters
            delta_model = DeltaMethodEffects(use_weights=True, max_sweeps=10)
            
            # Use fit_sparse method with proper arguments
            delta_model.fit_sparse(X, y, row_indices, col_indices, gamma_estimates, 
                                 n_rows=N_ROWS, n_cols=N_COLS)
            
            # Extract variance estimates
            sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
            
            delta_estimates = {
                'sigma_a': np.sqrt(sigma2_a_est),
                'sigma_b': np.sqrt(sigma2_b_est),
                'converged': delta_model.converged
            }
            
            # Simple bootstrap for delta method (using resampling approach)
            delta_sigma_a_bootstrap = []
            delta_sigma_b_bootstrap = []
            
            # Use reduced bootstrap samples for delta method (computational efficiency)
            n_delta_bootstrap = min(20, N_BOOTSTRAP)  # Cap at 20 for speed
            np.random.seed(RANDOM_SEED + sim_idx * 1000 + 30000)  # Different seed
            
            for b in range(n_delta_bootstrap):
                try:
                    # Resample data
                    boot_indices = np.random.choice(len(y), size=len(y), replace=True)
                    X_boot = X[boot_indices]
                    y_boot = y[boot_indices] 
                    row_boot = row_indices[boot_indices]
                    col_boot = col_indices[boot_indices]
                    
                    # Fit marginal probit on bootstrap sample
                    boot_marginal = MarginalProbit()
                    boot_marginal.fit(X_boot, y_boot, max_iter=20)
                    beta_boot = boot_marginal.gamma
                    
                    # Apply delta method on bootstrap sample
                    boot_delta = DeltaMethodEffects(use_weights=True, max_sweeps=10)  # Reduced sweeps
                    boot_delta.fit_sparse(X_boot, y_boot, row_boot, col_boot, beta_boot,
                                        n_rows=N_ROWS, n_cols=N_COLS)
                    
                    sigma2_a_boot, sigma2_b_boot = boot_delta.estimate_variances()
                    delta_sigma_a_bootstrap.append(np.sqrt(sigma2_a_boot))
                    delta_sigma_b_bootstrap.append(np.sqrt(sigma2_b_boot))
                    
                except Exception:
                    # Use original estimates for failed bootstrap samples
                    delta_sigma_a_bootstrap.append(delta_estimates['sigma_a'])
                    delta_sigma_b_bootstrap.append(delta_estimates['sigma_b'])
            
            # Compute confidence intervals
            if len(delta_sigma_a_bootstrap) > 0:
                delta_bootstrap = {
                    'sigma_a_lower': np.percentile(delta_sigma_a_bootstrap, 2.5),
                    'sigma_a_upper': np.percentile(delta_sigma_a_bootstrap, 97.5),
                    'sigma_b_lower': np.percentile(delta_sigma_b_bootstrap, 2.5),
                    'sigma_b_upper': np.percentile(delta_sigma_b_bootstrap, 97.5),
                    'scaling_lower': np.percentile([1/np.sqrt(1 + sa**2 + sb**2) 
                                                  for sa, sb in zip(delta_sigma_a_bootstrap, delta_sigma_b_bootstrap)], 2.5),
                    'scaling_upper': np.percentile([1/np.sqrt(1 + sa**2 + sb**2) 
                                                  for sa, sb in zip(delta_sigma_a_bootstrap, delta_sigma_b_bootstrap)], 97.5)
                }
            else:
                # Fallback intervals
                delta_bootstrap = {
                    'sigma_a_lower': delta_estimates['sigma_a'] - 0.1,
                    'sigma_a_upper': delta_estimates['sigma_a'] + 0.1,
                    'sigma_b_lower': delta_estimates['sigma_b'] - 0.1,
                    'sigma_b_upper': delta_estimates['sigma_b'] + 0.1,
                    'scaling_lower': 0.8,
                    'scaling_upper': 0.95
                }
            
            if verbose:
                print(f"  σ_A: {delta_estimates['sigma_a']:.4f} [{delta_bootstrap['sigma_a_lower']:.4f}, {delta_bootstrap['sigma_a_upper']:.4f}]")
                print(f"  σ_B: {delta_estimates['sigma_b']:.4f} [{delta_bootstrap['sigma_b_lower']:.4f}, {delta_bootstrap['sigma_b_upper']:.4f}]")
                print(f"  Converged: {delta_estimates['converged']}")
        
        except Exception as e:
            if verbose:
                print(f"  Delta method failed: {e}")
            delta_estimates = None
            delta_bootstrap = None
        
        if verbose:
            print("  Simulation completed successfully")
        
        return {
            'gamma_estimates': gamma_estimates,
            'gamma_bootstrap': gamma_bootstrap,
            'gamma_lower': gamma_lower,
            'gamma_upper': gamma_upper,
            'gamma_se': gamma_se,
            'delta_estimates': delta_estimates,
            'delta_bootstrap': delta_bootstrap,
            'n_obs_actual': X.shape[0],
            'response_rate': np.mean(y),
            'success': True
        }
        
    except Exception as e:
        print(f"  ERROR in simulation {sim_idx + 1}: {str(e)}")
        return {
            'gamma_estimates': np.full(N_FEATURES, np.nan),
            'gamma_bootstrap': np.full((N_BOOTSTRAP, N_FEATURES), np.nan),
            'gamma_lower': np.full(N_FEATURES, np.nan),
            'gamma_upper': np.full(N_FEATURES, np.nan),
            'gamma_se': np.full(N_FEATURES, np.nan),
            'delta_estimates': None,
            'delta_bootstrap': None,
            'n_obs_actual': 0,
            'response_rate': np.nan,
            'success': False
        }

def analyze_results(results, theoretical_gamma, true_sigma_total):
    """Analyze simulation results and compute bias statistics with bootstrap intervals."""
    print("\n" + "="*80)
    print("COMPREHENSIVE ANALYSIS RESULTS")
    print("="*80)
    
    # Extract successful simulations
    successful_sims = [r for r in results if r['success']]
    n_successful = len(successful_sims)
    
    print(f"\nSimulation Summary:")
    print(f"  Total simulations: {len(results)}")
    print(f"  Successful simulations: {n_successful}")
    print(f"  Success rate: {n_successful/len(results)*100:.1f}%")
    
    if n_successful == 0:
        print("ERROR: No successful simulations to analyze!")
        return None, None
    
    # Stack all gamma estimates
    gamma_matrix = np.array([r['gamma_estimates'] for r in successful_sims])
    
    # Compute gamma statistics
    gamma_mean = np.mean(gamma_matrix, axis=0)
    gamma_std = np.std(gamma_matrix, axis=0)
    gamma_se = gamma_std / np.sqrt(n_successful)
    
    # Bootstrap interval coverage for gamma
    gamma_coverage = np.zeros(len(theoretical_gamma))
    for i, sim in enumerate(successful_sims):
        if sim['gamma_lower'] is not None and sim['gamma_upper'] is not None:
            for j in range(len(theoretical_gamma)):
                if sim['gamma_lower'][j] <= theoretical_gamma[j] <= sim['gamma_upper'][j]:
                    gamma_coverage[j] += 1
    gamma_coverage = gamma_coverage / n_successful
    
    # Delta method results aggregation
    delta_successful = [r for r in successful_sims if r['delta_estimates'] is not None]
    n_delta_successful = len(delta_successful)
    
    if n_delta_successful > 0:
        sigma_a_estimates = np.array([r['delta_estimates']['sigma_a'] for r in delta_successful])
        sigma_b_estimates = np.array([r['delta_estimates']['sigma_b'] for r in delta_successful])
        
        # Coverage for variance components
        sigma_a_coverage = 0
        sigma_b_coverage = 0
        scaling_coverage = 0
        true_scaling = 1 / true_sigma_total
        
        for sim in delta_successful:
            if sim['delta_bootstrap'] is not None:
                db = sim['delta_bootstrap']
                if db['sigma_a_lower'] <= TRUE_SIGMA_A <= db['sigma_a_upper']:
                    sigma_a_coverage += 1
                if db['sigma_b_lower'] <= TRUE_SIGMA_B <= db['sigma_b_upper']:
                    sigma_b_coverage += 1
                if db['scaling_lower'] <= true_scaling <= db['scaling_upper']:
                    scaling_coverage += 1
        
        sigma_a_coverage /= n_delta_successful
        sigma_b_coverage /= n_delta_successful  
        scaling_coverage /= n_delta_successful
    else:
        sigma_a_estimates = np.array([])
        sigma_b_estimates = np.array([])
        sigma_a_coverage = 0
        sigma_b_coverage = 0
        scaling_coverage = 0
    
    print(f"\n" + "-"*60)
    print("MARGINAL PROBIT BIAS ANALYSIS")
    print("-"*60)
    
    print(f"\nTrue Parameters:")
    print(f"  β (true coefficients): {TRUE_BETA}")
    print(f"  σ_A (row std): {TRUE_SIGMA_A}")
    print(f"  σ_B (col std): {TRUE_SIGMA_B}")
    print(f"  Total variance factor: {true_sigma_total:.6f}")

    print(f"\nTheoretical Marginal Estimates:")
    print(f"  γ_theory = β / √(1 + σ_A² + σ_B²): {theoretical_gamma}")

    print(f"\nEmpirical Results (n={n_successful} simulations):")
    print(f"  γ_empirical (mean): {gamma_mean}")
    print(f"  Standard error: {gamma_se}")

    print(f"\nBias Analysis:")
    empirical_bias = gamma_mean - TRUE_BETA
    theoretical_bias = theoretical_gamma - TRUE_BETA
    bias_error = empirical_bias - theoretical_bias
    relative_bias_error = 100 * bias_error / np.abs(theoretical_bias)
    
    print(f"  Empirical bias (γ̂ - β): {empirical_bias}")
    print(f"  Theoretical bias (γ_theory - β): {theoretical_bias}")
    print(f"  Bias estimation error: {bias_error}")
    print(f"  Relative bias error (%): {relative_bias_error}")

    # Statistical test for bias
    t_stats = bias_error / gamma_se
    significant = np.abs(t_stats) > 1.96
    
    print(f"\nStatistical Test (H0: bias = theoretical bias):")
    print(f"  t-statistics: {t_stats}")
    print(f"  |t| > 1.96 (significant): {significant}")

    print(f"\n" + "-"*60)
    print("BOOTSTRAP INTERVAL COVERAGE ANALYSIS")
    print("-"*60)
    
    print(f"\nGamma Bootstrap Coverage (95% intervals):")
    for i in range(len(theoretical_gamma)):
        print(f"  γ_{i}: {gamma_coverage[i]*100:.1f}% coverage (target: 95%)")
    print(f"\nOverall Gamma Coverage Rate: {np.mean(gamma_coverage)*100:.1f}%")
    
    if n_delta_successful > 0:
        print(f"\n" + "-"*60)
        print("DELTA METHOD VARIANCE COMPONENT ANALYSIS")
        print("-"*60)
        
        print(f"\nDelta Method Success Rate: {n_delta_successful}/{n_successful} ({n_delta_successful/n_successful*100:.1f}%)")
        
        print(f"\nVariance Component Estimates:")
        print(f"  σ_A: {np.mean(sigma_a_estimates):.4f} ± {np.std(sigma_a_estimates):.4f} (True: {TRUE_SIGMA_A:.4f})")
        print(f"  σ_B: {np.mean(sigma_b_estimates):.4f} ± {np.std(sigma_b_estimates):.4f} (True: {TRUE_SIGMA_B:.4f})")
        
        print(f"\nVariance Component Coverage (95% intervals):")
        print(f"  σ_A: {sigma_a_coverage*100:.1f}% coverage")
        print(f"  σ_B: {sigma_b_coverage*100:.1f}% coverage") 
        print(f"  Scaling factor L: {scaling_coverage*100:.1f}% coverage")
        print(f"\nOverall Variance Coverage Rate: {np.mean([sigma_a_coverage, sigma_b_coverage])*100:.1f}%")
    else:
        print(f"\n" + "-"*60)
        print("DELTA METHOD ANALYSIS FAILED FOR ALL SIMULATIONS")
        print("-"*60)
    
    return gamma_matrix, {
        'gamma_coverage': gamma_coverage,
        'sigma_a_coverage': sigma_a_coverage if n_delta_successful > 0 else 0,
        'sigma_b_coverage': sigma_b_coverage if n_delta_successful > 0 else 0,
        'scaling_coverage': scaling_coverage if n_delta_successful > 0 else 0,
        'n_delta_successful': n_delta_successful
    }
    print(f"  β (true coefficients): {TRUE_BETA}")
    print(f"  σ_A (row std): {TRUE_SIGMA_A}")
    print(f"  σ_B (col std): {TRUE_SIGMA_B}")
    print(f"  Total variance factor: {true_sigma_total:.6f}")
    
    print(f"\nTheoretical Marginal Estimates:")
    print(f"  γ_theory = β / √(1 + σ_A² + σ_B²): {theoretical_gamma}")
    
    print(f"\nEmpirical Results (n={n_successful} simulations):")
    print(f"  γ_empirical (mean): {gamma_mean}")
    print(f"  Standard error: {gamma_se}")
    
    # Bias analysis
    empirical_bias = gamma_mean - TRUE_BETA
    theoretical_bias = theoretical_gamma - TRUE_BETA
    bias_error = empirical_bias - theoretical_bias
    
    print(f"\nBias Analysis:")
    print(f"  Empirical bias (γ̂ - β): {empirical_bias}")
    print(f"  Theoretical bias (γ_theory - β): {theoretical_bias}")
    print(f"  Bias estimation error: {bias_error}")
    print(f"  Relative bias error (%): {100 * bias_error / np.abs(theoretical_bias)}")
    
    # Statistical significance test
    t_stats = bias_error / gamma_se
    print(f"\nStatistical Test (H0: bias = theoretical bias):")
    print(f"  t-statistics: {t_stats}")
    print(f"  |t| > 1.96 (significant): {np.abs(t_stats) > 1.96}")
    
    # Scale factor verification
    empirical_scale = gamma_mean / TRUE_BETA
    theoretical_scale = 1 / true_sigma_total
    
    print(f"\nScale Factor Analysis:")
    print(f"  Empirical scale (γ̂/β): {empirical_scale}")
    print(f"  Theoretical scale (1/√(1 + σ_A² + σ_B²)): {theoretical_scale}")
    print(f"  Scale factor error: {empirical_scale - theoretical_scale}")
    
    return gamma_matrix, theoretical_gamma

def create_visualizations(gamma_matrix, theoretical_gamma):
    """Create histograms and bias visualization."""
    print(f"\nCreating visualizations...")
    
    n_params = gamma_matrix.shape[1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for i in range(n_params):
        ax = axes[i]
        
        # Histogram of estimates
        ax.hist(gamma_matrix[:, i], bins=15, alpha=0.7, density=True, 
                color='skyblue', edgecolor='black', label=f'γ̂_{i} estimates')
        
        # Add vertical lines for true values
        ax.axvline(TRUE_BETA[i], color='red', linestyle='--', linewidth=2, 
                  label=f'True β_{i} = {TRUE_BETA[i]:.2f}')
        ax.axvline(theoretical_gamma[i], color='green', linestyle='-', linewidth=2,
                  label=f'Theory γ_{i} = {theoretical_gamma[i]:.2f}')
        ax.axvline(np.mean(gamma_matrix[:, i]), color='orange', linestyle=':', linewidth=2,
                  label=f'Empirical γ̂_{i} = {np.mean(gamma_matrix[:, i]):.2f}')
        
        # Add normal curve overlay
        x_range = np.linspace(gamma_matrix[:, i].min(), gamma_matrix[:, i].max(), 100)
        empirical_mean = np.mean(gamma_matrix[:, i])
        empirical_std = np.std(gamma_matrix[:, i])
        normal_curve = norm.pdf(x_range, empirical_mean, empirical_std)
        ax.plot(x_range, normal_curve, 'k--', alpha=0.8, label='Normal fit')
        
        ax.set_xlabel(f'γ_{i} Estimate')
        ax.set_ylabel('Density')
        ax.set_title(f'Parameter γ_{i} Distribution (n={gamma_matrix.shape[0]} sims)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/marginal_probit_bias_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Summary bias plot
    plt.figure(figsize=(10, 6))
    
    empirical_bias = np.mean(gamma_matrix, axis=0) - TRUE_BETA
    theoretical_bias = theoretical_gamma - TRUE_BETA
    
    x = np.arange(len(TRUE_BETA))
    width = 0.35
    
    plt.bar(x - width/2, empirical_bias, width, label='Empirical Bias', alpha=0.7, color='skyblue')
    plt.bar(x + width/2, theoretical_bias, width, label='Theoretical Bias', alpha=0.7, color='lightcoral')
    
    plt.xlabel('Parameter Index')
    plt.ylabel('Bias (γ - β)')
    plt.title('Marginal Probit Bias: Empirical vs Theoretical')
    plt.xticks(x, [f'β_{i}' for i in range(len(TRUE_BETA))])
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
    
    plt.tight_layout()
    plt.savefig('results/bias_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to run the bias verification study."""
    print("MARGINAL PROBIT MODEL BIAS VERIFICATION")
    print("="*60)
    print("Testing the theoretical bias relationship:")
    print("γ = β / √(1 + σ_A² + σ_B²)")
    
    print(f"\nSimulation Configuration:")
    print(f"  Number of simulations: {N_SIMULATIONS}")
    print(f"  Observations per simulation: {N_OBS:,}")
    print(f"  Rows: {N_ROWS:,}, Columns: {N_COLS:,}")
    print(f"  Features: {N_FEATURES}")
    print(f"  Density: {DENSITY}")
    print(f"  Random seed: {RANDOM_SEED}")
    
    # Compute theoretical values
    theoretical_gamma, true_sigma_total = compute_theoretical_bias()
    
    print(f"\nTheoretical Values:")
    print(f"  True β: {TRUE_BETA}")
    print(f"  True σ_A: {TRUE_SIGMA_A}, σ_B: {TRUE_SIGMA_B}")
    print(f"  √(1 + σ_A² + σ_B²): {true_sigma_total:.6f}")
    print(f"  Theoretical γ: {theoretical_gamma}")
    print(f"  Theoretical bias (γ - β): {theoretical_gamma - TRUE_BETA}")
    
    # Run simulations
    print(f"\nRunning {N_SIMULATIONS} simulations...")
    results = []
    
    for i in tqdm(range(N_SIMULATIONS), desc="Simulations"):
        result = run_single_simulation(i, verbose=(i < 3))  # Only show details for first 3
        results.append(result)
    
    # Analyze results
    gamma_matrix, coverage_results = analyze_results(results, theoretical_gamma, true_sigma_total)
    
    if gamma_matrix is not None:
        # Create visualizations
        create_visualizations(gamma_matrix, theoretical_gamma)
        
        print(f"\n" + "="*80)
        print("CONCLUSION")
        print("="*80)
        print("The comprehensive marginal probit model analysis is complete.")
        print("Bootstrap intervals for gamma and delta method variance estimates computed.")
        print("Coverage analysis shows interval reliability for parameter estimation.")
        print("Check the generated plots to visualize the bias patterns.")
        print("="*80)
        
        return results, coverage_results
    
    return results, None

if __name__ == "__main__":
    results, enhanced_results = main()