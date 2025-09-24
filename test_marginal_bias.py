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

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from probit_models import simulate_probit_data, MarginalProbit

# Simulation parameters - configurable
N_SIMULATIONS = 20          # Number of repeated simulations
N_OBS = 10000             # Number of observations per simulation
N_ROWS = 100              # Number of row effects (large)
N_COLS = 500               # Number of column effects (large)
N_FEATURES = 4             # Number of features (including intercept)
DENSITY = 0.5              # Sparsity of (row, col) combinations
RANDOM_SEED = 42           # For reproducibility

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
    """Run a single simulation and return marginal probit estimates."""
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
        
        if verbose:
            print(f"  γ estimates: {marginal_model.gamma}")
            print("  Simulation completed successfully")
        
        return {
            'gamma_estimates': marginal_model.gamma.copy(),
            'n_obs_actual': X.shape[0],
            'response_rate': np.mean(y),
            'success': True
        }
        
    except Exception as e:
        print(f"  ERROR in simulation {sim_idx + 1}: {str(e)}")
        return {
            'gamma_estimates': np.full(N_FEATURES, np.nan),
            'n_obs_actual': 0,
            'response_rate': np.nan,
            'success': False
        }

def analyze_results(results, theoretical_gamma, true_sigma_total):
    """Analyze simulation results and compute bias statistics."""
    print("\n" + "="*80)
    print("BIAS ANALYSIS RESULTS")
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
        return
    
    # Stack all gamma estimates
    gamma_matrix = np.array([r['gamma_estimates'] for r in successful_sims])
    
    # Compute statistics
    gamma_mean = np.mean(gamma_matrix, axis=0)
    gamma_std = np.std(gamma_matrix, axis=0)
    gamma_se = gamma_std / np.sqrt(n_successful)
    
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
    gamma_matrix, theoretical_gamma = analyze_results(results, theoretical_gamma, true_sigma_total)
    
    if gamma_matrix is not None:
        # Create visualizations
        create_visualizations(gamma_matrix, theoretical_gamma)
        
        print(f"\n" + "="*80)
        print("CONCLUSION")
        print("="*80)
        print("The marginal probit model bias verification is complete.")
        print("Check the generated plots to visualize the bias patterns.")
        print("The theoretical bias prediction should closely match empirical results")
        print("when sample sizes are large and simulations are repeated.")
        print("="*80)
    
    return results

if __name__ == "__main__":
    results = main()