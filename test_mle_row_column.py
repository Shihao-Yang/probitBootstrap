#!/usr/bin/env python3
"""
MLE approach for variance component estimation using row-only and column-only models.

Instead of trying to estimate individual A_i and B_j (which EM fails at), 
this approach uses:

1. ROW-ONLY MODEL: Z_ij = X_ij*β + A_i + ε_ij  (ignoring column effects)
   → Estimates σ_A² via MLE with single random effect per row

2. COLUMN-ONLY MODEL: Z_ij = X_ij*β + B_j + ε_ij  (ignoring row effects) 
   → Estimates σ_B² via MLE with single random effect per column

This avoids the identifiability issues of estimating both A_i and B_j simultaneously,
providing more reliable variance component estimates for the ARC method.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from scipy import stats
from scipy.optimize import minimize

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.random_effects_probit import RandomEffectsProbit
from src.probit_models import MarginalProbit


def simulate_crossed_re_data_with_covariates(n_rows, n_cols, sigma_a, sigma_b, beta_true, 
                                           observation_rate=1.0, seed=None):
    """
    Simulate crossed random effects with covariates and optional missing data.
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_covariates = len(beta_true)
    
    # Generate true random effects (centered)
    a_true = np.random.normal(0, sigma_a, n_rows)
    b_true = np.random.normal(0, sigma_b, n_cols)
    a_true = a_true - a_true.mean()
    b_true = b_true - b_true.mean()
    
    # Create full crossed design
    full_row_groups = np.repeat(np.arange(n_rows), n_cols)
    full_col_groups = np.tile(np.arange(n_cols), n_rows)
    
    # Generate covariates
    n_total = n_rows * n_cols
    X_full = np.zeros((n_total, n_covariates))
    
    for k in range(n_covariates):
        if k == 0:
            # Intercept
            X_full[:, k] = 1.0
        elif k == 1:
            # Continuous covariate
            X_full[:, k] = np.random.normal(0, 1, n_total)
        else:
            # Binary covariate
            X_full[:, k] = np.random.binomial(1, 0.5, n_total)
    
    # Generate true responses
    linear_pred = X_full @ beta_true
    random_effects = a_true[full_row_groups] + b_true[full_col_groups]
    full_z = linear_pred + random_effects + np.random.normal(0, 1, n_total)
    full_y = (full_z > 0).astype(int)
    
    if observation_rate >= 1.0:
        # Complete data
        return (full_y, X_full, full_row_groups, full_col_groups, 
                a_true, b_true, beta_true, full_z)
    
    # Create missing data pattern
    n_target = int(observation_rate * n_total)
    
    # Ensure connectivity
    observed_mask = np.zeros(n_total, dtype=bool)
    
    for i in range(n_rows):
        j = np.random.randint(n_cols)
        observed_mask[i * n_cols + j] = True
        
    for j in range(n_cols):
        i = np.random.randint(n_rows)
        observed_mask[i * n_cols + j] = True
    
    # Fill remaining slots
    n_current = observed_mask.sum()
    if n_current < n_target:
        remaining = np.where(~observed_mask)[0]
        additional = np.random.choice(remaining, min(n_target - n_current, len(remaining)), replace=False)
        observed_mask[additional] = True
    
    # Extract observed data
    y = full_y[observed_mask]
    X = X_full[observed_mask]
    row_groups = full_row_groups[observed_mask]
    col_groups = full_col_groups[observed_mask]
    z_true = full_z[observed_mask]
    
    return y, X, row_groups, col_groups, a_true, b_true, beta_true, z_true


def mle_row_column_approach(y, X, row_groups, col_groups, verbose=False):
    """
    MLE approach using separate row-only and column-only models.
    
    Returns:
    --------
    dict with:
        - sigma_a_sq_est: Row variance estimate from row-only model
        - sigma_b_sq_est: Column variance estimate from column-only model  
        - beta_row: Fixed effects from row-only model
        - beta_col: Fixed effects from column-only model
        - row_model_results: Full results from row-only MLE
        - col_model_results: Full results from column-only MLE
    """
    start_time = time.time()
    
    if verbose:
        print("MLE Row-Column Approach:")
        print(f"  Data: {len(y)} observations")
        print(f"  Rows: {len(np.unique(row_groups))}, Columns: {len(np.unique(col_groups))}")
        print(f"  Covariates: {X.shape[1]}")
    
    results = {}
    
    # ==================== ROW-ONLY MODEL ====================
    if verbose:
        print("  Fitting row-only model: Z_ij = X_ij*β + A_i + ε_ij")
    
    try:
        row_model = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
        row_model.fit(X, y, row_groups)
        
        if row_model.fitted:
            results['row_model_results'] = {
                'beta': row_model.beta_.copy(),
                'sigma': row_model.sigma_,
                'sigma_sq': row_model.sigma_**2,
                'log_likelihood': row_model.log_likelihood_,
                'converged': True,
                'n_iter': 0  # Not tracked in this implementation
            }
            
            if verbose:
                print(f"    Row model converged: σ_A = {row_model.sigma_:.4f} (σ_A² = {row_model.sigma_**2:.4f})")
                print(f"    Row β = {row_model.beta_}")
        else:
            raise ValueError("Row model failed to converge")
            
    except Exception as e:
        if verbose:
            print(f"    Row model failed: {e}")
        results['row_model_results'] = {
            'beta': np.zeros(X.shape[1]),
            'sigma': 0.0,
            'sigma_sq': 0.0,
            'log_likelihood': -np.inf,
            'converged': False,
            'n_iter': 0
        }
    
    # ==================== COLUMN-ONLY MODEL ====================
    if verbose:
        print("  Fitting column-only model: Z_ij = X_ij*β + B_j + ε_ij")
    
    try:
        col_model = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
        col_model.fit(X, y, col_groups)
        
        if col_model.fitted:
            results['col_model_results'] = {
                'beta': col_model.beta_.copy(),
                'sigma': col_model.sigma_,
                'sigma_sq': col_model.sigma_**2,
                'log_likelihood': col_model.log_likelihood_,
                'converged': True,
                'n_iter': 0  # Not tracked in this implementation
            }
            
            if verbose:
                print(f"    Column model converged: σ_B = {col_model.sigma_:.4f} (σ_B² = {col_model.sigma_**2:.4f})")
                print(f"    Column β = {col_model.beta_}")
        else:
            raise ValueError("Column model failed to converge")
            
    except Exception as e:
        if verbose:
            print(f"    Column model failed: {e}")
        results['col_model_results'] = {
            'beta': np.zeros(X.shape[1]),
            'sigma': 0.0,
            'sigma_sq': 0.0,
            'log_likelihood': -np.inf,
            'converged': False,
            'n_iter': 0
        }
    
    # ==================== SUMMARY RESULTS ====================
    computation_time = time.time() - start_time
    
    results.update({
        'sigma_a_sq_est': results['row_model_results']['sigma_sq'],
        'sigma_b_sq_est': results['col_model_results']['sigma_sq'],
        'beta_row': results['row_model_results']['beta'],
        'beta_col': results['col_model_results']['beta'],
        'total_var_est': results['row_model_results']['sigma_sq'] + results['col_model_results']['sigma_sq'],
        'both_converged': results['row_model_results']['converged'] and results['col_model_results']['converged'],
        'computation_time': computation_time,
        'method': 'MLE_Row_Column_Separate'
    })
    
    if verbose:
        print(f"Summary:")
        print(f"  σ_A² estimate: {results['sigma_a_sq_est']:.4f}")
        print(f"  σ_B² estimate: {results['sigma_b_sq_est']:.4f}")
        print(f"  Total variance: {results['total_var_est']:.4f}")
        print(f"  Both converged: {results['both_converged']}")
        print(f"  Computation time: {computation_time:.4f}s")
    
    return results


def test_mle_row_column_approach():
    """Test MLE row-column approach across different scenarios."""
    
    print("🎯 MLE ROW-COLUMN APPROACH FOR VARIANCE ESTIMATION")
    print("=" * 65)
    print("Strategy: Separate MLE for row-only and column-only models")
    print("Goal: Reliable σ_A² and σ_B² estimates without individual effect estimation")
    print()
    
    # Test parameters
    n_rows, n_cols = 12, 10
    sigma_a_true = 0.6
    sigma_b_true = 0.4
    beta_true = np.array([0.2, 0.4, -0.3])  # intercept, continuous, binary
    n_sims = 8
    
    scenarios = [
        {'name': 'Complete', 'obs_rate': 1.0},
        {'name': 'Missing_50pct', 'obs_rate': 0.5},
        {'name': 'Missing_30pct', 'obs_rate': 0.3}
    ]
    
    print(f"TRUE PARAMETERS:")
    print(f"  β = {beta_true}")
    print(f"  σ_A = {sigma_a_true} (σ_A² = {sigma_a_true**2:.4f})")
    print(f"  σ_B = {sigma_b_true} (σ_B² = {sigma_b_true**2:.4f})")
    print(f"  Total variance = {sigma_a_true**2 + sigma_b_true**2:.4f}")
    print(f"Design: {n_rows}×{n_cols} = {n_rows*n_cols} potential observations")
    print()
    
    all_results = []
    
    for scenario in scenarios:
        print(f"SCENARIO: {scenario['name']} ({scenario['obs_rate']:.0%} observed)")
        print("-" * 50)
        
        scenario_results = []
        
        for sim in range(n_sims):
            try:
                # Generate data
                y, X, row_groups, col_groups, a_true, b_true, beta_true_sim, z_true = simulate_crossed_re_data_with_covariates(
                    n_rows, n_cols, sigma_a_true, sigma_b_true, beta_true,
                    observation_rate=scenario['obs_rate'], seed=sim + 500
                )
                
                # Run MLE row-column approach
                result = mle_row_column_approach(
                    y, X, row_groups, col_groups,
                    verbose=(sim == 0)  # Show details for first simulation
                )
                
                # Compute metrics
                sigma_a_error = abs(result['sigma_a_sq_est'] - sigma_a_true**2)
                sigma_b_error = abs(result['sigma_b_sq_est'] - sigma_b_true**2)
                total_var_true = sigma_a_true**2 + sigma_b_true**2
                total_var_recovery = result['total_var_est'] / total_var_true
                
                # Fixed effect errors
                beta_row_error = np.linalg.norm(result['beta_row'] - beta_true)
                beta_col_error = np.linalg.norm(result['beta_col'] - beta_true)
                
                scenario_results.append({
                    'scenario': scenario['name'],
                    'simulation': sim,
                    'obs_rate': scenario['obs_rate'],
                    'n_obs': len(y),
                    'sigma_a_est': result['sigma_a_sq_est'],
                    'sigma_b_est': result['sigma_b_sq_est'],
                    'sigma_a_error': sigma_a_error,
                    'sigma_b_error': sigma_b_error,
                    'total_var_est': result['total_var_est'],
                    'total_var_recovery': total_var_recovery,
                    'beta_row_error': beta_row_error,
                    'beta_col_error': beta_col_error,
                    'both_converged': result['both_converged'],
                    'computation_time': result['computation_time'],
                    'row_converged': result['row_model_results']['converged'],
                    'col_converged': result['col_model_results']['converged']
                })
                
                if sim == 0:  # Show details for first simulation
                    print(f"  Example results:")
                    print(f"    σ_A² est: {result['sigma_a_sq_est']:.4f} (true: {sigma_a_true**2:.4f}, error: {sigma_a_error:.4f})")
                    print(f"    σ_B² est: {result['sigma_b_sq_est']:.4f} (true: {sigma_b_true**2:.4f}, error: {sigma_b_error:.4f})")
                    print(f"    Total recovery: {total_var_recovery:.3f}")
                    print(f"    Both converged: {result['both_converged']}")
                
            except Exception as e:
                print(f"  Simulation {sim} failed: {e}")
                continue
        
        all_results.extend(scenario_results)
        
        # Scenario summary
        if scenario_results:
            df = pd.DataFrame(scenario_results)
            print(f"\nSCENARIO SUMMARY ({len(df)} successful runs):")
            print(f"  Average observations: {df['n_obs'].mean():.0f}")
            print(f"  Both models converged: {df['both_converged'].mean():.1%}")
            print(f"  Row model converged: {df['row_converged'].mean():.1%}")
            print(f"  Column model converged: {df['col_converged'].mean():.1%}")
            print(f"  Average computation time: {df['computation_time'].mean():.3f}s")
            print(f"  Variance Recovery:")
            print(f"    σ_A² error: {df['sigma_a_error'].mean():.4f} ± {df['sigma_a_error'].std():.4f}")
            print(f"    σ_B² error: {df['sigma_b_error'].mean():.4f} ± {df['sigma_b_error'].std():.4f}")
            print(f"    Total recovery: {df['total_var_recovery'].mean():.3f} ± {df['total_var_recovery'].std():.3f}")
            print(f"  Fixed Effect Errors:")
            print(f"    Row model β error: {df['beta_row_error'].mean():.4f} ± {df['beta_row_error'].std():.4f}")
            print(f"    Col model β error: {df['beta_col_error'].mean():.4f} ± {df['beta_col_error'].std():.4f}")
            print()
    
    # Create visualization
    if all_results:
        create_mle_comparison_visualization(all_results, sigma_a_true, sigma_b_true, beta_true)
        
        # Save results
        results_df = pd.DataFrame(all_results)
        results_df.to_csv('results/mle_row_column_approach.csv', index=False)
        print("💾 Results saved: results/mle_row_column_approach.csv")


def create_mle_comparison_visualization(results, sigma_a_true, sigma_b_true, beta_true):
    """Create visualization for MLE row-column approach results."""
    
    df = pd.DataFrame(results)
    scenarios = df['scenario'].unique()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('MLE Row-Column Approach: Separate Variance Component Estimation', fontsize=16)
    
    colors = ['blue', 'red', 'green']
    
    # Plot 1: Variance component estimates vs truth
    ax = axes[0, 0]
    
    true_vars = [sigma_a_true**2, sigma_b_true**2]
    var_names = ['σ_A²', 'σ_B²']
    x = np.arange(len(true_vars))
    width = 0.25
    
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            avg_vars = [scenario_df['sigma_a_est'].mean(), scenario_df['sigma_b_est'].mean()]
            std_vars = [scenario_df['sigma_a_est'].std(), scenario_df['sigma_b_est'].std()]
            
            ax.bar(x + i*width, avg_vars, width, yerr=std_vars,
                   alpha=0.7, label=scenario, color=colors[i], capsize=3)
    
    ax.plot(x + width, true_vars, 'ko-', linewidth=2, markersize=8, label='True Values')
    ax.set_xlabel('Variance Component')
    ax.set_ylabel('Variance Estimate')
    ax.set_title('Variance Component Recovery')
    ax.set_xticks(x + width)
    ax.set_xticklabels(var_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Total variance recovery ratios
    ax = axes[0, 1]
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            ax.scatter(scenario_df.index, scenario_df['total_var_recovery'], 
                      alpha=0.7, label=scenario, s=80)
    
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
    ax.set_xlabel('Simulation')
    ax.set_ylabel('Total Variance Recovery Ratio')
    ax.set_title('Total Variance Recovery Performance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Convergence rates
    ax = axes[0, 2]
    
    conv_metrics = ['Both Models', 'Row Only', 'Column Only']
    x = np.arange(len(conv_metrics))
    
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            rates = [
                scenario_df['both_converged'].mean(),
                scenario_df['row_converged'].mean(),
                scenario_df['col_converged'].mean()
            ]
            ax.bar(x + i*width, rates, width, alpha=0.7,
                   label=scenario, color=colors[i])
    
    ax.set_ylabel('Convergence Rate')
    ax.set_title('Model Convergence Rates')
    ax.set_xticks(x + width)
    ax.set_xticklabels(conv_metrics)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    # Plot 4: Individual variance errors
    ax = axes[1, 0]
    
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            ax.scatter(scenario_df['sigma_a_error'], scenario_df['sigma_b_error'],
                      alpha=0.7, label=scenario, s=80)
    
    ax.set_xlabel('σ_A² Absolute Error')
    ax.set_ylabel('σ_B² Absolute Error') 
    ax.set_title('Individual Variance Component Errors')
    ax.plot([0, ax.get_xlim()[1]], [0, ax.get_ylim()[1]], 'r--', alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Fixed effect errors comparison
    ax = axes[1, 1]
    
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            ax.scatter(scenario_df['beta_row_error'], scenario_df['beta_col_error'],
                      alpha=0.7, label=scenario, s=80)
    
    ax.set_xlabel('Row Model β Error')
    ax.set_ylabel('Column Model β Error')
    ax.set_title('Fixed Effect Estimation Comparison')
    ax.plot([0, ax.get_xlim()[1]], [0, ax.get_ylim()[1]], 'r--', alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Performance summary
    ax = axes[1, 2]
    
    metrics = ['Conv Rate', 'σ_A² Error', 'σ_B² Error', 'Total Recovery']
    x = np.arange(len(metrics))
    
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            stats_vals = [
                scenario_df['both_converged'].mean(),
                scenario_df['sigma_a_error'].mean(),
                scenario_df['sigma_b_error'].mean(),
                scenario_df['total_var_recovery'].mean()
            ]
            ax.bar(x + i*width, stats_vals, width, alpha=0.7,
                   label=scenario, color=colors[i])
    
    ax.set_ylabel('Metric Value')
    ax.set_title('Performance Summary')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/mle_row_column_analysis.png', dpi=300, bbox_inches='tight')
    print("📊 MLE row-column analysis saved: results/mle_row_column_analysis.png")
    plt.show()


if __name__ == "__main__":
    print("🎯 Testing MLE Row-Column Approach")
    print("🔄 Row-only model: Z_ij = X_ij*β + A_i + ε_ij")
    print("🔄 Column-only model: Z_ij = X_ij*β + B_j + ε_ij")
    print("📊 Integrated variance estimation without individual effects")
    print()
    
    test_mle_row_column_approach()