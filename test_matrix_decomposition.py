#!/usr/bin/env python3
"""
Test and compare EM algorithm variance estimation vs MLE approach.

This script implements and tests the EM algorithm for estimating 
σ_A² and σ_B² as described in the research ideas.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from tqdm import tqdm

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils import simulate_crossed_re_data, estimate_variance_components_em_probit
from random_effects_probit import RandomEffectsProbit
from interruption_handler import SimulationRunner


def single_em_mle_comparison(sim_idx, scenario_params):
    """
    Run a single EM vs MLE comparison simulation.
    
    Parameters:
    -----------
    sim_idx : int
        Simulation index for reproducibility
    scenario_params : dict
        Scenario parameters including sigma_a, sigma_b, n_rows, n_cols, beta_true
        
    Returns:
    --------
    dict : Simulation result
    """
    try:
        # Extract parameters
        sigma_a_true = scenario_params["sigma_a"]
        sigma_b_true = scenario_params["sigma_b"]
        n_rows = scenario_params["n_rows"]
        n_cols = scenario_params["n_cols"]
        beta_true = scenario_params["beta_true"]
        
        # Generate data
        X, y, row_groups, col_groups, a_true, b_true = simulate_crossed_re_data(
            n_rows, n_cols, beta_true, sigma_a_true, sigma_b_true,
            seed=sim_idx + 1000  # Ensure unique seeds
        )
        
        # Method 1: EM algorithm (new approach)
        em_start = time.time()
        em_result = estimate_variance_components_em_probit(
            X, y, row_groups, col_groups, max_iter=100, verbose=False
        )
        em_time = time.time() - em_start
        
        # Method 2: MLE approach (established, but slow)
        mle_start = time.time()
        
        # Row-only MLE
        row_model = RandomEffectsProbit(method='gauss_hermite', quad_points=5)  # Fast settings
        row_model.fit(X, y, row_groups)
        
        # Column-only MLE  
        col_model = RandomEffectsProbit(method='gauss_hermite', quad_points=5)
        col_model.fit(X, y, col_groups)
        
        mle_time = time.time() - mle_start
        
        # Calculate derived metrics
        total_var_true = sigma_a_true**2 + sigma_b_true**2
        em_total = em_result['sigma_a_sq'] + em_result['sigma_b_sq']
        mle_total = row_model.sigma_**2 + col_model.sigma_**2
        
        # Return comprehensive results
        return {
            'simulation': sim_idx,
            'sigma_a_true': sigma_a_true**2,
            'sigma_b_true': sigma_b_true**2,
            'total_var_true': total_var_true,
            
            # EM results
            'em_sigma_a': em_result['sigma_a_sq'],
            'em_sigma_b': em_result['sigma_b_sq'],
            'em_total': em_total,
            'em_time': em_time,
            'em_converged': em_result['converged'],
            'em_iterations': em_result['n_iter'],
            
            # MLE results
            'mle_sigma_a': row_model.sigma_**2,
            'mle_sigma_b': col_model.sigma_**2,
            'mle_total': mle_total,
            'mle_time': mle_time,
            
            # Comparisons
            'speedup': mle_time / em_time if em_time > 1e-6 else float('inf'),
            'em_recovery': em_total / total_var_true,
            'mle_recovery': mle_total / total_var_true,
            
            # Individual component accuracies
            'em_row_error': em_result['sigma_a_sq'] - sigma_a_true**2,
            'em_col_error': em_result['sigma_b_sq'] - sigma_b_true**2,
            'mle_row_error': row_model.sigma_**2 - sigma_a_true**2,
            'mle_col_error': col_model.sigma_**2 - sigma_b_true**2,
        }
        
    except Exception as e:
        # Return failure record
        return {
            'simulation': sim_idx,
            'error': str(e),
            'failed': True
        }


def analyze_em_mle_results(results):
    """Analyze EM vs MLE comparison results with interruption handling."""
    
    # Filter out failed results
    successful_results = [r for r in results if not r.get('failed', False)]
    
    if len(successful_results) == 0:
        print("❌ No successful comparisons to analyze")
        return
    
    df = pd.DataFrame(successful_results)
    n_results = len(df)
    
    print(f"\n📊 EM ALGORITHM VS MLE ANALYSIS")
    print("=" * 60)
    print(f"Successful comparisons: {n_results}")
    
    if len(results) > n_results:
        print(f"Failed simulations: {len(results) - n_results}")
    print()
    
    # Convergence analysis
    convergence_rate = df['em_converged'].mean()
    avg_iterations = df['em_iterations'].mean()
    
    print(f"EM ALGORITHM PERFORMANCE:")
    print(f"  Convergence rate: {convergence_rate:.1%}")
    print(f"  Average iterations: {avg_iterations:.1f}")
    print()
    
    # Speed comparison
    avg_speedup = df['speedup'].median()  # Use median for robustness
    speedup_std = df['speedup'].std()
    
    print(f"SPEED COMPARISON:")
    print(f"  EM algorithm: {df['em_time'].mean():.4f}s ± {df['em_time'].std():.4f}s")
    print(f"  MLE approach: {df['mle_time'].mean():.2f}s ± {df['mle_time'].std():.2f}s")
    print(f"  Speedup: {avg_speedup:.1f}x (median)")
    print()
    
    # Accuracy comparison
    print("ACCURACY COMPARISON:")
    
    # Row variance component
    em_row_bias = df['em_row_error'].mean()
    mle_row_bias = df['mle_row_error'].mean()
    em_row_rmse = np.sqrt((df['em_row_error']**2).mean())
    mle_row_rmse = np.sqrt((df['mle_row_error']**2).mean())
    
    print(f"  Row variance σ_A²:")
    print(f"    EM algorithm bias: {em_row_bias:.4f} (RMSE: {em_row_rmse:.4f})")
    print(f"    MLE bias: {mle_row_bias:.4f} (RMSE: {mle_row_rmse:.4f})")
    
    # Column variance component
    em_col_bias = df['em_col_error'].mean()
    mle_col_bias = df['mle_col_error'].mean()
    em_col_rmse = np.sqrt((df['em_col_error']**2).mean())
    mle_col_rmse = np.sqrt((df['mle_col_error']**2).mean())
    
    print(f"  Column variance σ_B²:")
    print(f"    EM algorithm bias: {em_col_bias:.4f} (RMSE: {em_col_rmse:.4f})")
    print(f"    MLE bias: {mle_col_bias:.4f} (RMSE: {mle_col_rmse:.4f})")
    
    # Total variance recovery
    em_recovery_mean = df['em_recovery'].mean()
    mle_recovery_mean = df['mle_recovery'].mean()
    
    print(f"  Total variance recovery:")
    print(f"    EM algorithm: {em_recovery_mean:.3f} ± {df['em_recovery'].std():.3f}")
    print(f"    MLE: {mle_recovery_mean:.3f} ± {df['mle_recovery'].std():.3f}")
    print()
    
    # Summary conclusions
    print("KEY FINDINGS:")
    print("=" * 30)
    
    print(f"🚀 SPEED: EM algorithm is {avg_speedup:.1f}x faster")
    if avg_speedup > 50:
        print("   ✅ MAJOR speedup - suitable for real-time applications")
    elif avg_speedup > 10:
        print("   ✅ Significant speedup - great for simulation studies")
    else:
        print("   ✅ Good speedup")
    
    print(f"🔄 CONVERGENCE: {convergence_rate:.0%} success rate in {avg_iterations:.0f} iterations")
    if convergence_rate > 0.9:
        print("   ✅ Highly reliable convergence")
    elif convergence_rate > 0.7:
        print("   ✅ Good convergence")
    else:
        print("   ⚠️ Some convergence issues")
    
    # Recovery comparison
    recovery_diff = abs(em_recovery_mean - mle_recovery_mean)
    if recovery_diff < 0.1:
        print("✅ Similar total variance recovery to MLE")
    elif recovery_diff < 0.2:
        print("⚠️ Moderately different variance recovery from MLE")
    else:
        print("⚠️ Substantially different variance recovery from MLE")
        
    print(f"   EM recovery: {em_recovery_mean:.3f}")
    print(f"   MLE recovery: {mle_recovery_mean:.3f}")
    
    # Create visualization if we have enough results
    if n_results >= 3:
        create_em_comparison_plots(df)
    else:
        print(f"\n📊 Skipping visualization (need ≥3 results, have {n_results})")


def compare_variance_estimation_methods(n_simulations=20):
    """
    Compare EM algorithm vs MLE approaches for variance estimation.
    Uses interruption handler for graceful Ctrl+C handling.
    """
    print("EM ALGORITHM VS MLE COMPARISON")
    print("=" * 60)
    print("🔍 Focus: Balanced scenario for development efficiency")
    print("🛑 Press Ctrl+C anytime to interrupt and see partial results")
    print()
    
    # Focus on BALANCED scenario only for development
    scenario_params = {
        "sigma_a": 0.4,      # Moderate row effects
        "sigma_b": 0.3,      # Moderate column effects  
        "n_rows": 10,        # Small for fast testing
        "n_cols": 8,         # Small for fast testing
        "beta_true": np.array([0.1, -0.3])  # Simple fixed effects
    }
    
    print(f"BALANCED SCENARIO PARAMETERS:")
    print(f"  Data size: {scenario_params['n_rows']} × {scenario_params['n_cols']} = {scenario_params['n_rows'] * scenario_params['n_cols']} observations")
    print(f"  True σ_A = {scenario_params['sigma_a']} (σ_A² = {scenario_params['sigma_a']**2:.4f})")
    print(f"  True σ_B = {scenario_params['sigma_b']} (σ_B² = {scenario_params['sigma_b']**2:.4f})")
    print(f"  True β = {scenario_params['beta_true']}")
    print(f"  Total variance σ_A² + σ_B² = {scenario_params['sigma_a']**2 + scenario_params['sigma_b']**2:.4f}")
    print()
    
    # Set up simulation runner with interruption handling
    runner = SimulationRunner(
        simulation_function=single_em_mle_comparison,
        summary_function=analyze_em_mle_results,
        save_path="results/em_mle_comparison_partial.csv",
        progress_desc="EM vs MLE"
    )
    
    # Run simulations with automatic interruption handling
    results = runner.run(n_simulations, scenario_params=scenario_params)
    
    return results


def analyze_em_comparison_results(results_df):
    """Analyze and visualize EM vs MLE comparison results (legacy function)."""
    # Convert to list format for new analyzer
    results_list = results_df.to_dict('records')
    analyze_em_mle_results(results_list)


def create_em_comparison_plots(results_df):
    """Create EM vs MLE comparison visualizations."""
    
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'EM Algorithm vs MLE Comparison ({len(results_df)} simulations)', fontsize=16)
    
    # Plot 1: Speed comparison
    ax = axes[0, 0]
    scatter = ax.scatter(results_df['em_time'], results_df['mle_time'], 
               alpha=0.6, c=results_df['speedup'], cmap='viridis', s=50)
    ax.set_xlabel('EM Time (s)')
    ax.set_ylabel('MLE Time (s)')
    ax.set_title('Computation Time Comparison')
    
    # Add speedup reference lines
    time_max = max(results_df['em_time'].max(), results_df['mle_time'].max())
    for speedup in [10, 100, 1000]:
        x_range = np.linspace(0.001, time_max/speedup, 100)
        ax.plot(x_range, speedup * x_range, '--', alpha=0.5, 
               label=f'{speedup}x')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Speedup')
    
    # Plot 2: Recovery comparison
    ax = axes[0, 1]
    ax.scatter(results_df['em_recovery'], results_df['mle_recovery'], 
              alpha=0.6, s=50)
    ax.set_xlabel('EM Recovery Ratio')
    ax.set_ylabel('MLE Recovery Ratio')
    ax.set_title('Total Variance Recovery Comparison')
    
    # Perfect recovery lines
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect MLE')
    ax.axvline(x=1.0, color='blue', linestyle='--', alpha=0.7, label='Perfect EM')
    # Diagonal line
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), 
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, 'k--', alpha=0.5, label='Equal Recovery')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: True vs estimated (both methods)
    ax = axes[1, 0]
    # EM estimates
    ax.scatter(results_df['sigma_a_true'], results_df['em_sigma_a'],
              alpha=0.6, label='EM Row', marker='o', s=50)
    ax.scatter(results_df['sigma_b_true'], results_df['em_sigma_b'],
              alpha=0.6, label='EM Column', marker='s', s=50)
    # MLE estimates  
    ax.scatter(results_df['sigma_a_true'], results_df['mle_sigma_a'],
              alpha=0.4, label='MLE Row', marker='^', s=30)
    ax.scatter(results_df['sigma_b_true'], results_df['mle_sigma_b'],
              alpha=0.4, label='MLE Column', marker='v', s=30)
    
    # Perfect estimation line
    all_true = np.concatenate([results_df['sigma_a_true'], results_df['sigma_b_true']])
    all_est = np.concatenate([results_df['em_sigma_a'], results_df['em_sigma_b'], 
                             results_df['mle_sigma_a'], results_df['mle_sigma_b']])
    min_val = max(0, min(np.min(all_true), np.min(all_est)))
    max_val = max(np.max(all_true), np.max(all_est))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, label='Perfect')
    ax.set_xlabel('True Variance')
    ax.set_ylabel('Estimated Variance')
    ax.set_title('True vs Estimated Variance Components')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Convergence and timing analysis
    ax = axes[1, 1]
    
    # Create convergence histogram
    ax.hist(results_df[results_df['em_converged']]['em_iterations'], 
            bins=min(10, len(results_df)//2), alpha=0.7, edgecolor='black',
            label=f'Converged (n={results_df["em_converged"].sum()})')
    
    if not results_df['em_converged'].all():
        ax.axvline(x=100, color='red', linestyle='--', alpha=0.7, 
                  label=f'Max Iter (n={(~results_df["em_converged"]).sum()})')
    
    ax.axvline(x=results_df[results_df['em_converged']]['em_iterations'].mean(), 
               color='blue', linestyle='-', linewidth=2,
               label=f'Mean: {results_df[results_df["em_converged"]]["em_iterations"].mean():.1f}')
    ax.set_xlabel('EM Iterations to Convergence')
    ax.set_ylabel('Frequency') 
    ax.set_title('EM Algorithm Convergence Analysis')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = 'results/em_algorithm_comparison.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Comparison visualization saved: {plot_path}")
    plt.show()


if __name__ == "__main__":
    print("🚀 Starting EM algorithm vs MLE comparison...")
    print("💡 Focus on BALANCED scenario for development efficiency")
    print("🛑 Press Ctrl+C anytime for graceful interruption and partial results")
    print()
    
    # Run comparison with interruption handling
    results = compare_variance_estimation_methods(n_simulations=20)  # Reasonable number
    
    if results is not None and len(results) > 0:
        # Convert to DataFrame for legacy analysis functions
        successful_results = [r for r in results if not r.get('failed', False)]
        
        if successful_results:
            results_df = pd.DataFrame(successful_results)
            
            # Save final results
            results_df.to_csv('results/em_algorithm_comparison.csv', index=False)
            print(f"\n💾 Final results saved: results/em_algorithm_comparison.csv")
            
            # If we didn't get interrupted analysis, do it now
            if len(successful_results) >= 3:  # Need minimum results for meaningful analysis
                print("\n" + "="*60)
                print("FINAL ANALYSIS (Complete Dataset)")
                print("="*60)
                analyze_em_comparison_results(results_df)
        else:
            print("❌ No successful comparisons completed")
    else:
        print("❌ Analysis was interrupted before any results")