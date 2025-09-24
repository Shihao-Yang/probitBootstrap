#!/usr/bin/env python3
"""
Variance Estimate Reliability Study

This script runs multiple repetitions to assess:
1. Systematic bias in variance component estimates
2. Variability and consistency across samples
3. Reliability of partial recovery pattern

We want to understand how reliable our univariate random effects estimates are
before proceeding with bias correction.

Author: GitHub Copilot
Date: September 24, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.random_effects_probit import RandomEffectsProbit
from src.utils import simulate_crossed_re_data
import pandas as pd

def variance_estimate_reliability_study():
    """
    Comprehensive study of variance estimate reliability across multiple simulations.
    Now with graceful interruption handling and speed optimizations.
    """
    print("VARIANCE ESTIMATE RELIABILITY STUDY")
    print("=" * 60)
    
    # Simulation parameters - reduced for faster computation
    n_simulations = 30  # Reduced from 50
    n_rows, n_cols = 20, 15  # Reduced from 25x20 to 20x15 for speed
    beta_true = np.array([0.2, -0.5, 0.3])  # Reduced to 3 parameters
    
    # Test different variance scenarios
    scenarios = [
        {"name": "Balanced", "sigma_a": 0.4, "sigma_b": 0.3},
        {"name": "Row-dominant", "sigma_a": 0.6, "sigma_b": 0.2}, 
        {"name": "Column-dominant", "sigma_a": 0.2, "sigma_b": 0.5},
    ]  # Reduced scenarios for speed
    
    print(f"Design: {n_simulations} simulations per scenario (reduced for speed)")
    print(f"Data size: {n_rows} × {n_cols} = {n_rows * n_cols} observations")
    print(f"True β: {beta_true}")
    print("Press Ctrl-C anytime to stop and analyze completed results")
    print()
    
    all_results = []
    total_attempted = 0
    
    # Graceful interruption handling
    import signal
    interrupted = False
    
    def signal_handler(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("\n\n⚠️  INTERRUPTION DETECTED!")
        print("Finishing current simulation and then summarizing results...")
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        for scenario in scenarios:
            if interrupted:
                break
                
            sigma_a_true = scenario["sigma_a"]
            sigma_b_true = scenario["sigma_b"]
            scenario_name = scenario["name"]
            
            print(f"SCENARIO: {scenario_name}")
            print(f"True σ_A = {sigma_a_true}, σ_B = {sigma_b_true}")
            print(f"True σ_A² = {sigma_a_true**2:.4f}, σ_B² = {sigma_b_true**2:.4f}")
            print(f"True total variance = {sigma_a_true**2 + sigma_b_true**2:.4f}")
            print()
            
            # Storage for this scenario
            scenario_results = []
            
            # Run simulations with progress tracking
            print(f"Running up to {n_simulations} simulations...")
            pbar = tqdm(range(n_simulations), desc=f"{scenario_name}")
            
            for sim in pbar:
                if interrupted:
                    print(f"\n  Stopping at simulation {sim+1}/{n_simulations}")
                    break
                    
                total_attempted += 1
                
                try:
                    # Generate data
                    X, y, row_groups, col_groups, a_true, b_true = simulate_crossed_re_data(
                        n_rows, n_cols, beta_true, sigma_a_true, sigma_b_true, 
                        seed=sim + 1000 + hash(scenario_name) % 1000
                    )
                    
                    # Fit row-only model with speed optimizations
                    row_model = RandomEffectsProbit(method='gauss_hermite', quad_points=8)  # Reduced from 12
                    row_model.fit(X, y, row_groups)
                    
                    # Fit column-only model  
                    col_model = RandomEffectsProbit(method='gauss_hermite', quad_points=8)  # Reduced from 12
                    col_model.fit(X, y, col_groups)
                    
                    # Store results immediately
                    result = {
                        'scenario': scenario_name,
                        'simulation': sim,
                        'sigma_a_true': sigma_a_true**2,
                        'sigma_b_true': sigma_b_true**2, 
                        'sigma_a_est': row_model.sigma_**2,
                        'sigma_b_est': col_model.sigma_**2,
                        'row_bias': row_model.sigma_**2 - sigma_a_true**2,
                        'col_bias': col_model.sigma_**2 - sigma_b_true**2,
                        'total_true': sigma_a_true**2 + sigma_b_true**2,
                        'total_est': row_model.sigma_**2 + col_model.sigma_**2,
                        'recovery_ratio': (row_model.sigma_**2 + col_model.sigma_**2) / (sigma_a_true**2 + sigma_b_true**2),
                        'row_beta': row_model.beta_,
                        'col_beta': col_model.beta_
                    }
                    
                    scenario_results.append(result)
                    all_results.append(result)
                    
                    # Update progress bar with current stats
                    if len(scenario_results) > 0:
                        current_recovery = np.mean([r['recovery_ratio'] for r in scenario_results])
                        pbar.set_postfix({'Recovery': f'{current_recovery:.3f}', 'Success': len(scenario_results)})
                    
                except Exception as e:
                    if sim < 3:  # Only print first few failures
                        tqdm.write(f"  Simulation {sim+1} failed: {e}")
                    continue
                    
            pbar.close()
            
            # Print scenario summary
            if scenario_results:
                n_success = len(scenario_results)
                row_estimates = [r['sigma_a_est'] for r in scenario_results]
                col_estimates = [r['sigma_b_est'] for r in scenario_results]
                
                row_mean = np.mean(row_estimates)
                row_std = np.std(row_estimates)
                col_mean = np.mean(col_estimates)
                col_std = np.std(col_estimates)
                recovery_mean = np.mean([r['recovery_ratio'] for r in scenario_results])
                
                print(f"\n{scenario_name} Results ({n_success} successful):")
                print(f"  Row σ²: {row_mean:.4f} ± {row_std:.4f} (true: {sigma_a_true**2:.4f})")
                print(f"  Col σ²: {col_mean:.4f} ± {col_std:.4f} (true: {sigma_b_true**2:.4f})")
                print(f"  Recovery: {recovery_mean:.3f}")
                print()
            else:
                print(f"No successful simulations for {scenario_name}")
                print()
            
            if interrupted:
                print(f"⚠️  Interrupted after {scenario_name}")
                break
                
            print("-" * 50)
    
    except KeyboardInterrupt:
        interrupted = True
        print("\n⚠️  Received interrupt signal during processing")
    
    # Always analyze whatever results we have
    if all_results:
        results_df = pd.DataFrame(all_results)
        
        print("ANALYSIS OF AVAILABLE RESULTS")
        print("=" * 50)
        print(f"Total simulations completed: {len(all_results)}")
        scenarios_completed = results_df['scenario'].unique()
        print(f"Scenarios with data: {list(scenarios_completed)}")
        print()
        
        # Group by scenario for summary (only for scenarios with data)
        scenario_summary = results_df.groupby('scenario').agg({
            'sigma_a_est': ['count', 'mean', 'std'],
            'sigma_b_est': ['mean', 'std'], 
            'row_bias': ['mean', 'std'],
            'col_bias': ['mean', 'std'],
            'recovery_ratio': ['mean', 'std']
        }).round(4)
        
        print("Summary by scenario (available data):")
        print(scenario_summary)
        print()
        
        # Overall bias analysis (based on available data)
        overall_row_bias = np.mean(results_df['row_bias'])
        overall_col_bias = np.mean(results_df['col_bias'])
        overall_recovery = np.mean(results_df['recovery_ratio'])
        recovery_std = np.std(results_df['recovery_ratio'])
        
        print(f"Overall patterns (from {len(all_results)} simulations):")
        print(f"  Average row bias: {overall_row_bias:.4f}")
        print(f"  Average column bias: {overall_col_bias:.4f}")
        print(f"  Average recovery ratio: {overall_recovery:.3f} ± {recovery_std:.3f}")
        print()
        
        # Only create visualization if we have reasonable amount of data
        if len(all_results) >= 3:
            print("Creating reliability visualization...")
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            title = f'Variance Estimate Reliability Study ({len(all_results)} simulations)'
            if interrupted:
                title += ' - PARTIAL RESULTS'
            fig.suptitle(title, fontsize=16)
            
            # Plot 1: Recovery ratio by scenario
            ax = axes[0, 0]
            if len(scenarios_completed) > 1:
                results_df.boxplot(column='recovery_ratio', by='scenario', ax=ax)
            else:
                ax.hist(results_df['recovery_ratio'], bins=10, alpha=0.7)
                ax.set_xlabel('Recovery Ratio')
                ax.set_ylabel('Count')
            ax.set_title('Total Variance Recovery')
            ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
            
            # Plot 2: Row variance bias
            ax = axes[0, 1] 
            if len(scenarios_completed) > 1:
                results_df.boxplot(column='row_bias', by='scenario', ax=ax)
            else:
                ax.hist(results_df['row_bias'], bins=10, alpha=0.7)
                ax.set_xlabel('Row Bias')
                ax.set_ylabel('Count')
            ax.set_title('Row Variance Bias')
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Bias')
            
            # Plot 3: Column variance bias
            ax = axes[1, 0]
            if len(scenarios_completed) > 1:
                results_df.boxplot(column='col_bias', by='scenario', ax=ax)
            else:
                ax.hist(results_df['col_bias'], bins=10, alpha=0.7)
                ax.set_xlabel('Column Bias')
                ax.set_ylabel('Count')
            ax.set_title('Column Variance Bias') 
            ax.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Bias')
            
            # Plot 4: Scatter plot of true vs estimated
            ax = axes[1, 1]
            colors = plt.cm.Set1(np.linspace(0, 1, len(scenarios_completed)))
            for i, scenario in enumerate(scenarios_completed):
                scenario_data = results_df[results_df['scenario'] == scenario]
                ax.scatter(scenario_data['sigma_a_true'], scenario_data['sigma_a_est'], 
                          alpha=0.6, label=f'{scenario} (row)', marker='o', color=colors[i])
                ax.scatter(scenario_data['sigma_b_true'], scenario_data['sigma_b_est'],
                          alpha=0.6, label=f'{scenario} (col)', marker='s', color=colors[i])
            
            # Perfect agreement line
            all_true = np.concatenate([results_df['sigma_a_true'], results_df['sigma_b_true']])
            all_est = np.concatenate([results_df['sigma_a_est'], results_df['sigma_b_est']])
            min_val = min(np.min(all_true), np.min(all_est))
            max_val = max(np.max(all_true), np.max(all_est))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, label='Perfect')
            ax.set_xlabel('True Variance')
            ax.set_ylabel('Estimated Variance')
            ax.set_title('True vs Estimated Variance')
            if len(scenarios_completed) <= 3:  # Only show legend if not too crowded
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            plt.tight_layout()
            
            # Save plot
            plot_path = 'results/variance_reliability_analysis.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Saved visualization: {plot_path}")
            
            plt.show()
        else:
            print("⚠️  Too few results for meaningful visualization (need ≥3)")
        
        # Final conclusions based on available data
        print(f"\nKEY FINDINGS (from {len(all_results)} simulations):")
        print("=" * 30)
        
        confidence_level = "HIGH" if len(all_results) >= 15 else "MODERATE" if len(all_results) >= 5 else "LOW"
        print(f"Confidence level: {confidence_level} (based on {len(all_results)} samples)")
        print()
        
        if overall_recovery < 0.8:
            print("⚠️  SEVERE UNDERESTIMATION: Univariate models severely underestimate total variance")
        elif overall_recovery < 0.9:
            print("⚠️  MODERATE UNDERESTIMATION: Univariate models moderately underestimate total variance")
        elif overall_recovery > 1.1:
            print("⚠️  OVERESTIMATION: Univariate models overestimate total variance")
        else:
            print("✅ REASONABLE RECOVERY: Univariate models reasonably estimate total variance")
        
        print(f"   Recovery ratio: {overall_recovery:.3f} ± {recovery_std:.3f}")
        print(f"   Row bias: {overall_row_bias:.4f}")  
        print(f"   Column bias: {overall_col_bias:.4f}")
        print()
        
        if abs(overall_row_bias) > 0.05 or abs(overall_col_bias) > 0.05:
            print("⚠️  SYSTEMATIC BIAS DETECTED:")
            print(f"   Individual variance components show substantial bias")
            print("   Bias correction methods may be needed")
        else:
            print("✅ MINIMAL SYSTEMATIC BIAS:")
            print("   Individual variance estimates appear reasonably unbiased")
        
        if interrupted:
            print(f"\n💡 INTERRUPTED STUDY - PARTIAL RESULTS")
            print(f"   Consider rerunning with smaller scale or using these preliminary findings")
        
        return results_df
        
    else:
        print("❌ No successful simulations completed.")
        if interrupted:
            print("💡 Study was interrupted before any simulations completed")
        print("Consider:")
        print("  - Reducing data size (n_rows, n_cols)")
        print("  - Reducing quad_points for faster integration") 
        print("  - Using different optimization settings")
        print("  - Testing with simpler scenarios first")
        return None

if __name__ == "__main__":
    print("🚀 Starting variance estimate reliability study...")
    print("💡 Press Ctrl-C anytime to interrupt and analyze partial results")
    print()
    results = variance_estimate_reliability_study()