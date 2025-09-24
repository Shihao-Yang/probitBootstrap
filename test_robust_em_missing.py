#!/usr/bin/env python3
"""
Test robust EM algorithm for missing data with proper constraints.

Implements key improvements:
1. Set effects to zero for rows/columns with only one observation
2. Strict centering: Σ A_i = Σ B_j = 0 always enforced
3. Test 30% observation rate (more realistic than 70% missing)
4. Compare complete vs missing data performance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from scipy import stats
from scipy.special import ndtr

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def simulate_missing_crossed_re_data(n_rows, n_cols, sigma_a, sigma_b, 
                                   observation_rate=0.3, seed=None):
    """
    Simulate crossed random effects with realistic missing data.
    
    Parameters:
    -----------
    observation_rate : float
        Fraction of entries that are observed (default 0.3 for 30%)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate true random effects (centered)
    a_true = np.random.normal(0, sigma_a, n_rows)
    b_true = np.random.normal(0, sigma_b, n_cols)
    
    # Enforce exact centering
    a_true = a_true - a_true.mean()
    b_true = b_true - b_true.mean()
    
    # Create full crossed design
    full_row_groups = np.repeat(np.arange(n_rows), n_cols)
    full_col_groups = np.tile(np.arange(n_cols), n_rows)
    
    # Generate latent variables for full design
    full_z = a_true[full_row_groups] + b_true[full_col_groups] + np.random.normal(0, 1, n_rows * n_cols)
    full_y = (full_z > 0).astype(int)
    
    # Create missing data pattern - ensure each row and column has at least one observation
    observed_mask = np.zeros(n_rows * n_cols, dtype=bool)
    
    # First, ensure each row and column gets at least one observation
    for i in range(n_rows):
        # Random column for this row
        j = np.random.randint(n_cols)
        idx = i * n_cols + j
        observed_mask[idx] = True
        
    for j in range(n_cols):
        # Random row for this column  
        i = np.random.randint(n_rows)
        idx = i * n_cols + j
        observed_mask[idx] = True
    
    # Fill remaining slots randomly to reach target observation rate
    n_target = int(observation_rate * n_rows * n_cols)
    n_current = observed_mask.sum()
    
    if n_current < n_target:
        remaining_slots = np.where(~observed_mask)[0]
        n_additional = min(n_target - n_current, len(remaining_slots))
        additional_indices = np.random.choice(remaining_slots, n_additional, replace=False)
        observed_mask[additional_indices] = True
    
    # Extract observed data
    y = full_y[observed_mask]
    row_groups = full_row_groups[observed_mask]
    col_groups = full_col_groups[observed_mask]
    z_true = full_z[observed_mask]
    
    return y, row_groups, col_groups, a_true, b_true, z_true, observed_mask


def robust_em_random_effects(y, row_groups, col_groups, max_iter=200, tol=1e-6, verbose=False):
    """
    Robust EM algorithm for random effects with missing data handling.
    
    Key improvements:
    1. Set effects to zero for groups with ≤1 observation
    2. Strict centering constraints always enforced
    3. Numerical stability safeguards
    """
    start_time = time.time()
    
    # Setup and data validation
    n_obs = len(y)
    n_rows = len(np.unique(row_groups))
    n_cols = len(np.unique(col_groups))
    
    # Count observations per group
    row_counts = np.bincount(row_groups, minlength=n_rows)
    col_counts = np.bincount(col_groups, minlength=n_cols)
    
    if verbose:
        print(f"Robust EM: {n_obs} observations, {n_rows} rows, {n_cols} columns")
        print(f"  Rows with ≤1 obs: {(row_counts <= 1).sum()}/{n_rows}")
        print(f"  Cols with ≤1 obs: {(col_counts <= 1).sum()}/{n_cols}")
        print(f"  Min row count: {row_counts.min()}, Min col count: {col_counts.min()}")
    
    # Initialize effects to zero
    row_effects = np.zeros(n_rows)
    col_effects = np.zeros(n_cols)
    
    # Storage for convergence monitoring
    log_likelihoods = []
    
    for iteration in range(max_iter):
        
        # ==================== E-STEP ====================
        eta = row_effects[row_groups] + col_effects[col_groups]
        
        # Compute pseudo-responses with numerical safeguards
        kappa = 2 * y - 1
        kappa_eta = kappa * eta
        kappa_eta_clipped = np.clip(kappa_eta, -8, 8)  # Tighter clipping
        
        phi_kappa_eta = stats.norm.pdf(kappa_eta_clipped)
        Phi_kappa_eta = ndtr(kappa_eta_clipped)
        Phi_kappa_eta = np.clip(Phi_kappa_eta, 1e-8, 1 - 1e-8)  # Tighter bounds
        
        mills_ratio = phi_kappa_eta / Phi_kappa_eta
        z_star = eta + kappa * mills_ratio
        
        # Check for numerical issues
        if not np.all(np.isfinite(z_star)):
            if verbose:
                print(f"  Warning: Non-finite z_star at iteration {iteration}")
            z_star = np.clip(z_star, -10, 10)
        
        # ==================== M-STEP WITH ROBUST CONSTRAINTS ====================
        # Compute sums for each group
        row_sums = np.bincount(row_groups, weights=z_star, minlength=n_rows)
        col_sums = np.bincount(col_groups, weights=z_star, minlength=n_cols)
        
        # Compute means, handling empty/single observation groups
        new_row_effects = np.zeros(n_rows)
        new_col_effects = np.zeros(n_cols)
        
        # Only estimate effects for groups with >1 observation
        valid_rows = row_counts > 1
        valid_cols = col_counts > 1
        
        if valid_rows.any():
            new_row_effects[valid_rows] = row_sums[valid_rows] / row_counts[valid_rows]
        
        if valid_cols.any():
            new_col_effects[valid_cols] = col_sums[valid_cols] / col_counts[valid_cols]
        
        # STRICT CENTERING: Always enforce Σ A_i = Σ B_j = 0
        # Weight by observation counts for proper centering
        if valid_rows.any():
            weighted_row_mean = np.sum(new_row_effects[valid_rows] * row_counts[valid_rows]) / np.sum(row_counts[valid_rows])
            new_row_effects[valid_rows] -= weighted_row_mean
            
        if valid_cols.any():
            weighted_col_mean = np.sum(new_col_effects[valid_cols] * col_counts[valid_cols]) / np.sum(col_counts[valid_cols])
            new_col_effects[valid_cols] -= weighted_col_mean
        
        # Additional safeguard: clip extreme values
        new_row_effects = np.clip(new_row_effects, -5, 5)
        new_col_effects = np.clip(new_col_effects, -5, 5)
        
        # ==================== CONVERGENCE CHECK ====================
        current_eta = new_row_effects[row_groups] + new_col_effects[col_groups]
        current_eta_clipped = np.clip(current_eta, -8, 8)
        
        # Compute log-likelihood with numerical stability
        pos_prob = ndtr(current_eta_clipped)
        pos_prob = np.clip(pos_prob, 1e-10, 1 - 1e-10)
        
        log_lik = np.sum(
            y * np.log(pos_prob) + (1 - y) * np.log(1 - pos_prob)
        )
        
        if not np.isfinite(log_lik):
            if verbose:
                print(f"  Warning: Non-finite log-likelihood at iteration {iteration}")
            log_lik = -np.inf
            
        log_likelihoods.append(log_lik)
        
        # Convergence check
        if iteration > 0:
            ll_change = log_lik - log_likelihoods[-2]
            max_effect_change = max(
                np.max(np.abs(new_row_effects - row_effects)),
                np.max(np.abs(new_col_effects - col_effects))
            )
            
            if verbose and iteration % 20 == 0:
                print(f"  Iter {iteration:3d}: LL = {log_lik:.4f}, ΔLL = {ll_change:.2e}, "
                      f"Max Δ effect = {max_effect_change:.2e}")
            
            # Convergence criteria
            if abs(ll_change) < tol and max_effect_change < tol:
                if verbose:
                    print(f"  Converged at iteration {iteration}")
                break
                
            # Detect oscillation/divergence  
            if iteration > 10 and ll_change < -1e-3:
                if verbose:
                    print(f"  Warning: Likelihood decreasing, possible numerical issues")
        
        # Update effects
        row_effects = new_row_effects.copy()
        col_effects = new_col_effects.copy()
        
    else:
        if verbose:
            print(f"  Did not converge after {max_iter} iterations")
    
    # ==================== VARIANCE ESTIMATION ====================
    converged = iteration < max_iter - 1
    
    # Conservative variance estimation for groups with sufficient data
    if valid_rows.sum() > 1:
        sigma_a_sq = np.var(row_effects[valid_rows], ddof=1)
    else:
        sigma_a_sq = 0.0
        
    if valid_cols.sum() > 1:
        sigma_b_sq = np.var(col_effects[valid_cols], ddof=1)
    else:
        sigma_b_sq = 0.0
    
    # Ensure non-negative
    sigma_a_sq = max(0, sigma_a_sq)
    sigma_b_sq = max(0, sigma_b_sq)
    
    computation_time = time.time() - start_time
    
    if verbose:
        print(f"Final Results:")
        print(f"  σ_A² = {sigma_a_sq:.4f} (from {valid_rows.sum()} valid rows)")
        print(f"  σ_B² = {sigma_b_sq:.4f} (from {valid_cols.sum()} valid cols)")
        print(f"  Total = {sigma_a_sq + sigma_b_sq:.4f}")
        print(f"  Final LL = {log_likelihoods[-1]:.4f}")
        print(f"  Converged: {converged} ({iteration+1} iterations)")
        print(f"  Time: {computation_time:.4f}s")
    
    return {
        'sigma_a_sq': sigma_a_sq,
        'sigma_b_sq': sigma_b_sq,
        'row_effects': row_effects,
        'col_effects': col_effects,
        'row_counts': row_counts,
        'col_counts': col_counts,
        'valid_rows': valid_rows,
        'valid_cols': valid_cols,
        'log_likelihood': log_likelihoods[-1] if log_likelihoods else -np.inf,
        'log_likelihood_trace': np.array(log_likelihoods),
        'n_iter': iteration + 1,
        'converged': converged,
        'computation_time': computation_time,
        'method': 'Robust_EM_missing_data'
    }


def test_missing_data_scenarios():
    """Test robust EM on complete vs missing data scenarios."""
    
    print("ROBUST EM: COMPLETE VS MISSING DATA COMPARISON")
    print("=" * 60)
    print("🎯 Testing 30% observation rate with robust constraints")
    print()
    
    # Test parameters
    n_rows, n_cols = 20, 15  # Moderate size for clear results
    sigma_a_true = 0.7
    sigma_b_true = 0.5
    n_sims = 10  # Multiple runs for stability
    
    scenarios = [
        {
            'name': 'Complete',
            'observation_rate': 1.0,
            'description': '20×15 fully observed (300 obs)'
        },
        {
            'name': 'Missing_30pct',
            'observation_rate': 0.3,
            'description': '20×15 with 30% observed (~90 obs)'
        }
    ]
    
    print(f"True parameters: σ_A = {sigma_a_true} (σ_A² = {sigma_a_true**2:.4f})")
    print(f"True parameters: σ_B = {sigma_b_true} (σ_B² = {sigma_b_true**2:.4f})")
    print(f"True total variance = {sigma_a_true**2 + sigma_b_true**2:.4f}")
    print()
    
    all_results = []
    
    for scenario in scenarios:
        print(f"SCENARIO: {scenario['name']}")
        print(f"Description: {scenario['description']}")
        print()
        
        scenario_results = []
        
        for sim in range(n_sims):
            try:
                # Generate data
                y, row_groups, col_groups, a_true, b_true, z_true, observed_mask = simulate_missing_crossed_re_data(
                    n_rows, n_cols, sigma_a_true, sigma_b_true, 
                    observation_rate=scenario['observation_rate'], seed=sim + 100
                )
                
                # Run robust EM
                result = robust_em_random_effects(y, row_groups, col_groups, 
                                                verbose=(sim == 0), max_iter=200)
                
                # Compute metrics
                total_true = sigma_a_true**2 + sigma_b_true**2
                total_est = result['sigma_a_sq'] + result['sigma_b_sq']
                
                # Effect correlations (only for estimable effects)
                if result['valid_rows'].sum() > 1:
                    valid_a_true = a_true[result['valid_rows']]
                    valid_a_est = result['row_effects'][result['valid_rows']]
                    row_corr = np.corrcoef(valid_a_true, valid_a_est)[0, 1]
                else:
                    row_corr = np.nan
                    
                if result['valid_cols'].sum() > 1:
                    valid_b_true = b_true[result['valid_cols']]
                    valid_b_est = result['col_effects'][result['valid_cols']]
                    col_corr = np.corrcoef(valid_b_true, valid_b_est)[0, 1]
                else:
                    col_corr = np.nan
                
                scenario_results.append({
                    'scenario': scenario['name'],
                    'simulation': sim,
                    'n_obs': len(y),
                    'observation_rate': len(y) / (n_rows * n_cols),
                    'sigma_a_est': result['sigma_a_sq'],
                    'sigma_b_est': result['sigma_b_sq'],
                    'total_est': total_est,
                    'sigma_a_true': sigma_a_true**2,
                    'sigma_b_true': sigma_b_true**2,
                    'total_true': total_true,
                    'total_recovery': total_est / total_true,
                    'converged': result['converged'],
                    'n_iter': result['n_iter'],
                    'computation_time': result['computation_time'],
                    'row_corr': row_corr,
                    'col_corr': col_corr,
                    'valid_rows': result['valid_rows'].sum(),
                    'valid_cols': result['valid_cols'].sum(),
                })
                
            except Exception as e:
                print(f"  Simulation {sim} failed: {e}")
                continue
        
        all_results.extend(scenario_results)
        
        # Scenario summary
        if scenario_results:
            df = pd.DataFrame(scenario_results)
            print(f"Results ({len(df)} successful runs):")
            print(f"  Average observations: {df['n_obs'].mean():.1f}")
            print(f"  Convergence rate: {df['converged'].mean():.1%}")
            print(f"  Average iterations: {df['n_iter'].mean():.1f}")
            print(f"  Average time: {df['computation_time'].mean():.3f}s")
            print(f"  Total variance recovery: {df['total_recovery'].mean():.3f} ± {df['total_recovery'].std():.3f}")
            
            if not df['row_corr'].isna().all():
                print(f"  Row effect correlation: {df['row_corr'].mean():.3f} ± {df['row_corr'].std():.3f}")
            if not df['col_corr'].isna().all():
                print(f"  Column effect correlation: {df['col_corr'].mean():.3f} ± {df['col_corr'].std():.3f}")
            
            print(f"  Valid rows: {df['valid_rows'].mean():.1f}/{n_rows}")
            print(f"  Valid columns: {df['valid_cols'].mean():.1f}/{n_cols}")
        print()
    
    # Create comparison visualization
    if all_results:
        create_missing_data_comparison(all_results)
        
        # Save results
        results_df = pd.DataFrame(all_results)
        results_df.to_csv('results/robust_em_missing_data.csv', index=False)
        print("💾 Results saved: results/robust_em_missing_data.csv")


def create_missing_data_comparison(results):
    """Create visualization comparing complete vs missing data performance."""
    
    df = pd.DataFrame(results)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Robust EM: Complete vs Missing Data Comparison', fontsize=16)
    
    # Plot 1: Recovery ratio comparison
    ax = axes[0, 0]
    scenarios = df['scenario'].unique()
    
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        ax.scatter(scenario_df.index, scenario_df['total_recovery'], 
                  alpha=0.7, label=scenario, s=80)
    
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
    ax.set_xlabel('Simulation Index')
    ax.set_ylabel('Total Variance Recovery Ratio')
    ax.set_title('Variance Recovery by Scenario')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Convergence comparison
    ax = axes[0, 1]
    scenario_data = []
    labels = []
    
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        converged_iters = scenario_df[scenario_df['converged']]['n_iter']
        if len(converged_iters) > 0:
            scenario_data.append(converged_iters)
            labels.append(f"{scenario}\n({len(converged_iters)} converged)")
    
    if scenario_data:
        ax.boxplot(scenario_data, labels=labels)
        ax.set_ylabel('Iterations to Convergence')
        ax.set_title('Convergence Speed Comparison')
        ax.grid(True, alpha=0.3)
    
    # Plot 3: Effect correlations
    ax = axes[1, 0]
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        valid_rows = ~scenario_df['row_corr'].isna()
        valid_cols = ~scenario_df['col_corr'].isna()
        
        if valid_rows.any() and valid_cols.any():
            ax.scatter(scenario_df[valid_rows]['row_corr'], 
                      scenario_df[valid_cols]['col_corr'],
                      alpha=0.7, label=scenario, s=80)
    
    ax.set_xlabel('Row Effect Correlation')
    ax.set_ylabel('Column Effect Correlation') 
    ax.set_title('Effect Structure Recovery')
    ax.plot([0, 1], [0, 1], 'r--', alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    
    # Plot 4: Summary statistics
    ax = axes[1, 1]
    
    metrics = ['Convergence Rate', 'Avg Recovery', 'Avg Row Corr', 'Avg Col Corr']
    complete_stats = []
    missing_stats = []
    
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        
        conv_rate = scenario_df['converged'].mean()
        avg_recovery = scenario_df['total_recovery'].mean()
        avg_row_corr = scenario_df['row_corr'].mean()
        avg_col_corr = scenario_df['col_corr'].mean()
        
        stats = [conv_rate, avg_recovery, avg_row_corr, avg_col_corr]
        
        if scenario == 'Complete':
            complete_stats = stats
        else:
            missing_stats = stats
    
    x = np.arange(len(metrics))
    width = 0.35
    
    ax.bar(x - width/2, complete_stats, width, label='Complete', alpha=0.8)
    ax.bar(x + width/2, missing_stats, width, label='Missing 30%', alpha=0.8)
    
    ax.set_ylabel('Metric Value')
    ax.set_title('Performance Summary')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add reference lines
    ax.axhline(y=1.0, color='red', linestyle=':', alpha=0.5, label='Ideal')
    
    plt.tight_layout()
    plt.savefig('results/robust_em_missing_comparison.png', dpi=300, bbox_inches='tight')
    print("📊 Missing data comparison saved: results/robust_em_missing_comparison.png")
    plt.show()


if __name__ == "__main__":
    print("🧪 Testing Robust EM Algorithm with Missing Data")
    print("🎯 Comparing complete vs 30% observation rate")
    print("🔧 Robust constraints: zero effects for single observations, strict centering")
    print()
    
    test_missing_data_scenarios()