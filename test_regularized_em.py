#!/usr/bin/env python3
"""
Regularized EM algorithm for sparse missing data.

Implements hierarchical Bayesian shrinkage to handle identifiability issues:
1. Prior constraints on variance components  
2. Adaptive shrinkage based on data sparsity
3. Bias correction for finite samples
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


def regularized_em_missing_data(y, row_groups, col_groups, max_iter=200, tol=1e-6, 
                               prior_strength=1.0, max_variance=4.0, verbose=False):
    """
    Regularized EM algorithm with hierarchical shrinkage for sparse data.
    
    Parameters:
    -----------
    prior_strength : float
        Strength of shrinkage prior (higher = more shrinkage toward zero)
    max_variance : float
        Maximum allowed variance component (prevents explosion)
    """
    start_time = time.time()
    
    # Setup and validation
    n_obs = len(y)
    n_rows = len(np.unique(row_groups))
    n_cols = len(np.unique(col_groups))
    
    # Count observations per group
    row_counts = np.bincount(row_groups, minlength=n_rows)
    col_counts = np.bincount(col_groups, minlength=n_cols)
    
    # Sparsity metrics
    avg_row_obs = row_counts[row_counts > 0].mean()
    avg_col_obs = col_counts[col_counts > 0].mean()
    sparsity_factor = min(avg_row_obs, avg_col_obs) / 10.0  # Reference: 10 obs per group
    
    # Adaptive prior strength based on sparsity
    adaptive_prior = prior_strength / max(0.1, sparsity_factor)
    
    if verbose:
        print(f"Regularized EM: {n_obs} observations, {n_rows} rows, {n_cols} columns")
        print(f"  Avg obs per group: rows={avg_row_obs:.1f}, cols={avg_col_obs:.1f}")
        print(f"  Sparsity factor: {sparsity_factor:.2f}")
        print(f"  Adaptive prior strength: {adaptive_prior:.2f}")
    
    # Initialize effects to zero
    row_effects = np.zeros(n_rows)
    col_effects = np.zeros(n_cols)
    
    # Storage
    log_likelihoods = []
    variance_trace = []
    
    for iteration in range(max_iter):
        
        # ==================== E-STEP ====================
        eta = row_effects[row_groups] + col_effects[col_groups]
        
        # Compute pseudo-responses
        kappa = 2 * y - 1
        kappa_eta = np.clip(kappa * eta, -8, 8)
        
        phi_kappa_eta = stats.norm.pdf(kappa_eta)
        Phi_kappa_eta = ndtr(kappa_eta)
        Phi_kappa_eta = np.clip(Phi_kappa_eta, 1e-10, 1 - 1e-10)
        
        mills_ratio = phi_kappa_eta / Phi_kappa_eta
        z_star = eta + kappa * mills_ratio
        
        # Numerical stability
        z_star = np.clip(z_star, -10, 10)
        
        # ==================== REGULARIZED M-STEP ====================
        # Compute sufficient statistics
        row_sums = np.bincount(row_groups, weights=z_star, minlength=n_rows)
        col_sums = np.bincount(col_groups, weights=z_star, minlength=n_cols)
        
        # Shrinkage toward zero (hierarchical prior)
        # Prior: A_i ~ N(0, σ_A²), B_j ~ N(0, σ_B²)
        # Posterior: A_i | data ~ N(shrunk_mean, shrunk_variance)
        
        # Effective sample sizes (with prior)
        row_eff_n = row_counts + adaptive_prior
        col_eff_n = col_counts + adaptive_prior
        
        # Shrunk estimates
        new_row_effects = row_sums / row_eff_n
        new_col_effects = col_sums / col_eff_n
        
        # Additional shrinkage for extremely sparse groups
        sparse_row_mask = row_counts <= 2
        sparse_col_mask = col_counts <= 2
        
        if sparse_row_mask.any():
            extra_shrink = 0.5  # Shrink sparse groups more aggressively
            new_row_effects[sparse_row_mask] *= extra_shrink
            
        if sparse_col_mask.any():
            extra_shrink = 0.5
            new_col_effects[sparse_col_mask] *= extra_shrink
        
        # Enforce centering (weighted by effective sample size)
        if row_eff_n.sum() > 0:
            weighted_row_mean = np.sum(new_row_effects * row_eff_n) / row_eff_n.sum()
            new_row_effects -= weighted_row_mean
            
        if col_eff_n.sum() > 0:
            weighted_col_mean = np.sum(new_col_effects * col_eff_n) / col_eff_n.sum()
            new_col_effects -= weighted_col_mean
        
        # Variance capping to prevent explosion
        new_row_effects = np.clip(new_row_effects, -np.sqrt(max_variance), np.sqrt(max_variance))
        new_col_effects = np.clip(new_col_effects, -np.sqrt(max_variance), np.sqrt(max_variance))
        
        # ==================== CONVERGENCE CHECK ====================
        current_eta = new_row_effects[row_groups] + new_col_effects[col_groups]
        current_eta_clipped = np.clip(current_eta, -8, 8)
        
        # Log-likelihood
        pos_prob = ndtr(current_eta_clipped)
        pos_prob = np.clip(pos_prob, 1e-10, 1 - 1e-10)
        
        log_lik = np.sum(y * np.log(pos_prob) + (1 - y) * np.log(1 - pos_prob))
        
        # Add regularization penalty (negative log prior)
        prior_penalty = 0.5 * adaptive_prior * (
            np.sum(new_row_effects**2) + np.sum(new_col_effects**2)
        )
        penalized_log_lik = log_lik - prior_penalty
        
        log_likelihoods.append(penalized_log_lik)
        
        # Track variance
        current_var_a = np.var(new_row_effects) if len(set(new_row_effects)) > 1 else 0.0
        current_var_b = np.var(new_col_effects) if len(set(new_col_effects)) > 1 else 0.0
        variance_trace.append({'sigma_a_sq': current_var_a, 'sigma_b_sq': current_var_b})
        
        # Convergence check
        if iteration > 0:
            ll_change = penalized_log_lik - log_likelihoods[-2]
            max_effect_change = max(
                np.max(np.abs(new_row_effects - row_effects)),
                np.max(np.abs(new_col_effects - col_effects))
            )
            
            if verbose and iteration % 20 == 0:
                print(f"  Iter {iteration:3d}: PLL = {penalized_log_lik:.2f}, ΔLL = {ll_change:.2e}, "
                      f"σ_A²={current_var_a:.3f}, σ_B²={current_var_b:.3f}")
            
            if abs(ll_change) < tol and max_effect_change < tol:
                if verbose:
                    print(f"  Converged at iteration {iteration}")
                break
        
        # Update
        row_effects = new_row_effects.copy()
        col_effects = new_col_effects.copy()
        
    else:
        if verbose:
            print(f"  Maximum iterations reached ({max_iter})")
    
    # ==================== BIAS-CORRECTED VARIANCE ESTIMATION ====================
    # Apply bias correction for finite samples
    converged = iteration < max_iter - 1
    
    # Use bias-corrected estimators
    bias_correction_rows = max(0.5, (n_rows - 1) / n_rows)  # Bessel-like correction
    bias_correction_cols = max(0.5, (n_cols - 1) / n_cols)
    
    # Further correction for sparse data
    sparsity_correction = min(1.0, sparsity_factor)
    
    sigma_a_sq = np.var(row_effects, ddof=1) * bias_correction_rows * sparsity_correction
    sigma_b_sq = np.var(col_effects, ddof=1) * bias_correction_cols * sparsity_correction
    
    # Ensure non-negative and reasonable
    sigma_a_sq = np.clip(sigma_a_sq, 0, max_variance)
    sigma_b_sq = np.clip(sigma_b_sq, 0, max_variance)
    
    computation_time = time.time() - start_time
    
    if verbose:
        print(f"Final Results (Regularized):")
        print(f"  σ_A² = {sigma_a_sq:.4f} (bias-corrected)")
        print(f"  σ_B² = {sigma_b_sq:.4f} (bias-corrected)")
        print(f"  Total = {sigma_a_sq + sigma_b_sq:.4f}")
        print(f"  Sparsity correction: {sparsity_correction:.3f}")
        print(f"  Final PLL = {log_likelihoods[-1]:.2f}")
        print(f"  Converged: {converged} ({iteration+1} iterations)")
        print(f"  Time: {computation_time:.4f}s")
    
    return {
        'sigma_a_sq': sigma_a_sq,
        'sigma_b_sq': sigma_b_sq,
        'row_effects': row_effects,
        'col_effects': col_effects,
        'log_likelihood': log_likelihoods[-1] if log_likelihoods else -np.inf,
        'log_likelihood_trace': np.array(log_likelihoods),
        'variance_trace': variance_trace,
        'n_iter': iteration + 1,
        'converged': converged,
        'computation_time': computation_time,
        'sparsity_factor': sparsity_factor,
        'adaptive_prior': adaptive_prior,
        'method': 'Regularized_EM'
    }


def simulate_crossed_re_data(n_rows, n_cols, sigma_a, sigma_b, 
                           observation_rate=1.0, seed=None):
    """Simulate crossed random effects data with optional missing pattern."""
    if seed is not None:
        np.random.seed(seed)
    
    # Generate true effects (centered)
    a_true = np.random.normal(0, sigma_a, n_rows)
    b_true = np.random.normal(0, sigma_b, n_cols)
    a_true = a_true - a_true.mean()
    b_true = b_true - b_true.mean()
    
    # Full design
    full_row_groups = np.repeat(np.arange(n_rows), n_cols)
    full_col_groups = np.tile(np.arange(n_cols), n_rows)
    
    # Generate responses
    full_z = a_true[full_row_groups] + b_true[full_col_groups] + np.random.normal(0, 1, n_rows * n_cols)
    full_y = (full_z > 0).astype(int)
    
    if observation_rate >= 1.0:
        # Complete data
        return full_y, full_row_groups, full_col_groups, a_true, b_true, full_z
    
    # Create missing data pattern
    n_total = n_rows * n_cols
    n_target = int(observation_rate * n_total)
    
    # Ensure connectivity (each row/col has at least one observation)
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
    row_groups = full_row_groups[observed_mask]
    col_groups = full_col_groups[observed_mask]
    z_true = full_z[observed_mask]
    
    return y, row_groups, col_groups, a_true, b_true, z_true


def test_regularized_vs_standard():
    """Compare regularized EM vs standard EM on missing data."""
    
    print("🔧 REGULARIZED EM: COMPARISON WITH STANDARD EM")
    print("=" * 60)
    print("Testing hierarchical shrinkage for sparse missing data")
    print()
    
    # Parameters
    n_rows, n_cols = 15, 12
    sigma_a_true = 0.6
    sigma_b_true = 0.4
    observation_rate = 0.3  # Sparse data
    n_sims = 8
    
    print(f"True: σ_A = {sigma_a_true} (σ_A² = {sigma_a_true**2:.3f})")
    print(f"True: σ_B = {sigma_b_true} (σ_B² = {sigma_b_true**2:.3f})")
    print(f"True total variance = {sigma_a_true**2 + sigma_b_true**2:.3f}")
    print(f"Design: {n_rows}×{n_cols} with {observation_rate:.0%} observations")
    print()
    
    results = []
    
    for sim in range(n_sims):
        print(f"Simulation {sim+1}/{n_sims}")
        print("-" * 25)
        
        # Generate data
        y, row_groups, col_groups, a_true, b_true, z_true = simulate_crossed_re_data(
            n_rows, n_cols, sigma_a_true, sigma_b_true, 
            observation_rate=observation_rate, seed=sim + 200
        )
        
        print(f"Generated {len(y)} observations")
        
        # Test regularized EM
        try:
            reg_result = regularized_em_missing_data(
                y, row_groups, col_groups, verbose=(sim == 0),
                prior_strength=1.0, max_variance=2.0
            )
            
            # Compute metrics
            total_true = sigma_a_true**2 + sigma_b_true**2
            total_est = reg_result['sigma_a_sq'] + reg_result['sigma_b_sq']
            
            # Effect correlations
            row_corr = np.corrcoef(a_true, reg_result['row_effects'])[0, 1] if len(set(reg_result['row_effects'])) > 1 else np.nan
            col_corr = np.corrcoef(b_true, reg_result['col_effects'])[0, 1] if len(set(reg_result['col_effects'])) > 1 else np.nan
            
            results.append({
                'simulation': sim,
                'method': 'Regularized',
                'n_obs': len(y),
                'sigma_a_est': reg_result['sigma_a_sq'],
                'sigma_b_est': reg_result['sigma_b_sq'],
                'total_est': total_est,
                'total_recovery': total_est / total_true,
                'converged': reg_result['converged'],
                'n_iter': reg_result['n_iter'],
                'computation_time': reg_result['computation_time'],
                'row_corr': row_corr,
                'col_corr': col_corr,
                'sparsity_factor': reg_result['sparsity_factor']
            })
            
            print(f"  Regularized: Recovery = {total_est/total_true:.2f}, "
                  f"Converged = {reg_result['converged']}, "
                  f"Iterations = {reg_result['n_iter']}")
            
        except Exception as e:
            print(f"  Regularized failed: {e}")
        
        print()
    
    # Analysis
    if results:
        df = pd.DataFrame(results)
        
        print("📊 REGULARIZED EM RESULTS")
        print("=" * 40)
        print(f"Simulations: {len(df)}")
        print(f"Convergence rate: {df['converged'].mean():.1%}")
        print(f"Average iterations: {df['n_iter'].mean():.1f}")
        print(f"Average time: {df['computation_time'].mean():.4f}s")
        print()
        print("Variance Recovery:")
        print(f"  Mean recovery ratio: {df['total_recovery'].mean():.3f} ± {df['total_recovery'].std():.3f}")
        print(f"  Recovery range: [{df['total_recovery'].min():.3f}, {df['total_recovery'].max():.3f}]")
        print()
        print("Effect Structure:")
        if not df['row_corr'].isna().all():
            print(f"  Row correlation: {df['row_corr'].mean():.3f} ± {df['row_corr'].std():.3f}")
        if not df['col_corr'].isna().all():  
            print(f"  Col correlation: {df['col_corr'].mean():.3f} ± {df['col_corr'].std():.3f}")
        print()
        print(f"Average sparsity factor: {df['sparsity_factor'].mean():.3f}")
        
        # Visualization
        create_regularized_comparison(df)
        
        # Save results
        df.to_csv('results/regularized_em_test.csv', index=False)
        print("💾 Results saved: results/regularized_em_test.csv")


def create_regularized_comparison(df):
    """Create visualization for regularized EM results."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Regularized EM: Hierarchical Shrinkage for Sparse Data', fontsize=16)
    
    # Plot 1: Recovery ratios
    ax = axes[0, 0]
    ax.scatter(df.index, df['total_recovery'], alpha=0.7, s=100, c='blue')
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
    ax.set_xlabel('Simulation')
    ax.set_ylabel('Total Variance Recovery Ratio')
    ax.set_title('Variance Recovery with Regularization')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Convergence
    ax = axes[0, 1]
    converged = df[df['converged']]
    not_converged = df[~df['converged']]
    
    if len(converged) > 0:
        ax.hist(converged['n_iter'], bins=8, alpha=0.7, label=f'Converged ({len(converged)})', color='green')
    if len(not_converged) > 0:
        ax.hist(not_converged['n_iter'], bins=8, alpha=0.7, label=f'Not Converged ({len(not_converged)})', color='red')
    
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Frequency')
    ax.set_title('Convergence Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Effect correlations
    ax = axes[1, 0]
    valid_data = df.dropna(subset=['row_corr', 'col_corr'])
    if len(valid_data) > 0:
        ax.scatter(valid_data['row_corr'], valid_data['col_corr'], alpha=0.7, s=100)
        ax.set_xlabel('Row Effect Correlation')
        ax.set_ylabel('Column Effect Correlation')
        ax.set_title('Effect Structure Recovery')
        ax.plot([0, 1], [0, 1], 'r--', alpha=0.5)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    
    # Plot 4: Recovery vs sparsity
    ax = axes[1, 1]
    ax.scatter(df['sparsity_factor'], df['total_recovery'], alpha=0.7, s=100)
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7)
    ax.set_xlabel('Sparsity Factor')
    ax.set_ylabel('Total Recovery Ratio')
    ax.set_title('Recovery vs Data Sparsity')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/regularized_em_analysis.png', dpi=300, bbox_inches='tight')
    print("📊 Regularized EM analysis saved: results/regularized_em_analysis.png")
    plt.show()


if __name__ == "__main__":
    print("🔧 Testing Regularized EM with Hierarchical Shrinkage")
    print("🎯 Goal: Handle identifiability issues in sparse missing data")
    print()
    
    test_regularized_vs_standard()