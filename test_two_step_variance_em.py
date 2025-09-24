#!/usr/bin/env python3
"""
Two-step approach for variance estimation in probit with crossed random effects.

STEP 1: Estimate fixed effects γ using marginal probit (ignoring random effects)
STEP 2: Estimate variance components σ_A², σ_B² using regularized EM with fixed γ

This follows the correct statistical procedure where:
1. γ_marginal ≈ β / √(1 + σ_A² + σ_B²) (biased but consistent)
2. Use γ_marginal as known and focus EM on estimating random effect variances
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

from probit_models import MarginalProbit


def simulate_crossed_re_data_with_covariates(n_rows, n_cols, sigma_a, sigma_b, beta_true, 
                                           observation_rate=1.0, seed=None):
    """
    Simulate crossed random effects with covariates.
    
    Model: Z_ij = X_ij * β + A_i + B_j + ε_ij
    Marginal: E[Y_ij] = Φ(X_ij * γ) where γ = β / √(1 + σ_A² + σ_B²)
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
    
    # Compute true marginal coefficient
    total_var = 1 + sigma_a**2 + sigma_b**2  # 1 + σ_A² + σ_B²
    gamma_true = beta_true / np.sqrt(total_var)
    
    if observation_rate >= 1.0:
        # Complete data
        return (full_y, X_full, full_row_groups, full_col_groups, 
                a_true, b_true, beta_true, gamma_true, full_z)
    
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
    
    return y, X, row_groups, col_groups, a_true, b_true, beta_true, gamma_true, z_true


def regularized_em_variance_only(y, X, row_groups, col_groups, gamma_fixed, 
                                max_iter=200, tol=1e-6, prior_strength=1.0, 
                                max_variance=4.0, verbose=False):
    """
    Regularized EM for variance estimation with FIXED γ from marginal probit.
    
    Model: Z_ij = X_ij * γ + A_i + B_j + ε_ij
    Goal: Estimate σ_A², σ_B² assuming γ is known/fixed
    """
    start_time = time.time()
    
    # Setup
    n_obs = len(y)
    n_rows = len(np.unique(row_groups))
    n_cols = len(np.unique(col_groups))
    
    # Count observations per group
    row_counts = np.bincount(row_groups, minlength=n_rows)
    col_counts = np.bincount(col_groups, minlength=n_cols)
    
    # Sparsity metrics
    avg_row_obs = row_counts[row_counts > 0].mean()
    avg_col_obs = col_counts[col_counts > 0].mean()
    sparsity_factor = min(avg_row_obs, avg_col_obs) / 10.0
    
    # Adaptive prior strength
    adaptive_prior = prior_strength / max(0.1, sparsity_factor)
    
    if verbose:
        print(f"Variance-only Regularized EM:")
        print(f"  {n_obs} observations, {n_rows} rows, {n_cols} columns")
        print(f"  Fixed γ = {gamma_fixed}")
        print(f"  Sparsity factor: {sparsity_factor:.2f}")
        print(f"  Adaptive prior: {adaptive_prior:.2f}")
    
    # Initialize random effects to zero
    row_effects = np.zeros(n_rows)
    col_effects = np.zeros(n_cols)
    
    # Storage
    log_likelihoods = []
    variance_trace = []
    
    for iteration in range(max_iter):
        
        # ==================== E-STEP ====================
        # Linear predictor with FIXED γ
        linear_pred = X @ gamma_fixed
        random_pred = row_effects[row_groups] + col_effects[col_groups]
        eta = linear_pred + random_pred
        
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
        
        # ==================== M-STEP (RANDOM EFFECTS ONLY) ====================
        # Residuals after removing FIXED linear predictor
        z_residual = z_star - linear_pred
        
        # Compute sufficient statistics
        row_sums = np.bincount(row_groups, weights=z_residual, minlength=n_rows)
        col_sums = np.bincount(col_groups, weights=z_residual, minlength=n_cols)
        
        # Effective sample sizes with prior
        row_eff_n = row_counts + adaptive_prior
        col_eff_n = col_counts + adaptive_prior
        
        # Shrunk estimates
        new_row_effects = row_sums / row_eff_n
        new_col_effects = col_sums / col_eff_n
        
        # Additional shrinkage for sparse groups
        sparse_row_mask = row_counts <= 2
        sparse_col_mask = col_counts <= 2
        
        if sparse_row_mask.any():
            new_row_effects[sparse_row_mask] *= 0.5
            
        if sparse_col_mask.any():
            new_col_effects[sparse_col_mask] *= 0.5
        
        # Enforce centering
        if row_eff_n.sum() > 0:
            weighted_row_mean = np.sum(new_row_effects * row_eff_n) / row_eff_n.sum()
            new_row_effects -= weighted_row_mean
            
        if col_eff_n.sum() > 0:
            weighted_col_mean = np.sum(new_col_effects * col_eff_n) / col_eff_n.sum()
            new_col_effects -= weighted_col_mean
        
        # Variance capping
        new_row_effects = np.clip(new_row_effects, -np.sqrt(max_variance), np.sqrt(max_variance))
        new_col_effects = np.clip(new_col_effects, -np.sqrt(max_variance), np.sqrt(max_variance))
        
        # ==================== CONVERGENCE CHECK ====================
        current_eta = linear_pred + new_row_effects[row_groups] + new_col_effects[col_groups]
        current_eta_clipped = np.clip(current_eta, -8, 8)
        
        # Log-likelihood
        pos_prob = ndtr(current_eta_clipped)
        pos_prob = np.clip(pos_prob, 1e-10, 1 - 1e-10)
        
        log_lik = np.sum(y * np.log(pos_prob) + (1 - y) * np.log(1 - pos_prob))
        
        # Add regularization penalty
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
                      f"Max Δ = {max_effect_change:.2e}")
                print(f"    σ_A²={current_var_a:.3f}, σ_B²={current_var_b:.3f}")
            
            if abs(ll_change) < tol and max_effect_change < tol:
                if verbose:
                    print(f"  Converged at iteration {iteration}")
                break
        
        # Update effects
        row_effects = new_row_effects.copy()
        col_effects = new_col_effects.copy()
        
    else:
        if verbose:
            print(f"  Maximum iterations reached ({max_iter})")
    
    # ==================== FINAL VARIANCE ESTIMATES ====================
    converged = iteration < max_iter - 1
    
    # Bias-corrected variance estimation
    bias_correction_rows = max(0.5, (n_rows - 1) / n_rows)
    bias_correction_cols = max(0.5, (n_cols - 1) / n_cols)
    sparsity_correction = min(1.0, sparsity_factor)
    
    sigma_a_sq = np.var(row_effects, ddof=1) * bias_correction_rows * sparsity_correction
    sigma_b_sq = np.var(col_effects, ddof=1) * bias_correction_cols * sparsity_correction
    
    # Ensure non-negative and reasonable
    sigma_a_sq = np.clip(sigma_a_sq, 0, max_variance)
    sigma_b_sq = np.clip(sigma_b_sq, 0, max_variance)
    
    computation_time = time.time() - start_time
    
    if verbose:
        print(f"Final Results (Variance-Only EM):")
        print(f"  σ_A² = {sigma_a_sq:.4f} (bias-corrected)")
        print(f"  σ_B² = {sigma_b_sq:.4f} (bias-corrected)")
        print(f"  Total variance = {sigma_a_sq + sigma_b_sq:.4f}")
        print(f"  Final PLL = {log_likelihoods[-1]:.2f}")
        print(f"  Converged: {converged} ({iteration+1} iterations)")
        print(f"  Time: {computation_time:.4f}s")
    
    return {
        'sigma_a_sq': sigma_a_sq,
        'sigma_b_sq': sigma_b_sq,
        'row_effects': row_effects,
        'col_effects': col_effects,
        'gamma_used': gamma_fixed,
        'log_likelihood': log_likelihoods[-1] if log_likelihoods else -np.inf,
        'log_likelihood_trace': np.array(log_likelihoods),
        'variance_trace': variance_trace,
        'n_iter': iteration + 1,
        'converged': converged,
        'computation_time': computation_time,
        'sparsity_factor': sparsity_factor,
        'adaptive_prior': adaptive_prior,
        'method': 'Two_Step_Variance_EM'
    }


def test_two_step_approach():
    """Test the two-step approach: marginal probit → variance EM."""
    
    print("🎯 TWO-STEP APPROACH: MARGINAL PROBIT + VARIANCE EM")
    print("=" * 60)
    print("Step 1: Estimate γ using marginal probit (ignoring random effects)")
    print("Step 2: Estimate σ_A², σ_B² using regularized EM with fixed γ")
    print()
    
    # Test parameters
    n_rows, n_cols = 15, 12
    sigma_a_true = 0.6
    sigma_b_true = 0.4
    beta_true = np.array([0.3, 0.5, -0.4])  # intercept, continuous, binary
    n_sims = 10
    
    scenarios = [
        {'name': 'Complete', 'obs_rate': 1.0},
        {'name': 'Missing_40pct', 'obs_rate': 0.4},
        {'name': 'Missing_20pct', 'obs_rate': 0.2}
    ]
    
    # Compute theoretical values
    total_var_true = 1 + sigma_a_true**2 + sigma_b_true**2
    gamma_true = beta_true / np.sqrt(total_var_true)
    
    print(f"TRUE PARAMETERS:")
    print(f"  β = {beta_true}")
    print(f"  σ_A = {sigma_a_true} (σ_A² = {sigma_a_true**2:.4f})")
    print(f"  σ_B = {sigma_b_true} (σ_B² = {sigma_b_true**2:.4f})")
    print(f"  Total variance (1 + σ_A² + σ_B²) = {total_var_true:.4f}")
    print(f"  True marginal γ = {gamma_true}")
    print()
    
    all_results = []
    
    for scenario in scenarios:
        print(f"SCENARIO: {scenario['name']} ({scenario['obs_rate']:.0%} observed)")
        print("-" * 50)
        
        scenario_results = []
        
        for sim in range(n_sims):
            try:
                # Generate data
                y, X, row_groups, col_groups, a_true, b_true, beta_true_sim, gamma_true_sim, z_true = simulate_crossed_re_data_with_covariates(
                    n_rows, n_cols, sigma_a_true, sigma_b_true, beta_true,
                    observation_rate=scenario['obs_rate'], seed=sim + 400
                )
                
                # STEP 1: Marginal probit
                marginal_model = MarginalProbit()
                marginal_model.fit(X, y)
                gamma_est = marginal_model.gamma
                
                # STEP 2: Variance EM with fixed γ
                result = regularized_em_variance_only(
                    y, X, row_groups, col_groups, gamma_est,
                    verbose=(sim == 0), max_iter=200,
                    prior_strength=1.0, max_variance=3.0
                )
                
                # Compute metrics
                gamma_error = np.linalg.norm(gamma_est - gamma_true)
                total_var_est = result['sigma_a_sq'] + result['sigma_b_sq']
                total_var_recovery = total_var_est / (sigma_a_true**2 + sigma_b_true**2)
                
                # Effect correlations
                row_corr = np.corrcoef(a_true, result['row_effects'])[0, 1] if len(set(result['row_effects'])) > 1 else np.nan
                col_corr = np.corrcoef(b_true, result['col_effects'])[0, 1] if len(set(result['col_effects'])) > 1 else np.nan
                
                scenario_results.append({
                    'scenario': scenario['name'],
                    'simulation': sim,
                    'obs_rate': scenario['obs_rate'],
                    'n_obs': len(y),
                    'gamma_est': gamma_est.copy(),
                    'gamma_error': gamma_error,
                    'sigma_a_est': result['sigma_a_sq'],
                    'sigma_b_est': result['sigma_b_sq'],
                    'total_var_est': total_var_est,
                    'total_var_recovery': total_var_recovery,
                    'converged': result['converged'],
                    'n_iter': result['n_iter'],
                    'computation_time': result['computation_time'],
                    'row_corr': row_corr,
                    'col_corr': col_corr,
                    'sparsity_factor': result['sparsity_factor']
                })
                
                if sim == 0:  # Show details for first simulation
                    print(f"  Example (sim 0): {len(y)} observations")
                    print(f"    STEP 1 - Marginal Probit:")
                    print(f"      γ estimated: {gamma_est}")
                    print(f"      γ true:      {gamma_true}")
                    print(f"      γ error:     {gamma_error:.4f}")
                    print(f"    STEP 2 - Variance EM:")
                    print(f"      σ_A² est: {result['sigma_a_sq']:.4f} (true: {sigma_a_true**2:.4f})")
                    print(f"      σ_B² est: {result['sigma_b_sq']:.4f} (true: {sigma_b_true**2:.4f})")
                    print(f"      Recovery: {total_var_recovery:.3f}")
                    print(f"      Converged: {result['converged']} ({result['n_iter']} iter)")
                
            except Exception as e:
                print(f"  Simulation {sim} failed: {e}")
                continue
        
        all_results.extend(scenario_results)
        
        # Scenario summary
        if scenario_results:
            df = pd.DataFrame(scenario_results)
            print(f"\nResults ({len(df)} successful runs):")
            print(f"  Avg observations: {df['n_obs'].mean():.0f}")
            print(f"  Convergence rate: {df['converged'].mean():.1%}")
            print(f"  Avg γ error: {df['gamma_error'].mean():.4f} ± {df['gamma_error'].std():.4f}")
            print(f"  Variance recovery: {df['total_var_recovery'].mean():.3f} ± {df['total_var_recovery'].std():.3f}")
            if not df['row_corr'].isna().all() and not df['col_corr'].isna().all():
                print(f"  Effect correlations: {df['row_corr'].mean():.3f} / {df['col_corr'].mean():.3f}")
            print()
    
    # Create visualization
    if all_results:
        create_two_step_visualization(all_results, gamma_true, sigma_a_true, sigma_b_true)
        
        # Save results
        results_df = pd.DataFrame(all_results)
        results_df.to_csv('results/two_step_variance_em.csv', index=False)
        print("💾 Results saved: results/two_step_variance_em.csv")


def create_two_step_visualization(results, gamma_true, sigma_a_true, sigma_b_true):
    """Create visualization for two-step approach results."""
    
    df = pd.DataFrame(results)
    scenarios = df['scenario'].unique()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Two-Step Approach: Marginal Probit + Variance EM', fontsize=16)
    
    # Plot 1: Marginal coefficient recovery
    ax = axes[0, 0]
    n_gammas = len(gamma_true)
    x = np.arange(n_gammas)
    width = 0.25
    
    colors = ['blue', 'red', 'green']
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            avg_gammas = np.mean([row['gamma_est'] for row in scenario_df.to_dict('records')], axis=0)
            std_gammas = np.std([row['gamma_est'] for row in scenario_df.to_dict('records')], axis=0)
            
            ax.bar(x + i*width, avg_gammas, width, yerr=std_gammas, 
                   alpha=0.7, label=scenario, color=colors[i], capsize=3)
    
    ax.plot(x + width, gamma_true, 'ko-', linewidth=2, markersize=8, label='True γ')
    ax.set_xlabel('Coefficient Index')
    ax.set_ylabel('Marginal Coefficient γ')
    ax.set_title('Step 1: Marginal Probit Recovery')
    ax.set_xticks(x + width)
    ax.set_xticklabels(['Intercept', 'Continuous', 'Binary'])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Variance component recovery
    ax = axes[0, 1]
    
    true_vars = [sigma_a_true**2, sigma_b_true**2]
    var_names = ['σ_A²', 'σ_B²']
    x = np.arange(len(true_vars))
    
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
    ax.set_title('Step 2: Variance Component Recovery')
    ax.set_xticks(x + width)
    ax.set_xticklabels(var_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Total variance recovery ratio
    ax = axes[0, 2]
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            ax.scatter(scenario_df.index, scenario_df['total_var_recovery'], 
                      alpha=0.7, label=scenario, s=80)
    
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
    ax.set_xlabel('Simulation')
    ax.set_ylabel('Total Variance Recovery Ratio')
    ax.set_title('Variance Recovery Performance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Convergence comparison
    ax = axes[1, 0]
    scenario_data = []
    labels = []
    
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        converged_iters = scenario_df[scenario_df['converged']]['n_iter']
        if len(converged_iters) > 0:
            scenario_data.append(converged_iters)
            labels.append(f"{scenario}\n({len(converged_iters)} conv)")
    
    if scenario_data:
        ax.boxplot(scenario_data, tick_labels=labels)
        ax.set_ylabel('EM Iterations to Convergence')
        ax.set_title('Step 2: EM Convergence Speed')
        ax.grid(True, alpha=0.3)
    
    # Plot 5: Effect correlations
    ax = axes[1, 1]
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        valid_data = scenario_df.dropna(subset=['row_corr', 'col_corr'])
        if len(valid_data) > 0:
            ax.scatter(valid_data['row_corr'], valid_data['col_corr'],
                      alpha=0.7, label=scenario, s=80)
    
    ax.set_xlabel('Row Effect Correlation')
    ax.set_ylabel('Column Effect Correlation')
    ax.set_title('Random Effect Structure Recovery')
    ax.plot([0, 1], [0, 1], 'r--', alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    # Plot 6: Summary comparison
    ax = axes[1, 2]
    
    metrics = ['Conv Rate', 'γ Error', 'Var Recovery', 'Row Corr']
    x = np.arange(len(metrics))
    
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            stats_vals = [
                scenario_df['converged'].mean(),
                scenario_df['gamma_error'].mean(),
                scenario_df['total_var_recovery'].mean(),
                scenario_df['row_corr'].mean()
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
    plt.savefig('results/two_step_variance_em_analysis.png', dpi=300, bbox_inches='tight')
    print("📊 Two-step analysis saved: results/two_step_variance_em_analysis.png")
    plt.show()


if __name__ == "__main__":
    print("🎯 Testing Two-Step Approach for Variance Estimation")
    print("📊 Step 1: Marginal probit for γ")  
    print("🔧 Step 2: Regularized EM for σ_A², σ_B² given fixed γ")
    print()
    
    test_two_step_approach()