#!/usr/bin/env python3
"""
Regularized EM algorithm with covariates for sparse missing data.

Full model: Z_ij = X_ij * β + A_i + B_j + ε_ij
Where:
- X_ij are covariates
- β are fixed effects (regression coefficients)
- A_i are row random effects ~ N(0, σ_A²)
- B_j are column random effects ~ N(0, σ_B²)
- ε_ij ~ N(0, 1)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from scipy import stats
from scipy.special import ndtr
from scipy.optimize import minimize

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def simulate_crossed_re_data_with_covariates(n_rows, n_cols, sigma_a, sigma_b, beta_true, 
                                           observation_rate=1.0, seed=None):
    """
    Simulate crossed random effects with covariates and optional missing data.
    
    Parameters:
    -----------
    beta_true : array-like
        True regression coefficients for covariates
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
    
    # Generate covariates - mix of continuous and binary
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
    
    # Generate latent variables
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
    X = X_full[observed_mask]
    row_groups = full_row_groups[observed_mask]
    col_groups = full_col_groups[observed_mask]
    z_true = full_z[observed_mask]
    
    return y, X, row_groups, col_groups, a_true, b_true, beta_true, z_true


def regularized_em_with_covariates(y, X, row_groups, col_groups, max_iter=200, tol=1e-6,
                                  prior_strength=1.0, max_variance=4.0, verbose=False):
    """
    Regularized EM algorithm with covariates and hierarchical shrinkage.
    
    Full model: Z_ij = X_ij * β + A_i + B_j + ε_ij
    """
    start_time = time.time()
    
    # Setup and validation
    n_obs = len(y)
    n_rows = len(np.unique(row_groups))
    n_cols = len(np.unique(col_groups))
    n_covariates = X.shape[1]
    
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
        print(f"Regularized EM with Covariates:")
        print(f"  {n_obs} observations, {n_rows} rows, {n_cols} columns, {n_covariates} covariates")
        print(f"  Avg obs per group: rows={avg_row_obs:.1f}, cols={avg_col_obs:.1f}")
        print(f"  Sparsity factor: {sparsity_factor:.2f}")
        print(f"  Adaptive prior strength: {adaptive_prior:.2f}")
    
    # Initialize parameters
    beta = np.zeros(n_covariates)
    row_effects = np.zeros(n_rows)
    col_effects = np.zeros(n_cols)
    
    # Initialize beta with simple probit regression (ignoring random effects)
    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(fit_intercept=False, max_iter=1000)
        lr.fit(X, y)
        beta = lr.coef_[0] * 1.6  # Approximate conversion from logistic to probit
    except:
        # Fallback: simple initialization
        beta[0] = stats.norm.ppf(y.mean() + 0.01)  # Intercept
    
    # Storage
    log_likelihoods = []
    beta_trace = []
    variance_trace = []
    
    for iteration in range(max_iter):
        
        # ==================== E-STEP ====================
        # Compute linear predictor
        linear_pred = X @ beta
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
        
        # ==================== M-STEP ====================
        
        # 1. Update β (fixed effects) using weighted least squares
        # Residuals after removing random effects
        z_residual = z_star - random_pred
        
        # Weighted least squares for β
        try:
            # Use normal equations with small regularization for stability
            XtX = X.T @ X + 1e-6 * np.eye(n_covariates)
            Xtz = X.T @ z_residual
            new_beta = np.linalg.solve(XtX, Xtz)
        except:
            # Fallback: use current beta
            new_beta = beta.copy()
        
        # 2. Update random effects with hierarchical shrinkage
        # Residuals after removing fixed effects
        z_random_residual = z_star - X @ new_beta
        
        # Compute sufficient statistics
        row_sums = np.bincount(row_groups, weights=z_random_residual, minlength=n_rows)
        col_sums = np.bincount(col_groups, weights=z_random_residual, minlength=n_cols)
        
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
            extra_shrink = 0.5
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
        
        # Variance capping
        new_row_effects = np.clip(new_row_effects, -np.sqrt(max_variance), np.sqrt(max_variance))
        new_col_effects = np.clip(new_col_effects, -np.sqrt(max_variance), np.sqrt(max_variance))
        
        # ==================== CONVERGENCE CHECK ====================
        current_eta = X @ new_beta + new_row_effects[row_groups] + new_col_effects[col_groups]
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
        beta_trace.append(new_beta.copy())
        
        # Track variance
        current_var_a = np.var(new_row_effects) if len(set(new_row_effects)) > 1 else 0.0
        current_var_b = np.var(new_col_effects) if len(set(new_col_effects)) > 1 else 0.0
        variance_trace.append({'sigma_a_sq': current_var_a, 'sigma_b_sq': current_var_b})
        
        # Convergence check
        if iteration > 0:
            ll_change = penalized_log_lik - log_likelihoods[-2]
            max_beta_change = np.max(np.abs(new_beta - beta))
            max_effect_change = max(
                np.max(np.abs(new_row_effects - row_effects)),
                np.max(np.abs(new_col_effects - col_effects))
            )
            max_change = max(max_beta_change, max_effect_change)
            
            if verbose and iteration % 20 == 0:
                print(f"  Iter {iteration:3d}: PLL = {penalized_log_lik:.2f}, ΔLL = {ll_change:.2e}, "
                      f"Max Δ = {max_change:.2e}")
                print(f"    β = {new_beta}")
                print(f"    σ_A²={current_var_a:.3f}, σ_B²={current_var_b:.3f}")
            
            if abs(ll_change) < tol and max_change < tol:
                if verbose:
                    print(f"  Converged at iteration {iteration}")
                break
        
        # Update parameters
        beta = new_beta.copy()
        row_effects = new_row_effects.copy()
        col_effects = new_col_effects.copy()
        
    else:
        if verbose:
            print(f"  Maximum iterations reached ({max_iter})")
    
    # ==================== FINAL ESTIMATES ====================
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
        print(f"Final Results (Regularized with Covariates):")
        print(f"  β = {beta}")
        print(f"  σ_A² = {sigma_a_sq:.4f} (bias-corrected)")
        print(f"  σ_B² = {sigma_b_sq:.4f} (bias-corrected)")
        print(f"  Total variance = {sigma_a_sq + sigma_b_sq:.4f}")
        print(f"  Final PLL = {log_likelihoods[-1]:.2f}")
        print(f"  Converged: {converged} ({iteration+1} iterations)")
        print(f"  Time: {computation_time:.4f}s")
    
    return {
        'beta': beta,
        'sigma_a_sq': sigma_a_sq,
        'sigma_b_sq': sigma_b_sq,
        'row_effects': row_effects,
        'col_effects': col_effects,
        'log_likelihood': log_likelihoods[-1] if log_likelihoods else -np.inf,
        'log_likelihood_trace': np.array(log_likelihoods),
        'beta_trace': np.array(beta_trace),
        'variance_trace': variance_trace,
        'n_iter': iteration + 1,
        'converged': converged,
        'computation_time': computation_time,
        'sparsity_factor': sparsity_factor,
        'adaptive_prior': adaptive_prior,
        'method': 'Regularized_EM_with_Covariates'
    }


def test_regularized_em_with_covariates():
    """Test regularized EM on complete vs missing data with covariates."""
    
    print("🧪 REGULARIZED EM WITH COVARIATES")
    print("=" * 50)
    print("Testing full probit model: Z_ij = X_ij*β + A_i + B_j + ε_ij")
    print()
    
    # Test parameters
    n_rows, n_cols = 12, 10
    sigma_a_true = 0.5
    sigma_b_true = 0.3
    beta_true = np.array([0.2, 0.4, -0.3])  # intercept, continuous, binary
    n_sims = 8
    
    scenarios = [
        {'name': 'Complete', 'obs_rate': 1.0},
        {'name': 'Missing_40pct', 'obs_rate': 0.4},
        {'name': 'Missing_20pct', 'obs_rate': 0.2}
    ]
    
    print(f"True parameters:")
    print(f"  β = {beta_true} (intercept, continuous, binary)")
    print(f"  σ_A = {sigma_a_true} (σ_A² = {sigma_a_true**2:.4f})")
    print(f"  σ_B = {sigma_b_true} (σ_B² = {sigma_b_true**2:.4f})")
    print(f"  Total variance = {sigma_a_true**2 + sigma_b_true**2:.4f}")
    print(f"Design: {n_rows}×{n_cols} = {n_rows*n_cols} potential observations")
    print()
    
    all_results = []
    
    for scenario in scenarios:
        print(f"SCENARIO: {scenario['name']} ({scenario['obs_rate']:.0%} observed)")
        print("-" * 40)
        
        scenario_results = []
        
        for sim in range(n_sims):
            try:
                # Generate data
                y, X, row_groups, col_groups, a_true, b_true, beta_true_sim, z_true = simulate_crossed_re_data_with_covariates(
                    n_rows, n_cols, sigma_a_true, sigma_b_true, beta_true,
                    observation_rate=scenario['obs_rate'], seed=sim + 300
                )
                
                # Run regularized EM
                result = regularized_em_with_covariates(
                    y, X, row_groups, col_groups,
                    verbose=(sim == 0), max_iter=200,
                    prior_strength=1.0, max_variance=2.0
                )
                
                # Compute metrics
                beta_error = np.linalg.norm(result['beta'] - beta_true)
                total_true = sigma_a_true**2 + sigma_b_true**2
                total_est = result['sigma_a_sq'] + result['sigma_b_sq']
                
                # Effect correlations
                row_corr = np.corrcoef(a_true, result['row_effects'])[0, 1] if len(set(result['row_effects'])) > 1 else np.nan
                col_corr = np.corrcoef(b_true, result['col_effects'])[0, 1] if len(set(result['col_effects'])) > 1 else np.nan
                
                scenario_results.append({
                    'scenario': scenario['name'],
                    'simulation': sim,
                    'obs_rate': scenario['obs_rate'],
                    'n_obs': len(y),
                    'beta_est': result['beta'].copy(),
                    'beta_error': beta_error,
                    'sigma_a_est': result['sigma_a_sq'],
                    'sigma_b_est': result['sigma_b_sq'],
                    'total_est': total_est,
                    'total_recovery': total_est / total_true,
                    'converged': result['converged'],
                    'n_iter': result['n_iter'],
                    'computation_time': result['computation_time'],
                    'row_corr': row_corr,
                    'col_corr': col_corr,
                    'sparsity_factor': result['sparsity_factor']
                })
                
                if sim == 0:  # Show details for first simulation
                    print(f"  Example (sim 0): {len(y)} observations")
                    print(f"    β estimated: {result['beta']}")
                    print(f"    β true:      {beta_true}")
                    print(f"    β error:     {beta_error:.4f}")
                    print(f"    Variance recovery: {total_est/total_true:.3f}")
                    print(f"    Converged: {result['converged']} ({result['n_iter']} iter)")
                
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
            print(f"  Avg β error: {df['beta_error'].mean():.4f} ± {df['beta_error'].std():.4f}")
            print(f"  Variance recovery: {df['total_recovery'].mean():.3f} ± {df['total_recovery'].std():.3f}")
            if not df['row_corr'].isna().all() and not df['col_corr'].isna().all():
                print(f"  Effect correlations: {df['row_corr'].mean():.3f} / {df['col_corr'].mean():.3f}")
            print()
    
    # Create comparison visualization
    if all_results:
        create_covariate_comparison(all_results, beta_true, sigma_a_true, sigma_b_true)
        
        # Save results
        results_df = pd.DataFrame(all_results)
        results_df.to_csv('results/regularized_em_covariates.csv', index=False)
        print("💾 Results saved: results/regularized_em_covariates.csv")


def create_covariate_comparison(results, beta_true, sigma_a_true, sigma_b_true):
    """Create visualization for regularized EM with covariates results."""
    
    df = pd.DataFrame(results)
    scenarios = df['scenario'].unique()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Regularized EM with Covariates: Complete vs Missing Data', fontsize=16)
    
    # Plot 1: Beta coefficient recovery
    ax = axes[0, 0]
    n_betas = len(beta_true)
    x = np.arange(n_betas)
    width = 0.25
    
    colors = ['blue', 'red', 'green']
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            # Average beta estimates
            avg_betas = np.mean([row['beta_est'] for row in scenario_df.to_dict('records')], axis=0)
            std_betas = np.std([row['beta_est'] for row in scenario_df.to_dict('records')], axis=0)
            
            ax.bar(x + i*width, avg_betas, width, yerr=std_betas, 
                   alpha=0.7, label=scenario, color=colors[i], capsize=3)
    
    ax.plot(x + width, beta_true, 'ko-', linewidth=2, markersize=8, label='True β')
    ax.set_xlabel('Coefficient Index')
    ax.set_ylabel('Coefficient Value')
    ax.set_title('Fixed Effect Recovery')
    ax.set_xticks(x + width)
    ax.set_xticklabels(['Intercept', 'Continuous', 'Binary'])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Variance recovery
    ax = axes[0, 1]
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            ax.scatter(scenario_df.index, scenario_df['total_recovery'], 
                      alpha=0.7, label=scenario, s=80)
    
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
    ax.set_xlabel('Simulation')
    ax.set_ylabel('Total Variance Recovery Ratio')
    ax.set_title('Variance Component Recovery')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Beta error vs sparsity
    ax = axes[0, 2]
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            ax.scatter(scenario_df['sparsity_factor'], scenario_df['beta_error'],
                      alpha=0.7, label=scenario, s=80)
    
    ax.set_xlabel('Sparsity Factor')
    ax.set_ylabel('Beta Error (L2 norm)')
    ax.set_title('Fixed Effect Error vs Sparsity')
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
            labels.append(f"{scenario}\n({len(converged_iters)} converged)")
    
    if scenario_data:
        ax.boxplot(scenario_data, tick_labels=labels)
        ax.set_ylabel('Iterations to Convergence')
        ax.set_title('Convergence Speed Comparison')
        ax.grid(True, alpha=0.3)
    
    # Plot 5: Effect structure recovery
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
    
    # Plot 6: Summary statistics
    ax = axes[1, 2]
    metrics = ['Conv Rate', 'Avg β Error', 'Var Recovery', 'Avg Row Corr']
    
    x = np.arange(len(metrics))
    width = 0.25
    
    for i, scenario in enumerate(scenarios):
        scenario_df = df[df['scenario'] == scenario]
        if len(scenario_df) > 0:
            stats = [
                scenario_df['converged'].mean(),
                scenario_df['beta_error'].mean(),
                scenario_df['total_recovery'].mean(),
                scenario_df['row_corr'].mean()
            ]
            ax.bar(x + i*width, stats, width, alpha=0.7, 
                   label=scenario, color=colors[i])
    
    ax.set_ylabel('Metric Value')
    ax.set_title('Performance Summary')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/regularized_em_covariates_analysis.png', dpi=300, bbox_inches='tight')
    print("📊 Covariate analysis saved: results/regularized_em_covariates_analysis.png")
    plt.show()


if __name__ == "__main__":
    print("🔧 Testing Regularized EM with Covariates")
    print("🎯 Full model: Z_ij = X_ij*β + A_i + B_j + ε_ij")
    print("📊 Comparing performance across missing data scenarios")
    print()
    
    test_regularized_em_with_covariates()