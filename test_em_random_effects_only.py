#!/usr/bin/env python3
"""
Test EM algorithm for random effects only probit model.

Model: Z_ij = A_i + B_j + ε_ij, ε_ij ~ N(0,1)
       Y_ij = I(Z_ij > 0)
       A_i ~ N(0, σ_A²), B_j ~ N(0, σ_B²)

NO fixed effects (β), NO covariates (X) - pure random effects structure.
This isolates whether the EM algorithm correctly estimates A_i, B_j, σ_A², σ_B².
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

# Simple simulation runner for large scale tests
class SimpleRunner:
    def __init__(self, func, summary_func=None):
        self.func = func
        self.summary = summary_func or self._default_summary
        
    def run(self, n_sims, **kwargs):
        from tqdm import tqdm
        results = []
        
        try:
            pbar = tqdm(range(n_sims), desc="EM Tests")
            for i in pbar:
                try:
                    result = self.func(i, **kwargs)
                    results.append(result)
                    pbar.set_postfix({'Success': len(results)})
                except Exception as e:
                    if i < 3:
                        print(f"Sim {i} failed: {e}")
                    continue
            pbar.close()
        except KeyboardInterrupt:
            print(f"\n🛑 Interrupted after {len(results)} simulations")
            if len(results) > 0:
                self.summary(results)
        
        return results
        
    def _default_summary(self, results):
        if results:
            print(f"Completed {len(results)} simulations")
        else:
            print("No results to summarize")

def simulate_random_effects_only_data(n_rows, n_cols, sigma_a, sigma_b, missing_prob=0.0, seed=None):
    """
    Simulate crossed random effects probit data with NO fixed effects.
    
    Model: Z_ij = A_i + B_j + ε_ij, ε_ij ~ N(0,1)
           Y_ij = I(Z_ij > 0)
    
    Parameters:
    -----------
    n_rows, n_cols : int
        Dimensions of crossed design
    sigma_a, sigma_b : float
        Standard deviations of row and column effects
    missing_prob : float, default=0.0
        Probability that each observation is missing (MAR)
    seed : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    y : array
        Binary responses (only observed entries)
    row_groups : array
        Row group indicators (only observed entries)
    col_groups : array
        Column group indicators (only observed entries)
    a_true : array, shape (n_rows,)
        True row effects
    b_true : array, shape (n_cols,)
        True column effects
    z_true : array
        True latent variables (only observed entries)
    observed_mask : array, shape (n_rows * n_cols,)
        Boolean mask indicating which entries are observed
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate true random effects (centered)
    a_true = np.random.normal(0, sigma_a, n_rows)
    b_true = np.random.normal(0, sigma_b, n_cols)
    
    # Enforce exact centering for identifiability
    a_true = a_true - a_true.mean()
    b_true = b_true - b_true.mean()
    
    # Create full crossed design
    full_row_groups = np.repeat(np.arange(n_rows), n_cols)
    full_col_groups = np.tile(np.arange(n_cols), n_rows)
    
    # Generate latent variables for full design
    full_z = a_true[full_row_groups] + b_true[full_col_groups] + np.random.normal(0, 1, n_rows * n_cols)
    
    # Generate binary responses for full design
    full_y = (full_z > 0).astype(int)
    
    # Apply missing data mechanism (MAR)
    if missing_prob > 0:
        observed_mask = np.random.rand(n_rows * n_cols) > missing_prob
    else:
        observed_mask = np.ones(n_rows * n_cols, dtype=bool)
    
    # Keep only observed entries
    y = full_y[observed_mask]
    row_groups = full_row_groups[observed_mask]
    col_groups = full_col_groups[observed_mask]
    z_true = full_z[observed_mask]
    
    return y, row_groups, col_groups, a_true, b_true, z_true, observed_mask


def em_random_effects_only(y, row_groups, col_groups, max_iter=100, tol=1e-6, verbose=False):
    """
    EM algorithm for random effects only probit model.
    
    Model: Z_ij = A_i + B_j + ε_ij, ε_ij ~ N(0,1)
           Y_ij = I(Z_ij > 0)
    
    No fixed effects β, no covariates X.
    
    Returns:
    --------
    dict with estimated effects and variance components
    """
    start_time = time.time()
    
    # Setup
    n_obs = len(y)
    n_rows = len(np.unique(row_groups))
    n_cols = len(np.unique(col_groups))
    
    if verbose:
        print(f"EM Algorithm: Random Effects Only Probit")
        print(f"Data: {n_obs} observations, {n_rows} rows, {n_cols} columns")
    
    # Initialize effects to zero (centered)
    row_effects = np.zeros(n_rows)
    col_effects = np.zeros(n_cols)
    
    # Storage for convergence monitoring
    log_likelihoods = []
    
    for iteration in range(max_iter):
        
        # ==================== E-STEP ====================
        # Current linear predictor η_ij = A_i + B_j (no β, no X)
        eta = row_effects[row_groups] + col_effects[col_groups]
        
        # Compute pseudo-responses Z*_ij = E[Z_ij | Y_ij, η_ij]
        # Formula: Z* = η + κ * φ(κη) / Φ(κη) where κ = 2Y - 1
        kappa = 2 * y - 1  # {-1, +1}
        kappa_eta = kappa * eta
        
        # Handle numerical issues
        kappa_eta_clipped = np.clip(kappa_eta, -10, 10)
        phi_kappa_eta = stats.norm.pdf(kappa_eta_clipped)
        Phi_kappa_eta = ndtr(kappa_eta_clipped)
        
        # Avoid division by zero
        Phi_kappa_eta = np.clip(Phi_kappa_eta, 1e-10, 1 - 1e-10)
        mills_ratio = phi_kappa_eta / Phi_kappa_eta
        
        # E-step: pseudo-responses  
        z_star = eta + kappa * mills_ratio
        
        # ==================== M-STEP ====================
        # Since there are no fixed effects, z_star directly represents A_i + B_j + noise
        # Solve: min Σ(z_star_ij - A_i - B_j)² subject to Σ A_i = Σ B_j = 0
        
        # Compute row and column sums/counts
        row_sums = np.zeros(n_rows)
        row_counts = np.zeros(n_rows)
        col_sums = np.zeros(n_cols)
        col_counts = np.zeros(n_cols)
        
        for i, (row_id, col_id, z_val) in enumerate(zip(row_groups, col_groups, z_star)):
            row_sums[row_id] += z_val
            row_counts[row_id] += 1
            col_sums[col_id] += z_val  
            col_counts[col_id] += 1
        
        # Compute means
        row_means = np.divide(row_sums, row_counts, 
                             out=np.zeros_like(row_sums), where=row_counts>0)
        col_means = np.divide(col_sums, col_counts,
                             out=np.zeros_like(col_sums), where=col_counts>0)
        
        # Closed-form solution with centering constraints
        grand_mean = z_star.mean()
        new_row_effects = row_means - grand_mean/2
        new_col_effects = col_means - grand_mean/2
        
        # Enforce exact centering: Σ A_i = Σ B_j = 0
        new_row_effects = new_row_effects - new_row_effects.mean()
        new_col_effects = new_col_effects - new_col_effects.mean()
        
        # ==================== CONVERGENCE CHECK ====================
        current_eta = new_row_effects[row_groups] + new_col_effects[col_groups]
        current_eta_clipped = np.clip(current_eta, -10, 10)
        
        log_lik = np.sum(
            y * np.log(ndtr(current_eta_clipped)) + 
            (1 - y) * np.log(ndtr(-current_eta_clipped))
        )
        log_likelihoods.append(log_lik)
        
        # Check for convergence
        if iteration > 0:
            ll_change = log_lik - log_likelihoods[-2]
            max_effect_change = max(
                np.max(np.abs(new_row_effects - row_effects)),
                np.max(np.abs(new_col_effects - col_effects))
            )
            
            if verbose and iteration % 10 == 0:
                print(f"  Iter {iteration:3d}: LL = {log_lik:.6f}, ΔLL = {ll_change:.2e}, "
                      f"Max Δ effect = {max_effect_change:.2e}")
            
            if abs(ll_change) < tol and max_effect_change < tol:
                if verbose:
                    print(f"  Converged at iteration {iteration}")
                break
        
        # Update effects for next iteration
        row_effects = new_row_effects
        col_effects = new_col_effects
        
    else:
        if verbose:
            print(f"  Did not converge after {max_iter} iterations")
    
    # ==================== VARIANCE ESTIMATION ====================
    converged = iteration < max_iter - 1
    
    # Simple sample variance (appropriate for random effects only case)
    sigma_a_sq = np.var(row_effects, ddof=1) if n_rows > 1 else 0.0
    sigma_b_sq = np.var(col_effects, ddof=1) if n_cols > 1 else 0.0
    
    sigma_a_sq = max(0, sigma_a_sq)
    sigma_b_sq = max(0, sigma_b_sq)
    
    computation_time = time.time() - start_time
    
    if verbose:
        print(f"Final Results:")
        print(f"  σ_A² = {sigma_a_sq:.4f}")
        print(f"  σ_B² = {sigma_b_sq:.4f}")
        print(f"  Total = {sigma_a_sq + sigma_b_sq:.4f}")
        print(f"  Final LL = {log_likelihoods[-1]:.4f}")
        print(f"  Converged: {converged} ({iteration+1} iterations)")
        print(f"  Time: {computation_time:.4f}s")
    
    return {
        'sigma_a_sq': sigma_a_sq,
        'sigma_b_sq': sigma_b_sq,
        'row_effects': row_effects,
        'col_effects': col_effects,
        'log_likelihood': log_likelihoods[-1] if log_likelihoods else -np.inf,
        'log_likelihood_trace': np.array(log_likelihoods),
        'n_iter': iteration + 1,
        'converged': converged,
        'computation_time': computation_time,
        'method': 'EM_random_effects_only'
    }


def single_em_test(sim_idx, scenario_params):
    """Run single EM test for simulation runner."""
    
    # Extract parameters
    n_rows = scenario_params['n_rows']
    n_cols = scenario_params['n_cols']
    sigma_a_true = scenario_params['sigma_a']
    sigma_b_true = scenario_params['sigma_b']
    missing_prob = scenario_params.get('missing_prob', 0.0)
    scenario_name = scenario_params['scenario_name']
    
    try:
        # Generate data
        y, row_groups, col_groups, a_true, b_true, z_true, observed_mask = simulate_random_effects_only_data(
            n_rows, n_cols, sigma_a_true, sigma_b_true, missing_prob=missing_prob, seed=sim_idx + 1000
        )
        
        # Run EM algorithm
        start_time = time.time()
        result = em_random_effects_only(y, row_groups, col_groups, verbose=False, max_iter=200)
        total_time = time.time() - start_time
        
        # Calculate metrics
        total_true = sigma_a_true**2 + sigma_b_true**2
        total_est = result['sigma_a_sq'] + result['sigma_b_sq']
        
        # Effect correlations
        row_corr = np.corrcoef(a_true, result['row_effects'])[0, 1] if len(a_true) > 1 else np.nan
        col_corr = np.corrcoef(b_true, result['col_effects'])[0, 1] if len(b_true) > 1 else np.nan
        
        return {
            'simulation': sim_idx,
            'scenario': scenario_name,
            'n_rows': n_rows,
            'n_cols': n_cols,
            'n_obs': len(y),
            'n_full': n_rows * n_cols,
            'missing_rate': 1 - len(y) / (n_rows * n_cols),
            'response_rate': y.mean(),
            
            # True parameters
            'sigma_a_true': sigma_a_true**2,
            'sigma_b_true': sigma_b_true**2,
            'total_true': total_true,
            
            # Estimated parameters
            'sigma_a_est': result['sigma_a_sq'],
            'sigma_b_est': result['sigma_b_sq'],
            'total_est': total_est,
            
            # Performance
            'converged': result['converged'],
            'n_iter': result['n_iter'],
            'computation_time': total_time,
            'log_likelihood': result['log_likelihood'],
            
            # Accuracy metrics
            'total_recovery': total_est / total_true,
            'row_bias': result['sigma_a_sq'] - sigma_a_true**2,
            'col_bias': result['sigma_b_sq'] - sigma_b_true**2,
            'total_bias': total_est - total_true,
            'row_corr': row_corr,
            'col_corr': col_corr,
        }
        
    except Exception as e:
        return {
            'simulation': sim_idx,
            'scenario': scenario_name,
            'error': str(e),
            'failed': True
        }


def analyze_em_scale_results(results):
    """Analyze large scale EM results with interruption handling."""
    
    # Filter successful results
    successful_results = [r for r in results if not r.get('failed', False)]
    
    if len(successful_results) == 0:
        print("❌ No successful runs to analyze")
        return
    
    df = pd.DataFrame(successful_results)
    n_results = len(df)
    
    print(f"\n📊 LARGE SCALE EM ANALYSIS")
    print("=" * 60)
    print(f"Successful runs: {n_results}")
    
    if len(results) > n_results:
        print(f"Failed runs: {len(results) - n_results}")
    print()
    
    # Group by scenario
    for scenario in df['scenario'].unique():
        scenario_df = df[df['scenario'] == scenario]
        
        print(f"SCENARIO: {scenario}")
        print("-" * 40)
        print(f"  Runs: {len(scenario_df)}")
        print(f"  Data size: {scenario_df['n_rows'].iloc[0]}×{scenario_df['n_cols'].iloc[0]} "
              f"({scenario_df['n_full'].iloc[0]} full, {scenario_df['n_obs'].mean():.0f} avg observed)")
        
        if scenario_df['missing_rate'].iloc[0] > 0:
            print(f"  Missing rate: {scenario_df['missing_rate'].mean():.1%}")
        
        # Convergence
        conv_rate = scenario_df['converged'].mean()
        avg_iter = scenario_df['n_iter'].mean()
        avg_time = scenario_df['computation_time'].mean()
        
        print(f"  Convergence: {conv_rate:.0%} ({avg_iter:.1f} iter, {avg_time:.3f}s)")
        
        # Variance recovery
        total_recovery = scenario_df['total_recovery'].mean()
        recovery_std = scenario_df['total_recovery'].std()
        
        print(f"  Total variance recovery: {total_recovery:.3f} ± {recovery_std:.3f}")
        
        # Component biases
        row_bias_pct = 100 * scenario_df['row_bias'].mean() / scenario_df['sigma_a_true'].iloc[0]
        col_bias_pct = 100 * scenario_df['col_bias'].mean() / scenario_df['sigma_b_true'].iloc[0]
        total_bias_pct = 100 * scenario_df['total_bias'].mean() / scenario_df['total_true'].iloc[0]
        
        print(f"  Bias: Row {row_bias_pct:+.1f}%, Column {col_bias_pct:+.1f}%, Total {total_bias_pct:+.1f}%")
        
        # Effect correlations
        avg_row_corr = scenario_df['row_corr'].mean()
        avg_col_corr = scenario_df['col_corr'].mean()
        
        print(f"  Effect correlations: Row {avg_row_corr:.3f}, Column {avg_col_corr:.3f}")
        print()
    
    # Overall summary
    print("OVERALL SUMMARY:")
    print("=" * 30)
    
    overall_conv = df['converged'].mean()
    overall_time = df['computation_time'].mean()
    overall_recovery = df['total_recovery'].mean()
    
    print(f"🔄 Convergence: {overall_conv:.0%}")
    print(f"⏱️ Average time: {overall_time:.3f}s")
    print(f"📊 Average recovery: {overall_recovery:.3f}")
    
    if overall_recovery > 0.8:
        print("✅ Good variance recovery at scale")
    elif overall_recovery > 0.5:
        print("⚠️ Moderate variance recovery")  
    else:
        print("❌ Poor variance recovery")
    
    # Create visualization if enough data
    if len(df) >= 5:
        create_scale_comparison_plot(df)


def create_scale_comparison_plot(df):
    """Create visualization for scale comparison."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('EM Algorithm: Large Scale Performance', fontsize=16)
    
    # Plot 1: Recovery by scenario
    ax = axes[0, 0]
    scenarios = df['scenario'].unique()
    for scenario in scenarios:
        scenario_df = df[df['scenario'] == scenario]
        ax.scatter(scenario_df.index, scenario_df['total_recovery'], 
                  alpha=0.7, label=scenario, s=50)
    
    ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
    ax.set_xlabel('Simulation Index')
    ax.set_ylabel('Total Variance Recovery Ratio')
    ax.set_title('Variance Recovery by Scenario')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Computation time vs data size
    ax = axes[0, 1]
    ax.scatter(df['n_obs'], df['computation_time'], alpha=0.6, s=50)
    ax.set_xlabel('Number of Observations')
    ax.set_ylabel('Computation Time (s)')
    ax.set_title('Computational Scalability')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Bias by component
    ax = axes[1, 0]
    row_bias_pct = 100 * df['row_bias'] / df['sigma_a_true']
    col_bias_pct = 100 * df['col_bias'] / df['sigma_b_true']
    
    ax.scatter(row_bias_pct, col_bias_pct, alpha=0.6, s=50)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Row Variance Bias (%)')
    ax.set_ylabel('Column Variance Bias (%)')
    ax.set_title('Component Bias Patterns')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Convergence analysis
    ax = axes[1, 1]
    df_converged = df[df['converged']]
    ax.hist(df_converged['n_iter'], bins=15, alpha=0.7, edgecolor='black')
    ax.axvline(x=df_converged['n_iter'].mean(), color='red', linestyle='-',
               linewidth=2, label=f'Mean: {df_converged["n_iter"].mean():.1f}')
    ax.set_xlabel('Iterations to Convergence')
    ax.set_ylabel('Frequency')
    ax.set_title('Convergence Speed Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/em_large_scale_analysis.png', dpi=300, bbox_inches='tight')
    print("📊 Large scale analysis saved: results/em_large_scale_analysis.png")
    plt.show()


def test_large_scale_em():
    """Test EM algorithm at large scale with missing data."""
    
    print("🚀 LARGE SCALE EM ALGORITHM TEST")
    print("=" * 60)
    print("🎯 Testing scalability and missing data robustness")
    print("🛑 Press Ctrl+C anytime for graceful interruption")
    print()
    
    # Test scenarios
    scenarios = [
        {
            'scenario_name': 'Large_Complete',
            'n_rows': 25,
            'n_cols': 20,
            'sigma_a': 0.8,
            'sigma_b': 0.6,
            'missing_prob': 0.0,  # Fully observed
            'description': '25×20 fully observed'
        },
        {
            'scenario_name': 'Large_Missing',
            'n_rows': 25,
            'n_cols': 20,
            'sigma_a': 0.8,
            'sigma_b': 0.6,
            'missing_prob': 0.7,  # 70% missing, 30% observed
            'description': '25×20 with 70% missing data'
        }
    ]
    
    # Run each scenario
    all_results = []
    
    for scenario in scenarios:
        print(f"SCENARIO: {scenario['scenario_name']}")
        print(f"Description: {scenario['description']}")
        print(f"True σ_A² = {scenario['sigma_a']**2:.4f}, σ_B² = {scenario['sigma_b']**2:.4f}")
        print(f"True total variance = {scenario['sigma_a']**2 + scenario['sigma_b']**2:.4f}")
        print()
        
        # Set up simulation runner with interruption handling
        runner = SimpleRunner(
            func=single_em_test,
            summary_func=analyze_em_scale_results
        )
        
        # Run simulations
        results = runner.run(n_sims=15, scenario_params=scenario)
        
        # Add to combined results
        all_results.extend(results)
        print()
    
    # Final combined analysis
    if all_results:
        print("\n" + "="*60)
        print("COMBINED ANALYSIS")
        print("="*60)
        analyze_em_scale_results(all_results)
        
        # Save combined results
        successful_results = [r for r in all_results if not r.get('failed', False)]
        if successful_results:
            combined_df = pd.DataFrame(successful_results)
            combined_df.to_csv('results/em_large_scale_combined.csv', index=False)
            print(f"\n💾 Combined results saved: results/em_large_scale_combined.csv")


if __name__ == "__main__":
    print("🧪 Testing EM Algorithm: Large Scale Performance")
    print("🎯 25×20 design with complete vs 70% missing data")
    print()
    
    # Update the simple test call to handle new return format
    print("First, quick small-scale test:")
    y, row_groups, col_groups, a_true, b_true, z_true, _ = simulate_random_effects_only_data(
        6, 4, 0.8, 0.6, seed=42
    )
    
    result = em_random_effects_only(y, row_groups, col_groups, verbose=False)
    print(f"Small test: σ_A²={result['sigma_a_sq']:.3f}, σ_B²={result['sigma_b_sq']:.3f}, "
          f"recovery={result['sigma_a_sq']+result['sigma_b_sq']:.3f}/{0.8**2+0.6**2:.3f}="
          f"{(result['sigma_a_sq']+result['sigma_b_sq'])/(0.8**2+0.6**2):.3f}")
    print()
    
    # Run large scale test
    test_large_scale_em()


def create_recovery_plot(a_true, b_true, a_est, b_est, sigma_a_true, sigma_b_true, result):
    """Create visualization of effect recovery."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Random Effects Only EM: Effect Recovery Analysis', fontsize=14)
    
    # Plot 1: Row effects recovery
    ax = axes[0, 0]
    ax.scatter(a_true, a_est, alpha=0.8, s=100)
    
    # Perfect recovery line
    lims = [min(a_true.min(), a_est.min()), max(a_true.max(), a_est.max())]
    ax.plot(lims, lims, 'r--', alpha=0.7, label='Perfect Recovery')
    
    ax.set_xlabel('True Row Effects (A_i)')
    ax.set_ylabel('Estimated Row Effects')
    ax.set_title(f'Row Effects Recovery (r = {np.corrcoef(a_true, a_est)[0,1]:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Column effects recovery  
    ax = axes[0, 1]
    ax.scatter(b_true, b_est, alpha=0.8, s=100, color='orange')
    
    lims = [min(b_true.min(), b_est.min()), max(b_true.max(), b_est.max())]
    ax.plot(lims, lims, 'r--', alpha=0.7, label='Perfect Recovery')
    
    ax.set_xlabel('True Column Effects (B_j)')
    ax.set_ylabel('Estimated Column Effects')
    ax.set_title(f'Column Effects Recovery (r = {np.corrcoef(b_true, b_est)[0,1]:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Variance component comparison
    ax = axes[1, 0]
    components = ['Row (σ_A²)', 'Column (σ_B²)', 'Total']
    true_values = [sigma_a_true**2, sigma_b_true**2, sigma_a_true**2 + sigma_b_true**2]
    est_values = [result['sigma_a_sq'], result['sigma_b_sq'], 
                  result['sigma_a_sq'] + result['sigma_b_sq']]
    
    x = np.arange(len(components))
    width = 0.35
    
    ax.bar(x - width/2, true_values, width, label='True', alpha=0.8)
    ax.bar(x + width/2, est_values, width, label='Estimated', alpha=0.8)
    
    ax.set_xlabel('Variance Component')
    ax.set_ylabel('Variance')
    ax.set_title('Variance Component Recovery')
    ax.set_xticks(x)
    ax.set_xticklabels(components, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Convergence trace
    ax = axes[1, 1]
    ax.plot(result['log_likelihood_trace'], marker='o', markersize=3)
    ax.set_xlabel('EM Iteration')
    ax.set_ylabel('Log-Likelihood')
    ax.set_title(f'EM Convergence ({result["n_iter"]} iterations)')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/em_random_effects_only_test.png', dpi=300, bbox_inches='tight')
    print("📊 Recovery visualization saved: results/em_random_effects_only_test.png")
    plt.show()


if __name__ == "__main__":
    print("🧪 Testing EM Algorithm: Large Scale Performance")
    print("🎯 25×20 design with complete vs 70% missing data")
    print()
    
    # Update the simple test call to handle new return format
    print("First, quick small-scale test:")
    y, row_groups, col_groups, a_true, b_true, z_true, _ = simulate_random_effects_only_data(
        6, 4, 0.8, 0.6, seed=42
    )
    
    result = em_random_effects_only(y, row_groups, col_groups, verbose=False)
    print(f"Small test: σ_A²={result['sigma_a_sq']:.3f}, σ_B²={result['sigma_b_sq']:.3f}, "
          f"recovery={result['sigma_a_sq']+result['sigma_b_sq']:.3f}/{0.8**2+0.6**2:.3f}="
          f"{(result['sigma_a_sq']+result['sigma_b_sq'])/(0.8**2+0.6**2):.3f}")
    print()
    
    # Run large scale test
    test_large_scale_em()