"""
Test delta method approach for estimating row and column effects.

This implements the first-order delta method proxy that linearizes the probit
mean around η₀ᵢⱼ = βᵀxᵢⱼ to get stable estimates of Aᵢ and Bⱼ without
full MLE iterations.

Key ideas:
1. Linearize E[Yᵢⱼ] ≈ pᵢⱼ + φ(η₀ᵢⱼ)(Aᵢ + Bⱼ)
2. Define pseudo-residuals rᵢⱼ = (Yᵢⱼ - pᵢⱼ) / max{φ(η₀ᵢⱼ), ε}
3. Use alternating row/column means with missing data
4. Optional inverse-variance weighting for stability
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.probit_models import MarginalProbit


def simulate_crossed_data(n_rows, n_cols, n_covars, missing_rate=0.0, beta=None, sigma2_a=0.25, sigma2_b=0.16, seed=None):
    """
    Simulate crossed random effects data for delta method testing.
    Returns data in matrix format for convenience.
    """
    if seed is not None:
        np.random.seed(seed)
    
    if beta is None:
        beta = np.array([0.5, -0.3])  # Default beta
    
    observation_rate = 1.0 - missing_rate
    sigma_a, sigma_b = np.sqrt(sigma2_a), np.sqrt(sigma2_b)
    
    # Generate true random effects (centered)
    a_true = np.random.normal(0, sigma_a, n_rows)
    b_true = np.random.normal(0, sigma_b, n_cols)
    a_true = a_true - a_true.mean()
    b_true = b_true - b_true.mean()
    
    # Create full crossed design
    n_total = n_rows * n_cols
    X_full = np.zeros((n_total, n_covars))
    
    for k in range(n_covars):
        if k == 0:
            X_full[:, k] = 1.0  # Intercept
        elif k == 1:
            X_full[:, k] = np.random.normal(0, 1, n_total)  # Continuous
        else:
            X_full[:, k] = np.random.binomial(1, 0.5, n_total)  # Binary
    
    # Generate responses
    row_idx = np.repeat(np.arange(n_rows), n_cols)
    col_idx = np.tile(np.arange(n_cols), n_rows)
    linear_pred = X_full @ beta
    random_effects = a_true[row_idx] + b_true[col_idx]
    z = linear_pred + random_effects + np.random.normal(0, 1, n_total)
    y = (z > 0).astype(int)
    
    # Convert to matrix format
    Y = y.reshape(n_rows, n_cols)
    X = X_full.reshape(n_rows, n_cols, n_covars)
    
    # Create missing data mask
    mask = np.ones((n_rows, n_cols), dtype=bool)
    if missing_rate > 0:
        n_missing = int(missing_rate * n_total)
        missing_indices = np.random.choice(n_total, n_missing, replace=False)
        missing_rows = missing_indices // n_cols
        missing_cols = missing_indices % n_cols
        mask[missing_rows, missing_cols] = False
    
    true_effects = {'A': a_true, 'B': b_true}
    
    return Y, X, mask, true_effects

class DeltaMethodEffects:
    """
    Delta method estimation of row and column effects.
    
    Uses first-order Taylor approximation around fixed effects to get
    stable estimates of random effects without full MLE.
    """
    
    def __init__(self, epsilon=1e-6, max_sweeps=5, use_weights=True):
        """
        Parameters:
        -----------
        epsilon : float
            Small value to prevent division by zero when φ(η) is very small
        max_sweeps : int
            Maximum number of Gauss-Seidel sweeps for missing data
        use_weights : bool
            Whether to use inverse-variance weighting
        """
        self.epsilon = epsilon
        self.max_sweeps = max_sweeps
        self.use_weights = use_weights
        self.A_est = None
        self.B_est = None
        self.converged = False
        
    def _compute_pseudo_residuals(self, Y, X, beta, mask=None):
        """Compute pseudo-residuals r_ij = (Y_ij - p_ij) / max{φ(η₀_ij), ε}"""
        if mask is None:
            mask = np.ones_like(Y, dtype=bool)
            
        # Linear predictor from fixed effects only
        eta0 = X @ beta
        
        # Probabilities and densities
        p_ij = stats.norm.cdf(eta0)
        phi_ij = stats.norm.pdf(eta0)
        
        # Pseudo-residuals (only where mask is True)
        phi_safe = np.maximum(phi_ij, self.epsilon)
        r_ij = np.where(mask, (Y - p_ij) / phi_safe, 0.0)
        
        # Weights for inverse-variance weighting
        if self.use_weights:
            # Weight = φ(η)² / [p(1-p)] = inverse variance of r_ij
            p_safe = np.clip(p_ij, 1e-6, 1-1e-6)  # Avoid 0 or 1
            weights = phi_ij**2 / (p_safe * (1 - p_safe))
            weights = np.where(mask, weights, 0.0)
        else:
            weights = np.where(mask, 1.0, 0.0)
            
        return r_ij, weights
    
    def fit_complete_data(self, Y, X, beta):
        """Fit effects for complete data using simple row/column means"""
        n_rows, n_cols = Y.shape
        
        # Compute pseudo-residuals
        r_ij, weights = self._compute_pseudo_residuals(Y, X, beta)
        
        if self.use_weights:
            # Weighted means
            row_sums = np.sum(r_ij * weights, axis=1)
            row_weights = np.sum(weights, axis=1)
            row_means = np.where(row_weights > 0, row_sums / row_weights, 0.0)
            
            col_sums = np.sum(r_ij * weights, axis=0)
            col_weights = np.sum(weights, axis=0)
            col_means = np.where(col_weights > 0, col_sums / col_weights, 0.0)
            
            # Grand mean
            grand_sum = np.sum(r_ij * weights)
            total_weight = np.sum(weights)
            grand_mean = grand_sum / total_weight if total_weight > 0 else 0.0
        else:
            # Simple means
            row_means = np.mean(r_ij, axis=1)
            col_means = np.mean(r_ij, axis=0)
            grand_mean = np.mean(r_ij)
        
        # Effects with sum-to-zero constraints
        self.A_est = row_means - grand_mean
        self.B_est = col_means - grand_mean
        
        # Enforce exact sum-to-zero
        self.A_est = self.A_est - np.mean(self.A_est)
        self.B_est = self.B_est - np.mean(self.B_est)
        
        self.converged = True
        return self
    
    def fit_missing_data(self, Y, X, beta, mask):
        """Fit effects with missing data using Gauss-Seidel iterations"""
        n_rows, n_cols = Y.shape
        
        # Compute pseudo-residuals
        r_ij, weights = self._compute_pseudo_residuals(Y, X, beta, mask)
        
        # Initialize effects to zero
        A = np.zeros(n_rows)
        B = np.zeros(n_cols)
        
        # Gauss-Seidel iterations
        for sweep in range(self.max_sweeps):
            A_old, B_old = A.copy(), B.copy()
            
            # Update row effects
            for i in range(n_rows):
                if self.use_weights:
                    obs_cols = mask[i, :]
                    if np.any(obs_cols):
                        numerator = np.sum((r_ij[i, obs_cols] - B[obs_cols]) * weights[i, obs_cols])
                        denominator = np.sum(weights[i, obs_cols])
                        A[i] = numerator / denominator if denominator > 0 else 0.0
                else:
                    obs_cols = mask[i, :]
                    if np.any(obs_cols):
                        A[i] = np.mean(r_ij[i, obs_cols] - B[obs_cols])
            
            # Update column effects  
            for j in range(n_cols):
                if self.use_weights:
                    obs_rows = mask[:, j]
                    if np.any(obs_rows):
                        numerator = np.sum((r_ij[obs_rows, j] - A[obs_rows]) * weights[obs_rows, j])
                        denominator = np.sum(weights[obs_rows, j])
                        B[j] = numerator / denominator if denominator > 0 else 0.0
                else:
                    obs_rows = mask[:, j]
                    if np.any(obs_rows):
                        B[j] = np.mean(r_ij[obs_rows, j] - A[obs_rows])
            
            # Re-center to maintain sum-to-zero constraints
            A = A - np.mean(A)
            B = B - np.mean(B)
            
            # Check convergence
            if (np.max(np.abs(A - A_old)) < 1e-6 and 
                np.max(np.abs(B - B_old)) < 1e-6):
                self.converged = True
                break
        
        self.A_est = A
        self.B_est = B
        
        if not self.converged:
            print(f"Warning: Delta method did not converge after {self.max_sweeps} sweeps")
            
        return self
    
    def fit(self, Y, X, beta, mask=None):
        """Main fitting method"""
        if mask is None or np.all(mask):
            return self.fit_complete_data(Y, X, beta)
        else:
            return self.fit_missing_data(Y, X, beta, mask)
    
    def estimate_variances(self):
        """Estimate variance components from the effects"""
        if self.A_est is None or self.B_est is None:
            raise ValueError("Must fit model first")
            
        sigma2_a = np.var(self.A_est, ddof=1) if len(self.A_est) > 1 else 0.0
        sigma2_b = np.var(self.B_est, ddof=1) if len(self.B_est) > 1 else 0.0
        
        return sigma2_a, sigma2_b


def test_delta_method_complete_data():
    """Test delta method on complete data"""
    print("=" * 60)
    print("DELTA METHOD TEST: COMPLETE DATA")
    print("=" * 60)
    
    # Generate test data
    np.random.seed(42)
    n_rows, n_cols = 50, 40
    n_covars = 2
    
    true_params = {
        'beta': np.array([0.5, -0.3]),
        'sigma2_a': 0.25,
        'sigma2_b': 0.16
    }
    
    Y, X, mask, true_effects = simulate_crossed_data(
        n_rows, n_cols, n_covars, 
        missing_rate=0.0,
        **true_params
    )
    
    print(f"Data shape: {Y.shape}")
    print(f"True σ²_a = {true_params['sigma2_a']:.3f}")
    print(f"True σ²_b = {true_params['sigma2_b']:.3f}")
    print(f"True β = {true_params['beta']}")
    
    # First estimate fixed effects with marginal probit
    marginal_model = MarginalProbit()
    Y_flat = Y.ravel()
    X_flat = X.reshape(-1, n_covars)  # Reshape to (n_total, n_covars)
    
    marginal_model.fit(X_flat, Y_flat)
    beta_est = marginal_model.gamma
    
    print(f"\nMarginal probit β estimate: {beta_est}")
    
    # Test both weighted and unweighted delta method
    results = {}
    
    for use_weights in [False, True]:
        print(f"\n--- Delta Method ({'Weighted' if use_weights else 'Unweighted'}) ---")
        
        delta_model = DeltaMethodEffects(use_weights=use_weights)
        delta_model.fit(Y, X, beta_est)
        
        sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
        
        print(f"Converged: {delta_model.converged}")
        print(f"σ²_a estimate: {sigma2_a_est:.4f} (true: {true_params['sigma2_a']:.3f})")
        print(f"σ²_b estimate: {sigma2_b_est:.4f} (true: {true_params['sigma2_b']:.3f})")
        print(f"σ²_a bias: {100*(sigma2_a_est/true_params['sigma2_a'] - 1):.1f}%")
        print(f"σ²_b bias: {100*(sigma2_b_est/true_params['sigma2_b'] - 1):.1f}%")
        
        # Check effect accuracy
        A_true, B_true = true_effects['A'], true_effects['B']
        A_corr = np.corrcoef(A_true, delta_model.A_est)[0, 1]
        B_corr = np.corrcoef(B_true, delta_model.B_est)[0, 1]
        
        print(f"A correlation: {A_corr:.4f}")
        print(f"B correlation: {B_corr:.4f}")
        
        results[f"{'Weighted' if use_weights else 'Unweighted'}"] = {
            'sigma2_a': sigma2_a_est,
            'sigma2_b': sigma2_b_est,
            'A_corr': A_corr,
            'B_corr': B_corr,
            'converged': delta_model.converged
        }
    
    return results


def test_delta_method_missing_data():
    """Test delta method with missing data"""
    print("\n" + "=" * 60)
    print("DELTA METHOD TEST: MISSING DATA")
    print("=" * 60)
    
    results_by_missing_rate = {}
    
    for missing_rate in [0.2, 0.4, 0.6]:
        print(f"\n--- Missing Rate: {missing_rate:.1%} ---")
        
        # Generate test data
        np.random.seed(42)  # Same seed for fair comparison
        n_rows, n_cols = 50, 40
        n_covars = 2
        
        true_params = {
            'beta': np.array([0.5, -0.3]),
            'sigma2_a': 0.25,
            'sigma2_b': 0.16
        }
        
        Y, X, mask, true_effects = simulate_crossed_data(
            n_rows, n_cols, n_covars,
            missing_rate=missing_rate,
            **true_params
        )
        
        print(f"Observed cells: {np.sum(mask)}/{mask.size} ({100*np.mean(mask):.1f}%)")
        
        # Marginal probit on observed data
        Y_obs = Y[mask]
        X_obs = X[mask]  # This will be a 2D array already
        
        marginal_model = MarginalProbit()
        marginal_model.fit(X_obs, Y_obs)
        beta_est = marginal_model.gamma
        
        # Test delta method with missing data
        delta_model = DeltaMethodEffects(use_weights=True, max_sweeps=10)
        delta_model.fit(Y, X, beta_est, mask)
        
        sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
        
        print(f"β estimate: {beta_est}")
        print(f"Converged: {delta_model.converged}")
        print(f"σ²_a: {sigma2_a_est:.4f} (true: {true_params['sigma2_a']:.3f}, bias: {100*(sigma2_a_est/true_params['sigma2_a'] - 1):.1f}%)")
        print(f"σ²_b: {sigma2_b_est:.4f} (true: {true_params['sigma2_b']:.3f}, bias: {100*(sigma2_b_est/true_params['sigma2_b'] - 1):.1f}%)")
        
        # Effect correlations
        A_true, B_true = true_effects['A'], true_effects['B']
        A_corr = np.corrcoef(A_true, delta_model.A_est)[0, 1]
        B_corr = np.corrcoef(B_true, delta_model.B_est)[0, 1]
        
        print(f"Effect correlations - A: {A_corr:.3f}, B: {B_corr:.3f}")
        
        results_by_missing_rate[missing_rate] = {
            'sigma2_a': sigma2_a_est,
            'sigma2_b': sigma2_b_est,
            'A_corr': A_corr,
            'B_corr': B_corr,
            'converged': delta_model.converged,
            'observed_fraction': np.mean(mask)
        }
    
    return results_by_missing_rate


def create_visualization(complete_results, missing_results):
    """Create visualization of delta method results"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Delta Method Analysis: Effects and Variance Estimation', fontsize=14, fontweight='bold')
    
    # Plot 1: Complete data comparison
    ax = axes[0, 0]
    methods = list(complete_results.keys())
    sigma2_a_vals = [complete_results[m]['sigma2_a'] for m in methods]
    sigma2_b_vals = [complete_results[m]['sigma2_b'] for m in methods]
    
    x = np.arange(len(methods))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, sigma2_a_vals, width, label='σ²_a', alpha=0.8, color='lightcoral')
    bars2 = ax.bar(x + width/2, sigma2_b_vals, width, label='σ²_b', alpha=0.8, color='lightblue')
    
    ax.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='True σ²_a')
    ax.axhline(y=0.16, color='blue', linestyle='--', alpha=0.7, label='True σ²_b')
    
    ax.set_xlabel('Method')
    ax.set_ylabel('Variance Estimate')
    ax.set_title('Complete Data: Variance Estimates')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Effect correlations (complete data)
    ax = axes[0, 1]
    A_corrs = [complete_results[m]['A_corr'] for m in methods]
    B_corrs = [complete_results[m]['B_corr'] for m in methods]
    
    bars1 = ax.bar(x - width/2, A_corrs, width, label='A correlation', alpha=0.8, color='lightcoral')
    bars2 = ax.bar(x + width/2, B_corrs, width, label='B correlation', alpha=0.8, color='lightblue')
    
    ax.set_xlabel('Method')
    ax.set_ylabel('Correlation with True Effects')
    ax.set_title('Complete Data: Effect Recovery')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    # Plot 3: Missing data variance estimates
    ax = axes[1, 0]
    missing_rates = list(missing_results.keys())
    sigma2_a_missing = [missing_results[mr]['sigma2_a'] for mr in missing_rates]
    sigma2_b_missing = [missing_results[mr]['sigma2_b'] for mr in missing_rates]
    
    ax.plot([r*100 for r in missing_rates], sigma2_a_missing, 'o-', label='σ²_a estimate', color='red', linewidth=2, markersize=8)
    ax.plot([r*100 for r in missing_rates], sigma2_b_missing, 's-', label='σ²_b estimate', color='blue', linewidth=2, markersize=8)
    ax.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='True σ²_a')
    ax.axhline(y=0.16, color='blue', linestyle='--', alpha=0.7, label='True σ²_b')
    
    ax.set_xlabel('Missing Rate (%)')
    ax.set_ylabel('Variance Estimate')
    ax.set_title('Missing Data: Variance Estimates vs Missing Rate')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Missing data effect correlations
    ax = axes[1, 1]
    A_corrs_missing = [missing_results[mr]['A_corr'] for mr in missing_rates]
    B_corrs_missing = [missing_results[mr]['B_corr'] for mr in missing_rates]
    
    ax.plot([r*100 for r in missing_rates], A_corrs_missing, 'o-', label='A correlation', color='red', linewidth=2, markersize=8)
    ax.plot([r*100 for r in missing_rates], B_corrs_missing, 's-', label='B correlation', color='blue', linewidth=2, markersize=8)
    
    ax.set_xlabel('Missing Rate (%)')
    ax.set_ylabel('Correlation with True Effects')
    ax.set_title('Missing Data: Effect Recovery vs Missing Rate')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('results/delta_method_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to results/delta_method_analysis.png")


if __name__ == "__main__":
    print("Testing Delta Method for Row/Column Effects Estimation")
    print("Based on first-order Taylor approximation of probit mean\n")
    
    # Test complete data
    complete_results = test_delta_method_complete_data()
    
    # Test missing data
    missing_results = test_delta_method_missing_data()
    
    # Create visualization
    create_visualization(complete_results, missing_results)
    
    # Summary
    print("\n" + "=" * 60)
    print("DELTA METHOD SUMMARY")
    print("=" * 60)
    
    print("\nKey advantages:")
    print("- No iterative optimization required")
    print("- Handles missing data naturally via Gauss-Seidel")
    print("- Respects probit structure via linearization")
    print("- Optional inverse-variance weighting for stability")
    
    print("\nLimitations:")
    print("- First-order approximation may introduce bias")
    print("- Still depends on quality of fixed effect estimates")
    print("- Gauss-Seidel may not converge with extreme sparsity")
    
    print("\nThis provides a stable middle ground between:")
    print("- Simple residual methods (ignore probit structure)")
    print("- Full MLE/EM (computationally intensive, convergence issues)")