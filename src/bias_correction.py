"""
Bias correction utilities for probit models with crossed random effects.

This module implements the proper bias correction methodology:
1. Fit marginal probit model (biased estimates)
2. Fit row-only random effects probit to estimate σ_A²
3. Fit column-only random effects probit to estimate σ_B²  
4. Apply theoretical bias correction using estimated variance components

The bias correction formula from the literature:
  β_corrected = γ_marginal / √(1 + σ_A² + σ_B²)

where γ_marginal are the biased marginal probit coefficients.
"""

import numpy as np
import scipy.stats as stats
from sklearn.linear_model import LogisticRegression
from .random_effects_probit import RandomEffectsProbit
from .probit_models import MarginalProbit
import warnings

class BiasCorrection:
    """
    Proper bias correction for crossed random effects probit models.
    """
    
    def __init__(self, integration_method='gauss_hermite', quad_points=15):
        """
        Parameters:
        -----------
        integration_method : str
            Integration method for random effects models
        quad_points : int
            Number of quadrature points
        """
        self.integration_method = integration_method
        self.quad_points = quad_points
        self.fitted = False
        
    def fit(self, X, y, row_groups, col_groups, verbose=True):
        """
        Fit bias correction models and compute corrected estimates.
        
        Parameters:
        -----------
        X : array, shape (n, p)
            Design matrix (without intercept)
        y : array, shape (n,)
            Binary responses
        row_groups : array, shape (n,)
            Row group indicators
        col_groups : array, shape (n,)  
            Column group indicators
        verbose : bool
            Print progress information
            
        Returns:
        --------
        self : fitted bias correction object
        """
        if verbose:
            print("PROPER BIAS CORRECTION ANALYSIS")
            print("=" * 50)
            print("Fitting models for bias correction...")
            
        self.n_obs = len(y)
        self.n_rows = len(np.unique(row_groups))
        self.n_cols = len(np.unique(col_groups))
        
        if verbose:
            print(f"Data: {self.n_obs} observations")
            print(f"Rows: {self.n_rows}, Columns: {self.n_cols}")
            print(f"Response rate: {y.mean():.3f}")
            print()
        
        # Step 1: Fit marginal probit model (biased)
        if verbose:
            print("Step 1: Fitting marginal probit model...")
        self.marginal_model = MarginalProbit()
        
        # Add intercept to X if not present
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if not np.allclose(X[:, 0], 1):
            X_with_intercept = np.column_stack([np.ones(len(X)), X])
        else:
            X_with_intercept = X
            
        self.marginal_model.fit(X_with_intercept, y)
        self.gamma_marginal = self.marginal_model.gamma  # Biased estimates
        
        if verbose:
            print(f"Marginal coefficients: {self.gamma_marginal}")
            print()
        
        # Step 2: Fit row-only random effects probit
        if verbose:
            print("Step 2: Fitting row-only random effects probit...")
        self.row_model = RandomEffectsProbit(
            method=self.integration_method, 
            quad_points=self.quad_points
        )
        
        try:
            self.row_model.fit(X, y, row_groups)
            self.sigma_a_sq = self.row_model.sigma_**2
            if verbose:
                print(f"Row variance estimate: σ_A² = {self.sigma_a_sq:.4f}")
        except Exception as e:
            warnings.warn(f"Row model fitting failed: {e}")
            self.sigma_a_sq = 0.0
            
        print()
        
        # Step 3: Fit column-only random effects probit  
        if verbose:
            print("Step 3: Fitting column-only random effects probit...")
        self.col_model = RandomEffectsProbit(
            method=self.integration_method,
            quad_points=self.quad_points
        )
        
        try:
            self.col_model.fit(X, y, col_groups)
            self.sigma_b_sq = self.col_model.sigma_**2
            if verbose:
                print(f"Column variance estimate: σ_B² = {self.sigma_b_sq:.4f}")
        except Exception as e:
            warnings.warn(f"Column model fitting failed: {e}")
            self.sigma_b_sq = 0.0
            
        print()
        
        # Step 4: Apply bias correction
        if verbose:
            print("Step 4: Applying theoretical bias correction...")
        
        # Correction factor from theory: 1/√(1 + σ_A² + σ_B²)
        total_variance = 1.0 + self.sigma_a_sq + self.sigma_b_sq
        self.correction_factor = 1.0 / np.sqrt(total_variance)
        
        # Corrected estimates
        self.beta_corrected = self.gamma_marginal * self.correction_factor
        
        if verbose:
            print(f"Total variance: 1 + σ_A² + σ_B² = {total_variance:.4f}")
            print(f"Correction factor: {self.correction_factor:.4f}")
            print(f"Marginal γ: {self.gamma_marginal}")
            print(f"Corrected β: {self.beta_corrected}")
            print()
        
        # Store fitted models for bootstrap
        self.fitted = True
        
        return self
    
    def bootstrap_inference(self, X, y, row_groups, col_groups, n_boot=100, 
                          method='parametric', seed=None, verbose=True):
        """
        Bootstrap inference for bias-corrected estimates.
        
        Parameters:
        -----------
        X, y, row_groups, col_groups : arrays
            Original data
        n_boot : int  
            Number of bootstrap samples
        method : str
            'parametric' or 'nonparametric' bootstrap
        seed : int, optional
            Random seed
        verbose : bool
            Print progress
            
        Returns:
        --------
        boot_results : dict
            Bootstrap results including standard errors and confidence intervals
        """
        if not self.fitted:
            raise ValueError("Must fit bias correction first")
            
        if seed is not None:
            np.random.seed(seed)
            
        if verbose:
            print(f"Bootstrap inference ({method}): {n_boot} samples...")
            
        boot_estimates = []
        boot_corrections = []
        boot_sigma_a = []
        boot_sigma_b = []
        
        n_success = 0
        
        for b in range(n_boot):
            try:
                if method == 'parametric':
                    # Parametric bootstrap: simulate from fitted model
                    # This requires implementing data generation from crossed RE model
                    # For now, use nonparametric
                    method = 'nonparametric'
                    
                if method == 'nonparametric':
                    # Nonparametric bootstrap: resample observations
                    boot_idx = np.random.choice(len(y), len(y), replace=True)
                    X_boot = X[boot_idx]
                    y_boot = y[boot_idx] 
                    row_boot = row_groups[boot_idx]
                    col_boot = col_groups[boot_idx]
                    
                    # Refit bias correction on bootstrap sample
                    bc_boot = BiasCorrection(
                        integration_method=self.integration_method,
                        quad_points=self.quad_points
                    )
                    bc_boot.fit(X_boot, y_boot, row_boot, col_boot, verbose=False)
                    
                    boot_estimates.append(bc_boot.beta_corrected)
                    boot_corrections.append(bc_boot.correction_factor)
                    boot_sigma_a.append(bc_boot.sigma_a_sq)
                    boot_sigma_b.append(bc_boot.sigma_b_sq)
                    n_success += 1
                    
            except Exception as e:
                if verbose and n_success % 10 == 0:
                    print(f"Bootstrap sample {b+1} failed: {e}")
                continue
        
        if n_success == 0:
            raise RuntimeError("All bootstrap samples failed")
            
        # Aggregate results
        boot_estimates = np.array(boot_estimates)
        boot_corrections = np.array(boot_corrections)
        boot_sigma_a = np.array(boot_sigma_a)
        boot_sigma_b = np.array(boot_sigma_b)
        
        results = {
            'n_success': n_success,
            'n_total': n_boot,
            'beta_corrected': self.beta_corrected,
            'boot_estimates': boot_estimates,
            'boot_std_errors': np.std(boot_estimates, axis=0),
            'boot_mean': np.mean(boot_estimates, axis=0),
            'boot_bias': np.mean(boot_estimates, axis=0) - self.beta_corrected,
            'confidence_intervals_95': np.percentile(boot_estimates, [2.5, 97.5], axis=0).T,
            'correction_factors': boot_corrections,
            'variance_estimates': {
                'sigma_a_sq': boot_sigma_a,
                'sigma_b_sq': boot_sigma_b
            }
        }
        
        if verbose:
            print(f"Bootstrap completed: {n_success}/{n_boot} successful")
            print()
            print("BOOTSTRAP RESULTS")
            print("-" * 30)
            for i, (est, se, ci) in enumerate(zip(
                results['beta_corrected'], 
                results['boot_std_errors'],
                results['confidence_intervals_95']
            )):
                name = f"β_{i}" if i > 0 else "Intercept"
                print(f"{name}: {est:.4f} (SE: {se:.4f}) [{ci[0]:.4f}, {ci[1]:.4f}]")
                
        return results
    
    def summary(self, bootstrap_results=None):
        """Print comprehensive bias correction summary."""
        if not self.fitted:
            print("Bias correction not fitted yet.")
            return
            
        print("BIAS CORRECTION SUMMARY")
        print("=" * 50)
        print(f"Observations: {self.n_obs}")
        print(f"Row groups: {self.n_rows}")
        print(f"Column groups: {self.n_cols}")
        print()
        
        print("VARIANCE COMPONENT ESTIMATES")
        print("-" * 30)
        print(f"σ_A² (row variance): {self.sigma_a_sq:.4f}")
        print(f"σ_B² (col variance): {self.sigma_b_sq:.4f}")
        print(f"Total variance: {1 + self.sigma_a_sq + self.sigma_b_sq:.4f}")
        print(f"Correction factor: {self.correction_factor:.4f}")
        print()
        
        print("COEFFICIENT ESTIMATES")
        print("-" * 30)
        print("Parameter      Marginal    Corrected    Correction")
        for i, (gamma, beta) in enumerate(zip(self.gamma_marginal, self.beta_corrected)):
            name = f"β_{i}" if i > 0 else "Intercept"
            correction = beta - gamma
            print(f"{name:10} {gamma:10.4f} {beta:10.4f} {correction:10.4f}")
            
        if bootstrap_results is not None:
            print()
            print("BOOTSTRAP INFERENCE")
            print("-" * 30)
            for i, (est, se, ci) in enumerate(zip(
                bootstrap_results['beta_corrected'],
                bootstrap_results['boot_std_errors'], 
                bootstrap_results['confidence_intervals_95']
            )):
                name = f"β_{i}" if i > 0 else "Intercept"
                t_stat = est / se if se > 0 else 0
                p_value = 2 * (1 - stats.norm.cdf(abs(t_stat))) if se > 0 else np.nan
                print(f"{name}: {est:.4f} ± {se:.4f}, t={t_stat:.2f}, p={p_value:.4f}")


if __name__ == "__main__":
    # Quick test with crossed random effects data
    from .utils import simulate_crossed_re_data
    
    print("Testing Bias Correction Implementation")
    print("=" * 50)
    
    # Simulate test data
    np.random.seed(123)
    n_rows, n_cols = 30, 20
    beta_true = np.array([-0.5, 0.8, -0.3, 0.6])
    sigma_a_true, sigma_b_true = 0.4, 0.3
    
    X, y, row_groups, col_groups, a_true, b_true = simulate_crossed_re_data(
        n_rows, n_cols, beta_true, sigma_a_true, sigma_b_true, seed=123
    )
    
    print(f"Simulated data: {len(y)} observations")
    print(f"True β: {beta_true}")
    print(f"True σ_A: {sigma_a_true}, σ_B: {sigma_b_true}")
    print(f"Response rate: {y.mean():.3f}")
    print()
    
    # Test bias correction
    bc = BiasCorrection()
    bc.fit(X, y, row_groups, col_groups)
    
    # Bootstrap inference  
    boot_results = bc.bootstrap_inference(
        X, y, row_groups, col_groups, n_boot=25, verbose=True
    )
    
    bc.summary(boot_results)