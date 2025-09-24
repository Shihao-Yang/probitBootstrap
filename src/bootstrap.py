"""
Bootstrap Methods for Probit Models with Crossed Random Effects

This module implements parametric and non-parametric bootstrap methods
for uncertainty quantification in probit models with crossed random effects.
"""

import numpy as np
from arc_method import ARCEstimator
from probit_models import simulate_probit_data
import warnings
from joblib import Parallel, delayed
from tqdm import tqdm


class ParametricBootstrap:
    """
    Parametric bootstrap for probit models with crossed random effects.
    
    This resamples from the fitted model to estimate sampling distributions
    of parameter estimates.
    """
    
    def __init__(self, n_bootstrap=1000, n_jobs=1, random_state=None):
        """
        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap samples
        n_jobs : int
            Number of parallel jobs (-1 uses all processors)
        random_state : int, optional
            Random seed for reproducibility
        """
        self.n_bootstrap = n_bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.bootstrap_results = None
        
    def _single_bootstrap(self, X, row_indices, col_indices, 
                         true_beta, true_sigma_A, true_sigma_B, seed):
        """
        Perform a single bootstrap iteration.
        """
        np.random.seed(seed)
        
        n_obs = len(X)
        n_features = X.shape[1]
        n_rows = len(np.unique(row_indices))
        n_cols = len(np.unique(col_indices))
        
        # Generate bootstrap sample
        try:
            X_boot, y_boot, row_boot, col_boot, _ = simulate_probit_data(
                n_obs=n_obs,
                n_rows=n_rows,
                n_cols=n_cols,
                n_features=n_features,
                beta=true_beta,
                sigma_A=true_sigma_A,
                sigma_B=true_sigma_B,
                density=1.0,  # Use all observations
                random_state=seed
            )
            
            # Fit ARC estimator
            arc_boot = ARCEstimator()
            arc_boot.fit(X_boot, y_boot, row_boot, col_boot)
            
            return {
                'beta': arc_boot.beta.copy(),
                'sigma_A_sq': arc_boot.sigma_A_sq,
                'sigma_B_sq': arc_boot.sigma_B_sq,
                'gamma': arc_boot.gamma.copy(),
                'tau_A_sq': arc_boot.tau_A_sq,
                'tau_B_sq': arc_boot.tau_B_sq,
                'converged': True
            }
            
        except Exception as e:
            warnings.warn(f"Bootstrap iteration failed: {str(e)}")
            return {
                'beta': np.full(n_features, np.nan),
                'sigma_A_sq': np.nan,
                'sigma_B_sq': np.nan,
                'gamma': np.full(n_features, np.nan),
                'tau_A_sq': np.nan,
                'tau_B_sq': np.nan,
                'converged': False
            }
            
    def bootstrap(self, arc_estimator, X, y, row_indices, col_indices):
        """
        Perform parametric bootstrap.
        
        Parameters
        ----------
        arc_estimator : ARCEstimator
            Fitted ARC estimator to use for bootstrap data generation
        X : array-like, shape (n_samples, n_features)
            Original covariate matrix
        y : array-like, shape (n_samples,)
            Original response vector
        row_indices : array-like, shape (n_samples,)
            Row indices
        col_indices : array-like, shape (n_samples,)
            Column indices
            
        Returns
        -------
        bootstrap_results : dict
            Dictionary containing bootstrap results
        """
        if not arc_estimator.fitted:
            raise ValueError("ARC estimator must be fitted first")
            
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Parameters for bootstrap data generation
        true_beta = arc_estimator.beta
        true_sigma_A = np.sqrt(arc_estimator.sigma_A_sq)
        true_sigma_B = np.sqrt(arc_estimator.sigma_B_sq)
        
        # Generate random seeds
        if self.random_state is not None:
            np.random.seed(self.random_state)
        seeds = np.random.randint(0, 2**31, self.n_bootstrap)
        
        print(f"Running parametric bootstrap with {self.n_bootstrap} iterations...")
        
        # Parallel bootstrap
        if self.n_jobs == 1:
            # Sequential execution with progress bar
            results = []
            for seed in tqdm(seeds, desc="Bootstrap"):
                result = self._single_bootstrap(
                    X, row_indices, col_indices,
                    true_beta, true_sigma_A, true_sigma_B, seed
                )
                results.append(result)
        else:
            # Parallel execution
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(self._single_bootstrap)(
                    X, row_indices, col_indices,
                    true_beta, true_sigma_A, true_sigma_B, seed
                ) for seed in tqdm(seeds, desc="Bootstrap")
            )
            
        # Organize results
        converged_results = [r for r in results if r['converged']]
        n_converged = len(converged_results)
        
        if n_converged < self.n_bootstrap * 0.5:
            warnings.warn(
                f"Only {n_converged}/{self.n_bootstrap} bootstrap iterations converged"
            )
            
        # Extract parameter arrays
        n_features = len(true_beta)
        beta_boot = np.array([r['beta'] for r in converged_results])
        sigma_A_sq_boot = np.array([r['sigma_A_sq'] for r in converged_results])
        sigma_B_sq_boot = np.array([r['sigma_B_sq'] for r in converged_results])
        
        self.bootstrap_results = {
            'beta': beta_boot,
            'sigma_A_sq': sigma_A_sq_boot,
            'sigma_B_sq': sigma_B_sq_boot,
            'n_converged': n_converged,
            'n_total': self.n_bootstrap,
            'convergence_rate': n_converged / self.n_bootstrap
        }
        
        return self.bootstrap_results
        
    def confidence_intervals(self, alpha=0.05):
        """
        Compute bootstrap confidence intervals.
        
        Parameters
        ----------
        alpha : float
            Significance level (0.05 for 95% CIs)
            
        Returns
        -------
        ci_results : dict
            Confidence intervals for parameters
        """
        if self.bootstrap_results is None:
            raise ValueError("Must run bootstrap first")
            
        lower_pct = 100 * alpha / 2
        upper_pct = 100 * (1 - alpha / 2)
        
        results = {}
        
        # Beta confidence intervals
        beta_boot = self.bootstrap_results['beta']
        beta_ci = np.percentile(beta_boot, [lower_pct, upper_pct], axis=0)
        results['beta'] = {
            'lower': beta_ci[0],
            'upper': beta_ci[1],
            'mean': np.mean(beta_boot, axis=0),
            'std': np.std(beta_boot, axis=0)
        }
        
        # Variance component confidence intervals
        sigma_A_sq_boot = self.bootstrap_results['sigma_A_sq']
        sigma_A_sq_ci = np.percentile(sigma_A_sq_boot, [lower_pct, upper_pct])
        results['sigma_A_sq'] = {
            'lower': sigma_A_sq_ci[0],
            'upper': sigma_A_sq_ci[1],  
            'mean': np.mean(sigma_A_sq_boot),
            'std': np.std(sigma_A_sq_boot)
        }
        
        sigma_B_sq_boot = self.bootstrap_results['sigma_B_sq']
        sigma_B_sq_ci = np.percentile(sigma_B_sq_boot, [lower_pct, upper_pct])
        results['sigma_B_sq'] = {
            'lower': sigma_B_sq_ci[0],
            'upper': sigma_B_sq_ci[1],
            'mean': np.mean(sigma_B_sq_boot),
            'std': np.std(sigma_B_sq_boot)
        }
        
        return results


class PigeonholeBootstrap:
    """
    Pigeonhole (non-parametric) bootstrap for crossed random effects.
    
    This resamples rows and columns independently, as described in
    Owen (2007) "The pigeonhole bootstrap".
    """
    
    def __init__(self, n_bootstrap=1000, n_jobs=1, random_state=None):
        """
        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap samples
        n_jobs : int
            Number of parallel jobs (-1 uses all processors)
        random_state : int, optional
            Random seed for reproducibility
        """
        self.n_bootstrap = n_bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.bootstrap_results = None
        
    def _resample_data(self, X, y, row_indices, col_indices, seed):
        """
        Resample data using pigeonhole bootstrap.
        
        Rows and columns are resampled independently.
        """
        np.random.seed(seed)
        
        unique_rows = np.unique(row_indices)
        unique_cols = np.unique(col_indices)
        
        # Resample rows and columns independently
        boot_rows = np.random.choice(unique_rows, size=len(unique_rows), replace=True)
        boot_cols = np.random.choice(unique_cols, size=len(unique_cols), replace=True)
        
        # Create mapping from original to bootstrap indices
        row_map = {orig: boot for orig, boot in zip(unique_rows, boot_rows)}
        col_map = {orig: boot for orig, boot in zip(unique_cols, boot_cols)}
        
        # Apply mapping to get bootstrap sample
        boot_row_indices = np.array([row_map[r] for r in row_indices])
        boot_col_indices = np.array([col_map[c] for c in col_indices])
        
        return X.copy(), y.copy(), boot_row_indices, boot_col_indices
        
    def _single_bootstrap(self, X, y, row_indices, col_indices, seed):
        """
        Perform a single pigeonhole bootstrap iteration.
        """
        try:
            # Resample data
            X_boot, y_boot, row_boot, col_boot = self._resample_data(
                X, y, row_indices, col_indices, seed
            )
            
            # Fit ARC estimator
            arc_boot = ARCEstimator()
            arc_boot.fit(X_boot, y_boot, row_boot, col_boot)
            
            return {
                'beta': arc_boot.beta.copy(),
                'sigma_A_sq': arc_boot.sigma_A_sq,
                'sigma_B_sq': arc_boot.sigma_B_sq,
                'gamma': arc_boot.gamma.copy(),
                'tau_A_sq': arc_boot.tau_A_sq,
                'tau_B_sq': arc_boot.tau_B_sq,
                'converged': True
            }
            
        except Exception as e:
            warnings.warn(f"Bootstrap iteration failed: {str(e)}")
            n_features = X.shape[1]
            return {
                'beta': np.full(n_features, np.nan),
                'sigma_A_sq': np.nan,
                'sigma_B_sq': np.nan,
                'gamma': np.full(n_features, np.nan),
                'tau_A_sq': np.nan,
                'tau_B_sq': np.nan,
                'converged': False
            }
            
    def bootstrap(self, X, y, row_indices, col_indices):
        """
        Perform pigeonhole bootstrap.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Covariate matrix
        y : array-like, shape (n_samples,)
            Response vector
        row_indices : array-like, shape (n_samples,)
            Row indices
        col_indices : array-like, shape (n_samples,)
            Column indices
            
        Returns
        -------
        bootstrap_results : dict
            Dictionary containing bootstrap results
        """
        X = np.asarray(X)
        y = np.asarray(y)
        row_indices = np.asarray(row_indices)
        col_indices = np.asarray(col_indices)
        
        # Generate random seeds
        if self.random_state is not None:
            np.random.seed(self.random_state)
        seeds = np.random.randint(0, 2**31, self.n_bootstrap)
        
        print(f"Running pigeonhole bootstrap with {self.n_bootstrap} iterations...")
        
        # Parallel bootstrap
        if self.n_jobs == 1:
            # Sequential execution with progress bar
            results = []
            for seed in tqdm(seeds, desc="Bootstrap"):
                result = self._single_bootstrap(X, y, row_indices, col_indices, seed)
                results.append(result)
        else:
            # Parallel execution
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(self._single_bootstrap)(X, y, row_indices, col_indices, seed)
                for seed in tqdm(seeds, desc="Bootstrap")
            )
            
        # Organize results
        converged_results = [r for r in results if r['converged']]
        n_converged = len(converged_results)
        
        if n_converged < self.n_bootstrap * 0.5:
            warnings.warn(
                f"Only {n_converged}/{self.n_bootstrap} bootstrap iterations converged"
            )
            
        # Extract parameter arrays
        n_features = X.shape[1]
        beta_boot = np.array([r['beta'] for r in converged_results])
        sigma_A_sq_boot = np.array([r['sigma_A_sq'] for r in converged_results])
        sigma_B_sq_boot = np.array([r['sigma_B_sq'] for r in converged_results])
        
        self.bootstrap_results = {
            'beta': beta_boot,
            'sigma_A_sq': sigma_A_sq_boot,
            'sigma_B_sq': sigma_B_sq_boot,
            'n_converged': n_converged,
            'n_total': self.n_bootstrap,
            'convergence_rate': n_converged / self.n_bootstrap
        }
        
        return self.bootstrap_results
        
    def confidence_intervals(self, alpha=0.05):
        """
        Compute bootstrap confidence intervals.
        
        Parameters
        ----------
        alpha : float
            Significance level (0.05 for 95% CIs)
            
        Returns
        -------
        ci_results : dict
            Confidence intervals for parameters
        """
        if self.bootstrap_results is None:
            raise ValueError("Must run bootstrap first")
            
        lower_pct = 100 * alpha / 2
        upper_pct = 100 * (1 - alpha / 2)
        
        results = {}
        
        # Beta confidence intervals
        beta_boot = self.bootstrap_results['beta']
        beta_ci = np.percentile(beta_boot, [lower_pct, upper_pct], axis=0)
        results['beta'] = {
            'lower': beta_ci[0],
            'upper': beta_ci[1],
            'mean': np.mean(beta_boot, axis=0),
            'std': np.std(beta_boot, axis=0)
        }
        
        # Variance component confidence intervals
        sigma_A_sq_boot = self.bootstrap_results['sigma_A_sq']
        sigma_A_sq_ci = np.percentile(sigma_A_sq_boot, [lower_pct, upper_pct])
        results['sigma_A_sq'] = {
            'lower': sigma_A_sq_ci[0],
            'upper': sigma_A_sq_ci[1],
            'mean': np.mean(sigma_A_sq_boot),
            'std': np.std(sigma_A_sq_boot)
        }
        
        sigma_B_sq_boot = self.bootstrap_results['sigma_B_sq']
        sigma_B_sq_ci = np.percentile(sigma_B_sq_boot, [lower_pct, upper_pct])
        results['sigma_B_sq'] = {
            'lower': sigma_B_sq_ci[0],
            'upper': sigma_B_sq_ci[1],
            'mean': np.mean(sigma_B_sq_boot),
            'std': np.std(sigma_B_sq_boot)
        }
        
        return results