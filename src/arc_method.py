"""
All-Row-Column (ARC) Method for Scalable Probit Estimation

This module implements the ARC composite likelihood approach for scalable
estimation of probit models with crossed random effects, achieving O(N)
computational complexity.

Based on the paper:
"Scalable Composite Likelihood Estimation of Probit Models with Crossed Random Effects"
by Bellio, Ghosh, Owen, and Varin (2024)
"""

import numpy as np
import scipy.stats as stats
from scipy.optimize import minimize_scalar, minimize
from scipy.special import ndtr  # Standard normal CDF
from scipy import integrate
import warnings
from probit_models import MarginalProbit


class ARCEstimator:
    """
    All-Row-Column (ARC) estimator for probit models with crossed random effects.
    
    The ARC method uses three misspecified probit models:
    1. All model: Marginal probit ignoring all random effects
    2. Row model: Hierarchical probit with row effects only
    3. Column model: Hierarchical probit with column effects only
    
    This achieves O(N) computational complexity instead of O(N^(3/2)).
    """
    
    def __init__(self, quad_points=None):
        """
        Parameters
        ----------
        quad_points : int or None
            Number of quadrature points for numerical integration.
            If None, uses adaptive rule based on data size.
        """
        self.quad_points = quad_points
        self.fitted = False
        
        # Parameter estimates
        self.gamma = None      # From "all" model
        self.tau_A_sq = None   # From "row" model
        self.tau_B_sq = None   # From "column" model
        
        # Original parameterization
        self.beta = None
        self.sigma_A_sq = None
        self.sigma_B_sq = None
        
        # Store intermediate results
        self.all_model = None
        self.gamma_A = None
        self.gamma_B = None
        
    def _get_quad_points(self, n_groups):
        """
        Determine number of quadrature points based on data size.
        
        Following the paper's recommendation:
        k(R) = ceil(1.5 * log2(R) - 2)
        """
        if self.quad_points is not None:
            return self.quad_points
            
        return max(5, int(np.ceil(1.5 * np.log2(n_groups) - 2)))
        
    def _adaptive_quad(self, func, n_points=None):
        """
        Adaptive Gaussian quadrature for univariate integrals.
        
        Parameters
        ----------
        func : callable
            Function to integrate (should accept array input)
        n_points : int, optional
            Number of quadrature points
            
        Returns
        -------
        float
            Approximated integral value
        """
        if n_points is None:
            n_points = 20  # Default
            
        # Gauss-Hermite quadrature points and weights
        points, weights = np.polynomial.hermite.hermgauss(n_points)
        
        # Transform from standard form
        points = points * np.sqrt(2)
        weights = weights / np.sqrt(np.pi)
        
        # Evaluate function at quadrature points
        func_vals = func(points)
        
        # Compute integral
        integral = np.sum(weights * func_vals)
        
        return integral
        
    def fit_all_model(self, X, y):
        """
        Fit the "all" model (marginal probit ignoring random effects).
        
        This estimates γ = β / sqrt(1 + σ_A^2 + σ_B^2)
        """
        self.all_model = MarginalProbit()
        self.all_model.fit(X, y)
        self.gamma = self.all_model.gamma.copy()
        
        return self.gamma
        
    def fit_row_model(self, X, y, row_indices):
        """
        Fit the row-wise hierarchical model to estimate τ_A^2.
        
        This model has structure:
        P(Y_ij = 1 | u_i) = Φ(x_ij^T γ_A + u_i)
        
        where u_i ~ N(0, τ_A^2) and γ_A = γ * sqrt(1 + τ_A^2)
        """
        unique_rows = np.unique(row_indices)
        n_rows = len(unique_rows)
        n_quad = self._get_quad_points(n_rows)
        
        def row_log_likelihood(tau_A_sq):
            """Log-likelihood for row model given τ_A^2."""
            if tau_A_sq <= 0:
                return -np.inf
                
            tau_A = np.sqrt(tau_A_sq)
            gamma_A = self.gamma * np.sqrt(1 + tau_A_sq)
            
            total_ll = 0.0
            
            for row_id in unique_rows:
                # Data for this row
                row_mask = (row_indices == row_id)
                X_row = X[row_mask]
                y_row = y[row_mask]
                
                if len(y_row) <= 1:
                    # Single observation doesn't contribute to τ estimation
                    continue
                    
                def integrand(u):
                    """Integrand for this row."""
                    eta = X_row @ gamma_A + u
                    eta = np.clip(eta, -10, 10)  # Numerical stability
                    
                    probs = ndtr(eta)
                    probs = np.clip(probs, 1e-10, 1 - 1e-10)
                    
                    ll_contrib = np.sum(
                        y_row * np.log(probs) + (1 - y_row) * np.log(1 - probs)
                    )
                    
                    # Include normal density for u
                    return np.exp(ll_contrib) * stats.norm.pdf(u, 0, tau_A)
                
                # Numerical integration
                try:
                    integral = self._adaptive_quad(integrand, n_quad)
                    if integral > 0:
                        total_ll += np.log(integral)
                    else:
                        total_ll += -1e6  # Penalty for invalid integral
                except:
                    total_ll += -1e6
                    
            return total_ll
            
        # Optimize τ_A^2
        result = minimize_scalar(
            lambda x: -row_log_likelihood(x),
            bounds=(1e-6, 0.9),  # Reduced upper bound to avoid conversion issues
            method='bounded'
        )
        
        self.tau_A_sq = result.x
        self.gamma_A = self.gamma * np.sqrt(1 + self.tau_A_sq)
        
        return self.tau_A_sq
        
    def fit_column_model(self, X, y, col_indices):
        """
        Fit the column-wise hierarchical model to estimate τ_B^2.
        
        Similar to row model but for column effects.
        """
        unique_cols = np.unique(col_indices)
        n_cols = len(unique_cols)
        n_quad = self._get_quad_points(n_cols)
        
        def col_log_likelihood(tau_B_sq):
            """Log-likelihood for column model given τ_B^2."""
            if tau_B_sq <= 0:
                return -np.inf
                
            tau_B = np.sqrt(tau_B_sq)
            gamma_B = self.gamma * np.sqrt(1 + tau_B_sq)
            
            total_ll = 0.0
            
            for col_id in unique_cols:
                # Data for this column
                col_mask = (col_indices == col_id)
                X_col = X[col_mask]
                y_col = y[col_mask]
                
                if len(y_col) <= 1:
                    # Single observation doesn't contribute to τ estimation
                    continue
                    
                def integrand(v):
                    """Integrand for this column."""
                    eta = X_col @ gamma_B + v
                    eta = np.clip(eta, -10, 10)  # Numerical stability
                    
                    probs = ndtr(eta)
                    probs = np.clip(probs, 1e-10, 1 - 1e-10)
                    
                    ll_contrib = np.sum(
                        y_col * np.log(probs) + (1 - y_col) * np.log(1 - probs)
                    )
                    
                    # Include normal density for v
                    return np.exp(ll_contrib) * stats.norm.pdf(v, 0, tau_B)
                
                # Numerical integration
                try:
                    integral = self._adaptive_quad(integrand, n_quad)
                    if integral > 0:
                        total_ll += np.log(integral)
                    else:
                        total_ll += -1e6  # Penalty for invalid integral
                except:
                    total_ll += -1e6
                    
            return total_ll
            
        # Optimize τ_B^2
        result = minimize_scalar(
            lambda x: -col_log_likelihood(x),
            bounds=(1e-6, 0.9),  # Reduced upper bound to avoid conversion issues
            method='bounded'
        )
        
        self.tau_B_sq = result.x
        self.gamma_B = self.gamma * np.sqrt(1 + self.tau_B_sq)
        
        return self.tau_B_sq
        
    def _convert_parameters(self):
        """
        Convert from ARC parameterization (γ, τ_A^2, τ_B^2) 
        to original parameterization (β, σ_A^2, σ_B^2).
        """
        if self.tau_A_sq * self.tau_B_sq >= 1:
            warnings.warn(
                "Parameter conversion constraint violated: τ_A^2 * τ_B^2 >= 1. "
                "Setting variance components to zero."
            )
            self.sigma_A_sq = 0.0
            self.sigma_B_sq = 0.0
            self.beta = self.gamma.copy()
            return
            
        # Convert variance components
        denominator = 1 - self.tau_A_sq * self.tau_B_sq
        self.sigma_A_sq = self.tau_A_sq * (1 + self.tau_B_sq) / denominator
        self.sigma_B_sq = self.tau_B_sq * (1 + self.tau_A_sq) / denominator
        
        # Convert regression coefficients
        scale_factor = np.sqrt(1 + self.sigma_A_sq + self.sigma_B_sq)
        self.beta = self.gamma * scale_factor
        
    def fit(self, X, y, row_indices, col_indices):
        """
        Fit the ARC estimator.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Covariate matrix (should include intercept)
        y : array-like, shape (n_samples,)
            Binary response vector
        row_indices : array-like, shape (n_samples,)
            Row indices for crossed structure
        col_indices : array-like, shape (n_samples,)
            Column indices for crossed structure
            
        Returns
        -------
        self : ARCEstimator
            Fitted estimator
        """
        X = np.asarray(X)
        y = np.asarray(y)
        row_indices = np.asarray(row_indices)
        col_indices = np.asarray(col_indices)
        
        print("Fitting ARC estimator...")
        
        # Step 1: Fit marginal "all" model
        print("  Step 1: Fitting marginal model...")
        self.fit_all_model(X, y)
        print(f"    γ estimate: {self.gamma}")
        
        # Step 2: Fit row-wise model
        print("  Step 2: Fitting row-wise model...")
        self.fit_row_model(X, y, row_indices)
        print(f"    τ_A^2 estimate: {self.tau_A_sq:.6f}")
        
        # Step 3: Fit column-wise model
        print("  Step 3: Fitting column-wise model...")
        self.fit_column_model(X, y, col_indices)
        print(f"    τ_B^2 estimate: {self.tau_B_sq:.6f}")
        
        # Step 4: Convert to original parameterization
        print("  Step 4: Converting parameters...")
        self._convert_parameters()
        
        self.fitted = True
        
        print("ARC estimation complete!")
        print(f"  β estimate: {self.beta}")
        print(f"  σ_A^2 estimate: {self.sigma_A_sq:.6f}")
        print(f"  σ_B^2 estimate: {self.sigma_B_sq:.6f}")
        
        return self
        
    def predict_proba(self, X, row_indices=None, col_indices=None, 
                     include_random_effects=False):
        """
        Predict probabilities.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Covariate matrix
        row_indices : array-like, optional
            Row indices (ignored if include_random_effects=False)
        col_indices : array-like, optional
            Column indices (ignored if include_random_effects=False)
        include_random_effects : bool
            Whether to include random effects in prediction
            
        Returns
        -------
        proba : ndarray, shape (n_samples,)
            Predicted probabilities
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
            
        X = np.asarray(X)
        
        if include_random_effects:
            raise NotImplementedError(
                "Prediction with random effects not yet implemented"
            )
        else:
            # Marginal prediction using γ
            eta = X @ self.gamma
            return ndtr(eta)
            
    def predict(self, X, row_indices=None, col_indices=None,
               include_random_effects=False, threshold=0.5):
        """Make binary predictions."""
        proba = self.predict_proba(
            X, row_indices, col_indices, include_random_effects
        )
        return (proba >= threshold).astype(int)


def compute_sandwich_variance(arc_estimator, X, y, row_indices, col_indices):
    """
    Compute sandwich variance estimator for ARC method.
    
    This implements the two-way cluster-robust sandwich estimator
    from Section 3.2 of the paper.
    
    Parameters
    ----------
    arc_estimator : ARCEstimator
        Fitted ARC estimator
    X : array-like, shape (n_samples, n_features)
        Covariate matrix
    y : array-like, shape (n_samples,)
        Binary response vector
    row_indices : array-like, shape (n_samples,)
        Row indices
    col_indices : array-like, shape (n_samples,)
        Column indices
        
    Returns
    -------
    var_gamma : ndarray, shape (n_features, n_features)
        Variance matrix for γ estimates
    var_beta : ndarray, shape (n_features, n_features)
        Variance matrix for β estimates
    """
    if not arc_estimator.fitted:
        raise ValueError("Estimator must be fitted first")
        
    X = np.asarray(X)
    y = np.asarray(y)
    gamma = arc_estimator.gamma
    
    # Compute individual scores
    eta = X @ gamma
    eta = np.clip(eta, -10, 10)
    
    phi_eta = stats.norm.pdf(eta)
    Phi_eta = ndtr(eta)
    Phi_eta = np.clip(Phi_eta, 1e-10, 1 - 1e-10)
    
    # Score contributions
    score_contrib = (y - Phi_eta) * phi_eta / (Phi_eta * (1 - Phi_eta))
    individual_scores = score_contrib[:, np.newaxis] * X
    
    # Observed information (bread matrix)
    weights = phi_eta * (
        (y - Phi_eta) * eta + phi_eta
    ) / (Phi_eta * (1 - Phi_eta))
    
    J_all = X.T @ np.diag(weights) @ X
    
    # Variance components (filling matrix)
    # Group scores by row and column
    unique_rows = np.unique(row_indices)
    unique_cols = np.unique(col_indices)
    
    # Row-clustered scores
    V_A = np.zeros((X.shape[1], X.shape[1]))
    for row_id in unique_rows:
        row_mask = (row_indices == row_id)
        row_score = np.sum(individual_scores[row_mask], axis=0)
        V_A += np.outer(row_score, row_score)
        
    # Column-clustered scores
    V_B = np.zeros((X.shape[1], X.shape[1]))
    for col_id in unique_cols:
        col_mask = (col_indices == col_id)
        col_score = np.sum(individual_scores[col_mask], axis=0)
        V_B += np.outer(col_score, col_score)
        
    # Individual scores (intersection term)
    V_AB = np.sum([np.outer(score, score) for score in individual_scores], axis=0)
    
    # Two-way cluster variance
    V_all = V_A + V_B - V_AB
    
    # Sandwich variance for γ
    try:
        J_all_inv = np.linalg.inv(-J_all)
        var_gamma = J_all_inv @ V_all @ J_all_inv
    except np.linalg.LinAlgError:
        J_all_inv = np.linalg.pinv(-J_all)
        var_gamma = J_all_inv @ V_all @ J_all_inv
        
    # Variance for β (approximate transformation)
    scale_factor = 1 + arc_estimator.sigma_A_sq + arc_estimator.sigma_B_sq
    var_beta = scale_factor * var_gamma
    
    return var_gamma, var_beta