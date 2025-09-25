"""
Probit Models with Crossed Random Effects

This module implements probit models for binary response data with crossed
random effects, following the standard formulation:

P(Y_ij = 1 | a, b) = Φ(x_ij^T β + a_i + b_j)

where:
- Y_ij ∈ {0,1} is the binary response
- x_ij are covariates
- a_i ~ N(0, σ_A^2) are row random effects  
- b_j ~ N(0, σ_B^2) are column random effects
- Φ is the standard normal CDF
"""

import numpy as np
import scipy.stats as stats
from scipy.optimize import minimize
from scipy.special import ndtr  # Standard normal CDF
import warnings


class ProbitCrossedRandomEffects:
    """
    Probit model with crossed random effects.
    
    This class implements the traditional probit model with crossed random
    effects structure, primarily for comparison with the ARC method.
    """
    
    def __init__(self):
        self.beta = None
        self.sigma_A = None
        self.sigma_B = None
        self.fitted = False
        
    def log_likelihood(self, params, X, y, row_indices, col_indices):
        """
        Compute log-likelihood for the probit model with crossed random effects.
        
        Note: This is computationally expensive and not scalable for large datasets.
        The likelihood involves an (R+C)-dimensional integral.
        """
        p = X.shape[1]
        beta = params[:p]
        sigma_A = np.exp(params[p])      # Log parameterization for positivity
        sigma_B = np.exp(params[p + 1])  # Log parameterization for positivity
        
        # This is a placeholder - actual implementation would require
        # high-dimensional numerical integration
        warnings.warn(
            "Full likelihood computation not implemented - use ARC method instead"
        )
        return -np.inf
        
    def fit(self, X, y, row_indices, col_indices):
        """
        Fit the probit model with crossed random effects.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Covariate matrix
        y : array-like, shape (n_samples,)
            Binary response vector
        row_indices : array-like, shape (n_samples,)
            Row indices for crossed structure
        col_indices : array-like, shape (n_samples,)
            Column indices for crossed structure
        """
        raise NotImplementedError(
            "Direct fitting not implemented due to computational complexity. "
            "Use ARC method from arc_method.py instead."
        )


class MarginalProbit:
    """
    Marginal probit model that ignores random effects.
    
    This model fits:
    P(Y_ij = 1) = Φ(x_ij^T γ)
    
    where γ = β / sqrt(1 + σ_A^2 + σ_B^2)
    """
    
    def __init__(self):
        self.gamma = None
        self.fitted = False
        
    def log_likelihood(self, gamma, X, y):
        """Compute log-likelihood for marginal probit model."""
        eta = X @ gamma
        # Avoid numerical issues
        eta = np.clip(eta, -10, 10)
        
        ll = np.sum(y * np.log(ndtr(eta)) + (1 - y) * np.log(ndtr(-eta)))
        return ll
        
    def score(self, gamma, X, y):
        """Compute score function (gradient of log-likelihood)."""
        eta = X @ gamma
        eta = np.clip(eta, -10, 10)
        
        phi_eta = stats.norm.pdf(eta)
        Phi_eta = ndtr(eta)
        
        # Avoid division by zero
        Phi_eta = np.clip(Phi_eta, 1e-8, 1 - 1e-8)
        
        score_contrib = (y - Phi_eta) * phi_eta / (Phi_eta * (1 - Phi_eta))
        score = X.T @ score_contrib
        
        return score
        
    def hessian(self, gamma, X, y):
        """Compute Hessian matrix (second derivatives)."""
        eta = X @ gamma
        eta = np.clip(eta, -10, 10)
        
        phi_eta = stats.norm.pdf(eta)
        Phi_eta = ndtr(eta)
        
        # Avoid numerical issues
        Phi_eta = np.clip(Phi_eta, 1e-8, 1 - 1e-8)
        
        # Second derivative weights
        weights = phi_eta * (
            (y - Phi_eta) * eta + phi_eta
        ) / (Phi_eta * (1 - Phi_eta))
        
        # Weight matrix
        W = np.diag(weights)
        hessian = -X.T @ W @ X
        
        return hessian
        
    def fit(self, X, y, max_iter=100, tol=1e-6):
        """
        Fit marginal probit model using Newton-Raphson.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Design matrix
        y : array-like, shape (n_samples,)
            Binary response vector
        max_iter : int
            Maximum number of iterations
        tol : float
            Convergence tolerance
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Ensure correct shapes
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = y.flatten()
        
        # Initialize with OLS estimate
        y_centered = (y - 0.5).reshape(-1, 1)
        self.gamma = np.linalg.lstsq(X, y_centered, rcond=None)[0].flatten()
        
        for i in range(max_iter):
            score = self.score(self.gamma, X, y)
            hessian = self.hessian(self.gamma, X, y)
            
            try:
                delta = np.linalg.solve(-hessian, score)
            except np.linalg.LinAlgError:
                # Use pseudo-inverse if singular
                delta = -np.linalg.pinv(hessian) @ score
                
            self.gamma += delta
            
            if np.linalg.norm(delta) < tol:
                break
                
        self.fitted = True
        return self
        
    def predict_proba(self, X):
        """Predict probabilities."""
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
            
        eta = X @ self.gamma
        return ndtr(eta)
        
    def predict(self, X, threshold=0.5):
        """Make binary predictions."""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


class HierarchicalProbit:
    """
    Hierarchical probit model for either row-wise or column-wise structure.
    
    This is used as a component in the ARC method for estimating variance components.
    """
    
    def __init__(self, effect_type='row'):
        """
        Parameters
        ----------
        effect_type : str, {'row', 'column'}
            Type of random effect structure
        """
        self.effect_type = effect_type
        self.gamma = None
        self.tau_sq = None
        self.fitted = False
        
    def fit(self, X, y, group_indices, gamma_fixed=None):
        """
        Fit hierarchical probit model.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Covariate matrix
        y : array-like, shape (n_samples,)
            Binary response vector
        group_indices : array-like, shape (n_samples,)
            Group indices (row or column IDs)
        gamma_fixed : array-like, optional
            Fixed value of gamma (from marginal fit)
        """
        # Implementation would involve numerical integration
        # This is a placeholder for the hierarchical probit fitting
        raise NotImplementedError(
            "Hierarchical probit fitting requires numerical integration. "
            "See ARC implementation in arc_method.py"
        )


def simulate_probit_data(n_obs, n_rows, n_cols, n_features, 
                        beta, sigma_A, sigma_B, 
                        density=0.1, random_state=None):
    """
    Simulate data from probit model with crossed random effects.
    
    Parameters
    ----------
    n_obs : int
        Number of observations
    n_rows : int
        Number of row effects
    n_cols : int
        Number of column effects
    n_features : int
        Number of covariates (including intercept)
    beta : array-like, shape (n_features,)
        True regression coefficients
    sigma_A : float
        Standard deviation of row random effects
    sigma_B : float
        Standard deviation of column random effects
    density : float
        Density of observed entries (for sparse sampling)
    random_state : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    X : ndarray, shape (n_obs, n_features)
        Covariate matrix
    y : ndarray, shape (n_obs,)
        Binary response vector
    row_indices : ndarray, shape (n_obs,)
        Row indices
    col_indices : ndarray, shape (n_obs,)
        Column indices
    true_effects : dict
        Dictionary containing true random effects
    """
    if random_state is not None:
        np.random.seed(random_state)
        
    # Generate random effects
    a = np.random.normal(0, sigma_A, n_rows)  # Row effects
    b = np.random.normal(0, sigma_B, n_cols)  # Column effects
    
    # Sample observation pattern
    total_possible = n_rows * n_cols
    n_obs = min(n_obs, int(total_possible * density))
    
    # Sample (row, col) pairs
    all_pairs = [(i, j) for i in range(n_rows) for j in range(n_cols)]
    observed_pairs = np.random.choice(
        len(all_pairs), size=n_obs, replace=False
    )
    
    row_indices = np.array([all_pairs[idx][0] for idx in observed_pairs])
    col_indices = np.array([all_pairs[idx][1] for idx in observed_pairs])
    
    # Generate covariates
    X = np.random.randn(n_obs, n_features)
    X[:, 0] = 1  # Intercept
    
    # Generate latent variable
    eta = X @ beta + a[row_indices] + b[col_indices]
    epsilon = np.random.randn(n_obs)
    z = eta + epsilon
    
    # Binary response
    y = (z > 0).astype(int)
    
    true_effects = {
        'row_effects': a,
        'col_effects': b,
        'beta': beta,
        'sigma_A': sigma_A,
        'sigma_B': sigma_B
    }
    
    return X, y, row_indices, col_indices, true_effects