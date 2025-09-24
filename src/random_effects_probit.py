"""
Maximum likelihood estimation for probit models with random effects.

For a probit model with a single random effect:
  P(Y_{ij} = 1 | X_{ij}, u_i) = Φ(X_{ij}β + u_i)
  u_i ~ N(0, σ²)

The marginal likelihood requires integrating over u_i:
  P(Y_{ij} = 1 | X_{ij}) = ∫ Φ(X_{ij}β + u_i) φ(u_i/σ)/σ du_i

This module implements proper MLE via numerical integration.
"""

import numpy as np
import scipy.stats as stats
from scipy.optimize import minimize
from scipy.integrate import quad
import warnings

class RandomEffectsProbit:
    """
    Maximum likelihood estimation for probit models with single random effect.
    
    Model: P(Y_ij = 1 | X_ij, u_i) = Φ(X_ijβ + u_i)
           u_i ~ N(0, σ²)
    """
    
    def __init__(self, method='adaptive_quad', quad_points=15):
        """
        Parameters:
        -----------
        method : str
            Integration method: 'adaptive_quad', 'gauss_hermite', or 'laplace'
        quad_points : int
            Number of quadrature points for numerical integration
        """
        self.method = method
        self.quad_points = quad_points
        self.fitted = False
        
    def _marginal_prob(self, xb, sigma, y=1):
        """
        Compute marginal probability P(Y=y|X) by integrating over random effect.
        
        P(Y=1|X) = ∫ Φ(Xβ + u) φ(u/σ)/σ du
        P(Y=0|X) = ∫ (1-Φ(Xβ + u)) φ(u/σ)/σ du
        """
        if sigma <= 0:
            # Degenerate case: no random effect
            prob = stats.norm.cdf(xb)
            return prob if y == 1 else 1 - prob
            
        if self.method == 'adaptive_quad':
            def integrand(u):
                prob_u = stats.norm.cdf(xb + u)
                density_u = stats.norm.pdf(u, scale=sigma)
                return prob_u * density_u if y == 1 else (1 - prob_u) * density_u
            
            # Integrate from -∞ to +∞, but practically from -5σ to +5σ
            lower, upper = -5 * sigma, 5 * sigma
            result, _ = quad(integrand, lower, upper, limit=50, epsabs=1e-8)
            return np.clip(result, 1e-12, 1 - 1e-12)
            
        elif self.method == 'gauss_hermite':
            # Gauss-Hermite quadrature for ∫ f(u) exp(-u²) du
            # Transform N(0,σ²) to standard form
            nodes, weights = np.polynomial.hermite.hermgauss(self.quad_points)
            # Transform nodes: u = √2 * σ * node
            u_nodes = np.sqrt(2) * sigma * nodes
            
            probs = stats.norm.cdf(xb + u_nodes)
            if y == 0:
                probs = 1 - probs
                
            # Gauss-Hermite weights already include exp(-x²) factor
            result = np.sum(weights * probs) / np.sqrt(np.pi)
            return np.clip(result, 1e-12, 1 - 1e-12)
            
        else:
            raise ValueError(f"Unknown integration method: {self.method}")
    
    def _log_likelihood(self, params, X, y, groups):
        """
        Compute log-likelihood for random effects probit model.
        
        Parameters:
        -----------
        params : array
            [β₀, β₁, ..., βₚ, log(σ)]
        X : array, shape (n, p+1)
            Design matrix including intercept
        y : array, shape (n,)
            Binary responses
        groups : array, shape (n,)
            Group indicators for random effects
            
        Returns:
        --------
        neg_log_lik : float
            Negative log-likelihood
        """
        n_beta = X.shape[1]
        beta = params[:n_beta]
        log_sigma = params[n_beta]
        sigma = np.exp(log_sigma)  # Ensure σ > 0
        
        # Fixed effects contribution
        xb = X @ beta
        
        # Group-wise log-likelihood
        log_lik = 0.0
        unique_groups = np.unique(groups)
        
        for group in unique_groups:
            group_mask = groups == group
            group_y = y[group_mask]
            group_xb = xb[group_mask]
            
            # Contribution from this group
            group_prob = 1.0
            for i in range(len(group_y)):
                prob_i = self._marginal_prob(group_xb[i], sigma, group_y[i])
                group_prob *= prob_i
                
            if group_prob <= 0:
                return np.inf
                
            log_lik += np.log(group_prob)
        
        return -log_lik  # Return negative for minimization
    
    def _log_likelihood_vectorized(self, params, X, y, groups):
        """
        Vectorized log-likelihood computation that correctly handles groups.
        
        For random effects models, observations within the same group share 
        the same random effect, so we must integrate over the joint likelihood
        for each group separately.
        """
        n_beta = X.shape[1]
        beta = params[:n_beta]
        log_sigma = params[n_beta]
        sigma = np.exp(log_sigma)
        
        xb = X @ beta
        
        # Group-wise log-likelihood (this is the correct implementation)
        log_lik = 0.0
        unique_groups = np.unique(groups)
        
        for group in unique_groups:
            group_mask = groups == group
            group_y = y[group_mask]
            group_xb = xb[group_mask]
            
            # For this group, compute: ∫ ∏ᵢ∈g P(yᵢ|xᵢ,u) φ(u/σ)/σ du
            def group_integrand(u):
                group_prob = 1.0
                for i in range(len(group_y)):
                    prob_yi = stats.norm.cdf(group_xb[i] + u) if group_y[i] == 1 else (1 - stats.norm.cdf(group_xb[i] + u))
                    group_prob *= prob_yi
                density_u = stats.norm.pdf(u, scale=sigma)
                return group_prob * density_u
            
            # Integrate over the random effect
            if sigma > 1e-8:
                from scipy.integrate import quad
                lower, upper = -5 * sigma, 5 * sigma
                group_likelihood, _ = quad(group_integrand, lower, upper, limit=50, epsabs=1e-10)
            else:
                # Degenerate case: no random effect
                group_likelihood = 1.0
                for i in range(len(group_y)):
                    prob_yi = stats.norm.cdf(group_xb[i]) if group_y[i] == 1 else (1 - stats.norm.cdf(group_xb[i]))
                    group_likelihood *= prob_yi
            
            if group_likelihood <= 1e-15:
                return np.inf
                
            log_lik += np.log(group_likelihood)
        
        return -log_lik
    
    def fit(self, X, y, groups, initial_params=None, method='L-BFGS-B'):
        """
        Fit random effects probit model via maximum likelihood.
        
        Parameters:
        -----------
        X : array, shape (n, p)
            Design matrix (without intercept)
        y : array, shape (n,)
            Binary responses
        groups : array, shape (n,)
            Group indicators
        initial_params : array, optional
            Initial parameter values [β₀, β₁, ..., βₚ, log(σ)]
        method : str
            Optimization method
            
        Returns:
        --------
        self : fitted model
        """
        # Add intercept if not present
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if not np.allclose(X[:, 0], 1):
            X = np.column_stack([np.ones(len(X)), X])
            
        self.n_obs = len(y)
        self.n_groups = len(np.unique(groups))
        self.n_beta = X.shape[1]
        
        # Initial parameter values
        if initial_params is None:
            # Start with marginal probit estimates + reasonable random effect
            try:
                from sklearn.linear_model import LogisticRegression
                logreg = LogisticRegression(fit_intercept=False, C=1e6, max_iter=1000)
                logreg.fit(X, y)
                beta_init = logreg.coef_[0] * 0.6  # Scale down for probit
            except:
                # Fallback: simple initial values
                beta_init = np.zeros(self.n_beta)
                beta_init[0] = stats.norm.ppf(y.mean())  # Intercept from response rate
            
            sigma_init = 0.5  # Start with substantial random effect
            initial_params = np.concatenate([beta_init, [np.log(sigma_init)]])
        
        # Parameter bounds: no constraints on β, σ > 0 (via log parameterization)
        bounds = [(None, None)] * self.n_beta + [(-3, 1)]  # log(σ) ∈ [-3, 1]
        
        # Optimize
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            result = minimize(
                self._log_likelihood_vectorized,
                initial_params,
                args=(X, y, groups),
                method=method,
                bounds=bounds,
                options={'maxiter': 1000, 'ftol': 1e-9}
            )
        
        if not result.success:
            warnings.warn(f"Optimization did not converge: {result.message}")
        
        # Store results
        self.params_ = result.x
        self.beta_ = result.x[:self.n_beta]
        self.sigma_ = np.exp(result.x[self.n_beta])
        self.log_likelihood_ = -result.fun
        self.fitted = True
        
        # Compute standard errors (approximate via Hessian)
        try:
            # Use finite differences to approximate Hessian diagonal
            eps = 1e-5
            hess_diag = []
            
            for i in range(len(self.params_)):
                # Second derivative approximation
                params_plus = self.params_.copy()
                params_minus = self.params_.copy()
                params_plus[i] += eps
                params_minus[i] -= eps
                
                ll_plus = self._log_likelihood_vectorized(params_plus, X, y, groups)
                ll_minus = self._log_likelihood_vectorized(params_minus, X, y, groups)
                ll_center = self._log_likelihood_vectorized(self.params_, X, y, groups)
                
                # Second derivative: f''(x) ≈ [f(x+h) - 2f(x) + f(x-h)] / h²
                second_deriv = (ll_plus - 2*ll_center + ll_minus) / (eps**2)
                hess_diag.append(max(second_deriv, 1e-6))  # Ensure positive
            
            # Standard errors from inverse Hessian diagonal
            self.std_errors_ = 1.0 / np.sqrt(np.array(hess_diag))
            
        except Exception as e:
            warnings.warn(f"Could not compute standard errors: {e}")
            self.std_errors_ = np.full(len(self.params_), np.nan)
        
        return self
    
    def predict_proba(self, X, sigma=None):
        """
        Predict marginal probabilities P(Y=1|X).
        
        Parameters:
        -----------
        X : array, shape (n, p)
            Design matrix
        sigma : float, optional
            Random effect std dev (uses fitted value if None)
            
        Returns:
        --------
        probs : array, shape (n,)
            Predicted probabilities
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
            
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[1] == self.n_beta - 1:
            X = np.column_stack([np.ones(len(X)), X])
            
        if sigma is None:
            sigma = self.sigma_
            
        xb = X @ self.beta_
        probs = np.array([self._marginal_prob(xb_i, sigma, y=1) for xb_i in xb])
        
        return probs
    
    def summary(self):
        """Print model summary."""
        if not self.fitted:
            print("Model not fitted yet.")
            return
            
        print("Random Effects Probit Model")
        print("=" * 40)
        print(f"Number of observations: {self.n_obs}")
        print(f"Number of groups: {self.n_groups}")
        print(f"Log-likelihood: {self.log_likelihood_:.4f}")
        print(f"Integration method: {self.method}")
        print()
        
        print("Coefficients:")
        print("-" * 40)
        for i, (coef, se) in enumerate(zip(self.beta_, self.std_errors_[:self.n_beta])):
            name = f"β_{i}" if i > 0 else "Intercept"
            print(f"{name:>10}: {coef:8.4f} (SE: {se:.4f})")
        
        print(f"{'σ (RE std)':>10}: {self.sigma_:8.4f}")
        print(f"{'σ² (RE var)':>10}: {self.sigma_**2:8.4f}")


def simulate_single_re_data(n_groups, n_per_group, beta, sigma_u, seed=None):
    """
    Simulate data from single random effects probit model.
    
    Parameters:
    -----------
    n_groups : int
        Number of groups
    n_per_group : int
        Observations per group
    beta : array
        Fixed effect coefficients [β₀, β₁, ...]
    sigma_u : float
        Random effect standard deviation
    seed : int, optional
        Random seed
        
    Returns:
    --------
    X : array, shape (n, p)
        Design matrix without intercept
    y : array, shape (n,)
        Binary responses
    groups : array, shape (n,)
        Group indicators
    u_true : array, shape (n_groups,)
        True random effects
    """
    if seed is not None:
        np.random.seed(seed)
        
    n = n_groups * n_per_group
    p = len(beta) - 1  # Exclude intercept
    
    # Generate predictors
    X = np.random.randn(n, p)
    X_design = np.column_stack([np.ones(n), X])  # Add intercept
    
    # Generate random effects
    u_true = np.random.normal(0, sigma_u, n_groups)
    
    # Create group indicators
    groups = np.repeat(range(n_groups), n_per_group)
    
    # Generate responses
    linear_pred = X_design @ beta + u_true[groups]
    probs = stats.norm.cdf(linear_pred)
    y = np.random.binomial(1, probs)
    
    return X, y, groups, u_true


if __name__ == "__main__":
    # Quick test
    print("Testing Random Effects Probit Implementation")
    print("=" * 50)
    
    # Simulate test data
    np.random.seed(42)
    n_groups, n_per_group = 50, 10
    beta_true = np.array([0.5, -0.8, 0.6])
    sigma_true = 0.4
    
    X, y, groups, u_true = simulate_single_re_data(
        n_groups, n_per_group, beta_true, sigma_true, seed=42
    )
    
    print(f"Simulated data: {len(y)} observations, {n_groups} groups")
    print(f"True β: {beta_true}")
    print(f"True σ: {sigma_true}")
    print(f"Response rate: {y.mean():.3f}")
    print()
    
    # Fit model
    model = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
    model.fit(X, y, groups)
    
    model.summary()
    
    print("\nParameter Recovery:")
    print(f"True β: {beta_true}")
    print(f"Est. β: {model.beta_}")
    print(f"True σ: {sigma_true:.4f}")
    print(f"Est. σ: {model.sigma_:.4f}")