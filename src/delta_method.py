"""
Delta Method for Probit Random Effects Estimation

This implements the first-order delta method proxy that linearizes the probit
mean around η₀ᵢⱼ = βᵀxᵢⱼ to get stable estimates of Aᵢ and Bⱼ without
full MLE iterations.

Key ideas:
1. Linearize E[Yᵢⱼ] ≈ pᵢⱼ + φ(η₀ᵢⱼ)(Aᵢ + Bⱼ)
2. Define pseudo-residuals rᵢⱼ = (Yᵢⱼ - pᵢⱼ) / max{φ(η₀ᵢⱼ), ε}
3. Use alternating row/column means with missing data
4. Optional inverse-variance weighting for stability

This provides a stable middle ground between:
- Simple residual methods (ignore probit structure)
- Full MLE/EM (computationally intensive, convergence issues)

Extracted from the working test_delta_method_effects.py implementation.
"""

import numpy as np
from scipy import stats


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
    
    def fit_sparse(self, X, y, row_indices, col_indices, beta, n_rows=None, n_cols=None):
        """
        Fit effects using sparse data format from simulate_probit_data.
        
        Parameters:
        -----------
        X : ndarray, shape (n_obs, n_features)
            Covariate matrix
        y : ndarray, shape (n_obs,)
            Binary response vector
        row_indices : ndarray, shape (n_obs,)
            Row indices for each observation
        col_indices : ndarray, shape (n_obs,)
            Column indices for each observation
        beta : ndarray, shape (n_features,)
            Fixed effect coefficients
        n_rows : int, optional
            Total number of rows (inferred if not provided)
        n_cols : int, optional  
            Total number of columns (inferred if not provided)
        """
        if n_rows is None:
            n_rows = np.max(row_indices) + 1
        if n_cols is None:
            n_cols = np.max(col_indices) + 1
            
        # Compute pseudo-residuals for observed data
        eta = X @ beta
        p_ij = stats.norm.cdf(eta)
        phi_eta = stats.norm.pdf(eta)
        phi_eta = np.maximum(phi_eta, self.epsilon)
        
        r_ij = (y - p_ij) / phi_eta
        weights = phi_eta**2 / (p_ij * (1 - p_ij)) if self.use_weights else None
        
        # Initialize effects
        A = np.zeros(n_rows)
        B = np.zeros(n_cols)
        
        # Iteratively solve for effects using sparse observations
        for sweep in range(self.max_sweeps):
            A_old, B_old = A.copy(), B.copy()
            
            # Update row effects
            for i in range(n_rows):
                obs_mask = (row_indices == i)
                if np.any(obs_mask):
                    obs_residuals = r_ij[obs_mask]
                    obs_B = B[col_indices[obs_mask]]
                    
                    if self.use_weights:
                        obs_weights = weights[obs_mask]
                        numerator = np.sum((obs_residuals - obs_B) * obs_weights)
                        denominator = np.sum(obs_weights)
                        A[i] = numerator / denominator if denominator > 0 else 0.0
                    else:
                        A[i] = np.mean(obs_residuals - obs_B)
            
            # Update column effects
            for j in range(n_cols):
                obs_mask = (col_indices == j)
                if np.any(obs_mask):
                    obs_residuals = r_ij[obs_mask]
                    obs_A = A[row_indices[obs_mask]]
                    
                    if self.use_weights:
                        obs_weights = weights[obs_mask]
                        numerator = np.sum((obs_residuals - obs_A) * obs_weights)
                        denominator = np.sum(obs_weights)
                        B[j] = numerator / denominator if denominator > 0 else 0.0
                    else:
                        B[j] = np.mean(obs_residuals - obs_A)
            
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
    
    def estimate_variances(self):
        """Estimate variance components from the effects"""
        if self.A_est is None or self.B_est is None:
            raise ValueError("Must fit model first")
            
        sigma2_a = np.var(self.A_est, ddof=1) if len(self.A_est) > 1 else 0.0
        sigma2_b = np.var(self.B_est, ddof=1) if len(self.B_est) > 1 else 0.0
        
        return sigma2_a, sigma2_b