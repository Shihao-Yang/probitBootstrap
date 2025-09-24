"""
Utility functions for probit bootstrap project.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import ndtr
import pandas as pd


def plot_simulation_results(true_params, estimated_params, param_names=None, 
                          title="Parameter Estimates vs True Values"):
    """
    Plot estimated parameters against true values.
    
    Parameters
    ----------
    true_params : array-like
        True parameter values
    estimated_params : array-like
        Estimated parameter values
    param_names : list, optional
        Parameter names for labeling
    title : str
        Plot title
    """
    true_params = np.asarray(true_params)
    estimated_params = np.asarray(estimated_params)
    
    if param_names is None:
        param_names = [f"Parameter {i+1}" for i in range(len(true_params))]
    
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.subplot(1, 2, 1)
    plt.scatter(true_params, estimated_params, alpha=0.7)
    plt.plot([true_params.min(), true_params.max()], 
             [true_params.min(), true_params.max()], 'r--', alpha=0.8)
    plt.xlabel('True Values')
    plt.ylabel('Estimated Values')
    plt.title('Estimates vs True Values')
    plt.grid(True, alpha=0.3)
    
    # Bar plot of differences
    plt.subplot(1, 2, 2)
    differences = estimated_params - true_params
    bars = plt.bar(range(len(differences)), differences, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.xlabel('Parameters')
    plt.ylabel('Estimation Error')
    plt.title('Estimation Errors')
    plt.xticks(range(len(param_names)), param_names, rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Color bars based on sign
    for bar, diff in zip(bars, differences):
        if diff > 0:
            bar.set_color('lightcoral')
        else:
            bar.set_color('lightblue')
    
    plt.tight_layout()
    plt.suptitle(title, y=1.02)
    plt.show()


def plot_bootstrap_distributions(bootstrap_results, true_params=None, 
                                param_names=None, figsize=(15, 10)):
    """
    Plot bootstrap parameter distributions.
    
    Parameters
    ----------
    bootstrap_results : dict
        Results from bootstrap analysis
    true_params : dict, optional
        True parameter values for comparison
    param_names : list, optional
        Parameter names
    figsize : tuple
        Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.ravel()
    
    # Beta parameters
    beta_boot = bootstrap_results['beta']
    n_beta = beta_boot.shape[1]
    
    if param_names is None:
        beta_names = [f'β_{i}' for i in range(n_beta)]
    else:
        beta_names = param_names[:n_beta]
    
    # Plot beta distributions
    ax = axes[0]
    for i in range(min(n_beta, 3)):  # Plot first 3 betas
        ax.hist(beta_boot[:, i], alpha=0.6, bins=30, 
                label=beta_names[i], density=True)
        if true_params is not None and 'beta' in true_params:
            ax.axvline(true_params['beta'][i], color='red', 
                      linestyle='--', alpha=0.8)
    ax.set_xlabel('Parameter Value')
    ax.set_ylabel('Density')
    ax.set_title('Bootstrap Distributions: β parameters')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Sigma_A^2
    ax = axes[1]
    ax.hist(bootstrap_results['sigma_A_sq'], bins=30, alpha=0.7, 
            color='lightblue', density=True)
    if true_params is not None and 'sigma_A_sq' in true_params:
        ax.axvline(true_params['sigma_A_sq'], color='red', 
                  linestyle='--', alpha=0.8, label='True value')
        ax.legend()
    ax.set_xlabel('σ²_A')
    ax.set_ylabel('Density')
    ax.set_title('Bootstrap Distribution: σ²_A')
    ax.grid(True, alpha=0.3)
    
    # Sigma_B^2
    ax = axes[2]
    ax.hist(bootstrap_results['sigma_B_sq'], bins=30, alpha=0.7, 
            color='lightgreen', density=True)
    if true_params is not None and 'sigma_B_sq' in true_params:
        ax.axvline(true_params['sigma_B_sq'], color='red', 
                  linestyle='--', alpha=0.8, label='True value')
        ax.legend()
    ax.set_xlabel('σ²_B')
    ax.set_ylabel('Density')
    ax.set_title('Bootstrap Distribution: σ²_B')
    ax.grid(True, alpha=0.3)
    
    # Convergence rate info
    ax = axes[3]
    conv_rate = bootstrap_results['convergence_rate']
    n_converged = bootstrap_results['n_converged']
    n_total = bootstrap_results['n_total']
    
    ax.bar(['Converged', 'Failed'], [n_converged, n_total - n_converged], 
           color=['lightgreen', 'lightcoral'], alpha=0.7)
    ax.set_ylabel('Number of Iterations')
    ax.set_title(f'Bootstrap Convergence\n({conv_rate:.1%} success rate)')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def summary_statistics(arc_estimator, bootstrap_results=None, ci_results=None):
    """
    Print summary statistics for fitted model.
    
    Parameters
    ----------
    arc_estimator : ARCEstimator
        Fitted ARC estimator
    bootstrap_results : dict, optional
        Bootstrap results
    ci_results : dict, optional
        Confidence interval results
    """
    print("=== ARC Estimator Summary ===")
    print(f"Fitted: {arc_estimator.fitted}")
    
    if arc_estimator.fitted:
        print("\nRegression Coefficients (β):")
        for i, beta_i in enumerate(arc_estimator.beta):
            if ci_results is not None and 'beta' in ci_results:
                ci_lower = ci_results['beta']['lower'][i]
                ci_upper = ci_results['beta']['upper'][i]
                print(f"  β_{i}: {beta_i:.6f} [{ci_lower:.6f}, {ci_upper:.6f}]")
            else:
                print(f"  β_{i}: {beta_i:.6f}")
        
        print(f"\nVariance Components:")
        if ci_results is not None:
            print(f"  σ²_A: {arc_estimator.sigma_A_sq:.6f} "
                  f"[{ci_results['sigma_A_sq']['lower']:.6f}, "
                  f"{ci_results['sigma_A_sq']['upper']:.6f}]")
            print(f"  σ²_B: {arc_estimator.sigma_B_sq:.6f} "
                  f"[{ci_results['sigma_B_sq']['lower']:.6f}, "
                  f"{ci_results['sigma_B_sq']['upper']:.6f}]")
        else:
            print(f"  σ²_A: {arc_estimator.sigma_A_sq:.6f}")
            print(f"  σ²_B: {arc_estimator.sigma_B_sq:.6f}")
        
        print(f"\nARC Parameters:")
        print(f"  γ: {arc_estimator.gamma}")
        print(f"  τ²_A: {arc_estimator.tau_A_sq:.6f}")
        print(f"  τ²_B: {arc_estimator.tau_B_sq:.6f}")
        
        if bootstrap_results is not None:
            conv_rate = bootstrap_results['convergence_rate']
            print(f"\nBootstrap Info:")
            print(f"  Convergence rate: {conv_rate:.1%}")
            print(f"  Successful iterations: {bootstrap_results['n_converged']}")
            print(f"  Total iterations: {bootstrap_results['n_total']}")


def create_simulation_design(n_obs_list, n_rows_list, n_cols_list, 
                           beta_configs, variance_configs):
    """
    Create a factorial design for simulation studies.
    
    Parameters
    ----------
    n_obs_list : list
        Sample sizes to test
    n_rows_list : list
        Number of rows to test
    n_cols_list : list
        Number of columns to test
    beta_configs : list
        Beta coefficient configurations
    variance_configs : list
        Variance component configurations
        
    Returns
    -------
    design : list
        List of simulation configurations
    """
    design = []
    
    for n_obs in n_obs_list:
        for n_rows in n_rows_list:
            for n_cols in n_cols_list:
                for beta_config in beta_configs:
                    for var_config in variance_configs:
                        config = {
                            'n_obs': n_obs,
                            'n_rows': n_rows,
                            'n_cols': n_cols,
                            'beta': beta_config['beta'],
                            'beta_name': beta_config['name'],
                            'sigma_A': var_config['sigma_A'],
                            'sigma_B': var_config['sigma_B'],
                            'variance_name': var_config['name']
                        }
                        design.append(config)
    
    return design


def compute_mse(estimates, true_values):
    """
    Compute mean squared error.
    
    Parameters
    ----------
    estimates : array-like
        Parameter estimates
    true_values : array-like
        True parameter values
        
    Returns
    -------
    mse : float
        Mean squared error
    """
    estimates = np.asarray(estimates)
    true_values = np.asarray(true_values)
    
    return np.mean((estimates - true_values) ** 2)


def compute_coverage_probability(ci_lower, ci_upper, true_values):
    """
    Compute coverage probability of confidence intervals.
    
    Parameters
    ----------
    ci_lower : array-like
        Lower bounds of confidence intervals
    ci_upper : array-like
        Upper bounds of confidence intervals
    true_values : array-like
        True parameter values
        
    Returns
    -------
    coverage : float
        Coverage probability
    """
    ci_lower = np.asarray(ci_lower)
    ci_upper = np.asarray(ci_upper)
    true_values = np.asarray(true_values)
    
    covered = (ci_lower <= true_values) & (true_values <= ci_upper)
    return np.mean(covered)


def generate_sparse_design(n_rows, n_cols, density=0.1, random_state=None):
    """
    Generate sparse observation pattern for crossed design.
    
    Parameters
    ----------
    n_rows : int
        Number of rows
    n_cols : int
        Number of columns
    density : float
        Proportion of cells to observe
    random_state : int, optional
        Random seed
        
    Returns
    -------
    row_indices : ndarray
        Row indices of observed cells
    col_indices : ndarray
        Column indices of observed cells
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    total_cells = n_rows * n_cols
    n_observed = int(total_cells * density)
    
    # Generate all possible (row, col) pairs
    all_pairs = [(i, j) for i in range(n_rows) for j in range(n_cols)]
    
    # Sample without replacement
    observed_indices = np.random.choice(
        len(all_pairs), size=n_observed, replace=False
    )
    
    observed_pairs = [all_pairs[i] for i in observed_indices]
    
    row_indices = np.array([pair[0] for pair in observed_pairs])
    col_indices = np.array([pair[1] for pair in observed_pairs])
    
    return row_indices, col_indices


def print_method_comparison(results_dict, true_params, methods=['ARC', 'Marginal']):
    """
    Print comparison table of different methods.
    
    Parameters
    ----------
    results_dict : dict
        Dictionary with method names as keys and results as values
    true_params : dict
        True parameter values
    methods : list
        Methods to compare
    """
    print("=== Method Comparison ===")
    print(f"{'Parameter':<12} {'True Value':<12} ", end="")
    for method in methods:
        print(f"{method:<12} {'Bias':<12} {'MSE':<12}", end="")
    print()
    print("-" * (12 + 12 + len(methods) * 24))
    
    # Compare beta parameters
    for i, true_beta in enumerate(true_params['beta']):
        print(f"β_{i:<11} {true_beta:<12.6f} ", end="")
        for method in methods:
            if method in results_dict:
                est_beta = results_dict[method]['beta'][i]
                bias = est_beta - true_beta
                mse = bias ** 2
                print(f"{est_beta:<12.6f} {bias:<12.6f} {mse:<12.6f}", end="")
            else:
                print(f"{'N/A':<12} {'N/A':<12} {'N/A':<12}", end="")
        print()
    
    # Compare variance components
    for param_name in ['sigma_A_sq', 'sigma_B_sq']:
        if param_name in true_params:
            true_val = true_params[param_name]
            print(f"{param_name:<11} {true_val:<12.6f} ", end="")
            for method in methods:
                if method in results_dict and param_name in results_dict[method]:
                    est_val = results_dict[method][param_name]
                    bias = est_val - true_val
                    mse = bias ** 2
                    print(f"{est_val:<12.6f} {bias:<12.6f} {mse:<12.6f}", end="")
                else:
                    print(f"{'N/A':<12} {'N/A':<12} {'N/A':<12}", end="")
            print()


def save_results(results, filename):
    """
    Save results to file.
    
    Parameters
    ----------
    results : dict
        Results dictionary
    filename : str
        Output filename
    """
    import pickle
    
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
    
    print(f"Results saved to {filename}")


def load_results(filename):
    """
    Load results from file.
    
    Parameters
    ----------
    filename : str
        Input filename
        
    Returns
    -------
    results : dict
        Loaded results dictionary
    """
    import pickle
    
    with open(filename, 'rb') as f:
        results = pickle.load(f)
    
    print(f"Results loaded from {filename}")
    return results


def simulate_crossed_re_data(n_rows, n_cols, beta, sigma_a, sigma_b, 
                           predictor_type='random', seed=None):
    """
    Simulate data from probit model with crossed random effects.
    
    Model: P(Y_ij = 1 | X_ij, a_i, b_j) = Φ(X_ij β + a_i + b_j)
           a_i ~ N(0, σ_A²), b_j ~ N(0, σ_B²)
    
    Parameters
    ----------
    n_rows : int
        Number of row groups
    n_cols : int  
        Number of column groups
    beta : array-like
        Fixed effect coefficients [β₀, β₁, ..., βₚ]
    sigma_a : float
        Row random effect standard deviation
    sigma_b : float
        Column random effect standard deviation  
    predictor_type : str
        Type of predictors: 'random', 'structured', or 'mixed'
    seed : int, optional
        Random seed
        
    Returns
    -------
    X : ndarray, shape (n_rows * n_cols, p)
        Design matrix without intercept
    y : ndarray, shape (n_rows * n_cols,)
        Binary responses
    row_groups : ndarray, shape (n_rows * n_cols,)
        Row group indicators (0, 1, ..., n_rows-1)
    col_groups : ndarray, shape (n_rows * n_cols,)
        Column group indicators (0, 1, ..., n_cols-1)
    a_true : ndarray, shape (n_rows,)
        True row random effects
    b_true : ndarray, shape (n_cols,)
        True column random effects
    """
    if seed is not None:
        np.random.seed(seed)
    
    beta = np.asarray(beta)
    n_obs = n_rows * n_cols
    p = len(beta) - 1  # Number of predictors (excluding intercept)
    
    # Generate row and column indicators
    row_groups = np.repeat(np.arange(n_rows), n_cols)
    col_groups = np.tile(np.arange(n_cols), n_rows)
    
    # Generate random effects
    a_true = np.random.normal(0, sigma_a, n_rows)
    b_true = np.random.normal(0, sigma_b, n_cols) 
    
    # Generate predictors
    if predictor_type == 'random':
        X = np.random.randn(n_obs, p)
    elif predictor_type == 'structured':
        # Create some structure in predictors
        X = np.zeros((n_obs, p))
        for k in range(p):
            # Mix of row-specific, column-specific, and random components
            row_effect = 0.3 * np.random.randn(n_rows)[row_groups]
            col_effect = 0.3 * np.random.randn(n_cols)[col_groups]
            noise = 0.4 * np.random.randn(n_obs)
            X[:, k] = row_effect + col_effect + noise
    elif predictor_type == 'mixed':
        X = np.random.randn(n_obs, p)
        # Add some row/column structure to first predictor
        if p > 0:
            X[:, 0] += 0.2 * np.random.randn(n_rows)[row_groups]
            X[:, 0] += 0.2 * np.random.randn(n_cols)[col_groups]
    else:
        raise ValueError(f"Unknown predictor_type: {predictor_type}")
    
    # Create design matrix with intercept
    X_design = np.column_stack([np.ones(n_obs), X])
    
    # Generate responses
    linear_pred = X_design @ beta + a_true[row_groups] + b_true[col_groups]
    probs = ndtr(linear_pred)  # Probit link: Φ(linear_pred)
    y = np.random.binomial(1, probs)
    
    return X, y, row_groups, col_groups, a_true, b_true


def estimate_variance_components_em_probit(X, y, row_groups, col_groups, 
                                        max_iter=100, tol=1e-6, verbose=False):
    """
    Estimate variance components using EM algorithm for probit with additive row/column effects.
    
    This method uses the latent variable formulation:
    Z_ij = β'x_ij + A_i + B_j + ε_ij, ε_ij ~ N(0,1)
    Y_ij = I(Z_ij > 0)
    
    The EM algorithm alternates between:
    E-step: Compute E[Z_ij | Y_ij, current parameters] using truncated normal
    M-step: Update A_i, B_j via closed-form least squares on pseudo-responses
    
    Parameters
    ----------
    X : array-like, shape (n_obs, p)
        Predictor matrix (without intercept)
    y : array-like, shape (n_obs,)
        Binary response vector  
    row_groups : array-like, shape (n_obs,)
        Row group indicators
    col_groups : array-like, shape (n_obs,)
        Column group indicators
    max_iter : int, default=100
        Maximum EM iterations
    tol : float, default=1e-6
        Convergence tolerance for log-likelihood
    verbose : bool, default=False
        Whether to print iteration progress
        
    Returns
    -------
    dict
        Results containing:
        - 'sigma_a_sq': Estimated row variance component
        - 'sigma_b_sq': Estimated column variance component
        - 'row_effects': Estimated row effects A_i  
        - 'col_effects': Estimated column effects B_j
        - 'beta': Fixed effect coefficients
        - 'log_likelihood': Final log-likelihood
        - 'n_iter': Number of iterations to convergence
        - 'converged': Whether algorithm converged
        - 'computation_time': Time taken
    """
    import time
    from scipy import stats
    from scipy.special import ndtr
    from probit_models import MarginalProbit
    
    start_time = time.time()
    
    # Setup
    X_design = np.column_stack([np.ones(len(y)), X])
    n_obs = len(y)
    n_rows = len(np.unique(row_groups))
    n_cols = len(np.unique(col_groups))
    
    if verbose:
        print(f"EM Algorithm for Probit with {n_rows} row + {n_cols} column effects")
        print(f"Data: {n_obs} observations")
    
    # Initialize with marginal probit estimates
    marginal_model = MarginalProbit()
    marginal_model.fit(X_design, y)
    beta = marginal_model.gamma.copy()
    
    # Initialize row and column effects to zero (centered)
    row_effects = np.zeros(n_rows)
    col_effects = np.zeros(n_cols)
    
    # Storage for convergence monitoring
    log_likelihoods = []
    
    if verbose:
        print(f"Initial β: {beta}")
    
    for iteration in range(max_iter):
        
        # ==================== E-STEP ====================
        # Compute current linear predictor η_ij = β'x_ij + A_i + B_j  
        eta = X_design @ beta + row_effects[row_groups] + col_effects[col_groups]
        
        # Compute pseudo-responses Z*_ij = E[Z_ij | Y_ij, η_ij]
        # Formula: Z* = η + κ * φ(κη) / Φ(κη) where κ = 2Y - 1
        kappa = 2 * y - 1  # {-1, +1}
        kappa_eta = kappa * eta
        
        # Compute truncated normal expectation (Mills ratio)
        # Handle numerical issues carefully
        kappa_eta_clipped = np.clip(kappa_eta, -10, 10)
        phi_kappa_eta = stats.norm.pdf(kappa_eta_clipped)
        Phi_kappa_eta = ndtr(kappa_eta_clipped)
        
        # Avoid division by zero
        Phi_kappa_eta = np.clip(Phi_kappa_eta, 1e-10, 1 - 1e-10)
        mills_ratio = phi_kappa_eta / Phi_kappa_eta
        
        # E-step: pseudo-responses  
        z_star = eta + kappa * mills_ratio
        
        # Remove fixed effects to get pseudo-responses for random effects
        r = z_star - X_design @ beta
        
        # ==================== M-STEP ====================
        # Update row and column effects via closed-form least squares
        # Solve: min Σ(r_ij - A_i - B_j)² subject to Σ A_i = Σ B_j = 0
        
        # Compute row and column means of pseudo-responses
        row_sums = np.zeros(n_rows)
        row_counts = np.zeros(n_rows)
        col_sums = np.zeros(n_cols)
        col_counts = np.zeros(n_cols)
        
        for i, (row_id, col_id, r_val) in enumerate(zip(row_groups, col_groups, r)):
            row_sums[row_id] += r_val
            row_counts[row_id] += 1
            col_sums[col_id] += r_val  
            col_counts[col_id] += 1
        
        # Compute means (handle empty groups)
        row_means = np.divide(row_sums, row_counts, 
                             out=np.zeros_like(row_sums), where=row_counts>0)
        col_means = np.divide(col_sums, col_counts,
                             out=np.zeros_like(col_sums), where=col_counts>0)
        
        # Closed-form solution with centering constraints
        grand_mean = r.mean()
        new_row_effects = row_means - grand_mean/2
        new_col_effects = col_means - grand_mean/2
        
        # Enforce exact centering: Σ A_i = Σ B_j = 0
        new_row_effects = new_row_effects - new_row_effects.mean()
        new_col_effects = new_col_effects - new_col_effects.mean()
        
        # ==================== CONVERGENCE CHECK ====================
        # Compute current log-likelihood
        current_eta = X_design @ beta + new_row_effects[row_groups] + new_col_effects[col_groups]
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
            
            # Convergence criteria: log-likelihood change AND parameter change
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
    
    # ==================== FINAL RESULTS ====================
    converged = iteration < max_iter - 1
    
    # Estimate variance components using theoretically sound method
    # For EM in probit, we need to account for the uncertainty in the E-step
    
    # Compute conditional variance of pseudo-responses given current estimates
    current_eta = X_design @ beta + row_effects[row_groups] + col_effects[col_groups]
    current_eta_clipped = np.clip(current_eta, -10, 10)
    
    # Conditional variance of Z*_ij given Y_ij, η_ij (from truncated normal theory)
    kappa = 2 * y - 1
    kappa_eta = kappa * current_eta_clipped  
    phi_kappa_eta = stats.norm.pdf(kappa_eta)
    Phi_kappa_eta = np.clip(ndtr(kappa_eta), 1e-10, 1 - 1e-10)
    
    mills_ratio = phi_kappa_eta / Phi_kappa_eta
    # Conditional variance: Var[Z*|Y,η] = 1 - λ(κη) * (κη + λ(κη))
    conditional_var = 1 - mills_ratio * (kappa_eta + mills_ratio)
    
    # Method: ANOVA decomposition accounting for conditional variance
    # This uses the fact that Var(A_i + B_j) = Var(A_i) + Var(B_j) + 2*Cov(A_i,B_j)
    # For crossed design with centering constraints, Cov(A_i,B_j) ≈ 0
    
    # Compute residuals from additive model
    fitted_effects = row_effects[row_groups] + col_effects[col_groups]
    residuals = z_star - X_design @ beta - fitted_effects
    
    # Estimate noise variance from residuals (accounting for conditional uncertainty)
    noise_var = np.mean(conditional_var)  # Average conditional variance
    residual_var = np.var(residuals, ddof=1) if len(residuals) > 1 else 1.0
    
    # Total observed variance in pseudo-responses (minus fixed effects)
    total_pseudo_var = np.var(z_star - X_design @ beta, ddof=1) if len(z_star) > 1 else 0.0
    
    # Variance decomposition: Total = Row + Col + Noise
    # Use method of moments with bias correction
    raw_effect_var = np.var(fitted_effects, ddof=1) if len(fitted_effects) > 1 else 0.0
    
    # Subtract estimated noise to get signal variance
    signal_var = max(0, raw_effect_var - noise_var / 2)  # Conservative correction
    
    # Allocate signal variance proportionally to row vs column effects
    row_var_raw = np.var(row_effects, ddof=1) if n_rows > 1 else 0.0
    col_var_raw = np.var(col_effects, ddof=1) if n_cols > 1 else 0.0
    total_raw = row_var_raw + col_var_raw
    
    if total_raw > 1e-8:  # Avoid division by zero
        row_prop = row_var_raw / total_raw
        col_prop = col_var_raw / total_raw
        
        sigma_a_sq = signal_var * row_prop
        sigma_b_sq = signal_var * col_prop
    else:
        sigma_a_sq = 0.0
        sigma_b_sq = 0.0
    
    # Ensure non-negative and reasonable bounds
    sigma_a_sq = max(0, min(sigma_a_sq, total_pseudo_var))
    sigma_b_sq = max(0, min(sigma_b_sq, total_pseudo_var))
    
    # Debug info for tuning (only if verbose)
    if verbose:
        print(f"Debug variance estimation:")
        print(f"  Raw row var: {row_var_raw:.4f}")  
        print(f"  Raw col var: {col_var_raw:.4f}")
        print(f"  Raw total: {total_raw:.4f}")
        print(f"  Signal var: {signal_var:.4f}")
        print(f"  Noise var: {noise_var:.4f}")
        print(f"  Pseudo total var: {total_pseudo_var:.4f}")
    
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
        'beta': beta,
        'log_likelihood': log_likelihoods[-1] if log_likelihoods else -np.inf,
        'log_likelihood_trace': np.array(log_likelihoods),
        'n_iter': iteration + 1,
        'converged': converged,
        'computation_time': computation_time,
        'method': 'EM_probit'
    }