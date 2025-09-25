"""
Comprehensive evaluation of delta method for crossed random effects estimation.

This script performs multiple simulation runs to evaluate:
1. Reliability across different random seeds
2. Weighted vs unweighted delta method comparison
3. Performance under different missing data scenarios
4. Comparison with other methods (MLE row-column, EM when available)
5. Bias, variance, and MSE analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import sys
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.probit_models import MarginalProbit
from src.random_effects_probit import RandomEffectsProbit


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
            # Don't print warnings in batch runs
            pass
            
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


def run_single_simulation(n_rows, n_cols, n_covars, missing_rate, true_params, methods, seed):
    """Run a single simulation with given parameters"""
    # Generate data
    Y, X, mask, true_effects = simulate_crossed_data(
        n_rows, n_cols, n_covars, missing_rate, 
        beta=true_params['beta'], 
        sigma2_a=true_params['sigma2_a'], 
        sigma2_b=true_params['sigma2_b'], 
        seed=seed
    )
    
    # Prepare data for marginal probit
    if missing_rate > 0:
        Y_obs = Y[mask]
        X_obs = X[mask]
    else:
        Y_obs = Y.ravel()
        X_obs = X.reshape(-1, n_covars)
    
    # Fit marginal probit
    try:
        marginal_model = MarginalProbit()
        marginal_model.fit(X_obs, Y_obs)
        beta_est = marginal_model.gamma
        beta_converged = marginal_model.fitted
    except:
        beta_est = true_params['beta']
        beta_converged = False
    
    results = {}
    
    # Test each method
    for method_name, method_config in methods.items():
        try:
            if method_name.startswith('Delta'):
                use_weights = method_config['use_weights']
                delta_model = DeltaMethodEffects(
                    use_weights=use_weights,
                    max_sweeps=10,
                    epsilon=1e-6
                )
                delta_model.fit(Y, X, beta_est, mask if missing_rate > 0 else None)
                
                sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
                
                # Effect correlations
                A_corr = np.corrcoef(true_effects['A'], delta_model.A_est)[0, 1]
                B_corr = np.corrcoef(true_effects['B'], delta_model.B_est)[0, 1]
                
                results[method_name] = {
                    'sigma2_a': sigma2_a_est,
                    'sigma2_b': sigma2_b_est,
                    'A_corr': A_corr,
                    'B_corr': B_corr,
                    'converged': delta_model.converged,
                    'beta_est': beta_est,
                    'beta_converged': beta_converged
                }
                
            elif method_name.startswith('MLE'):
                # MLE row-only or column-only
                effect_type = method_config['effect_type']
                
                if missing_rate > 0:
                    # Prepare data for single random effect model
                    if effect_type == 'row':
                        groups = np.repeat(np.arange(n_rows), n_cols)[mask.ravel()]
                    else:  # column
                        groups = np.tile(np.arange(n_cols), n_rows)[mask.ravel()]
                    
                    re_model = RandomEffectsProbit()
                    re_model.fit(Y_obs, X_obs, groups)
                    
                    if effect_type == 'row':
                        sigma2_a_est = re_model.sigma_u**2
                        sigma2_b_est = 0.0  # Not estimated
                    else:
                        sigma2_a_est = 0.0  # Not estimated  
                        sigma2_b_est = re_model.sigma_u**2
                else:
                    # Complete data case
                    if effect_type == 'row':
                        groups = np.repeat(np.arange(n_rows), n_cols)
                    else:
                        groups = np.tile(np.arange(n_cols), n_rows)
                    
                    re_model = RandomEffectsProbit()
                    re_model.fit(Y.ravel(), X.reshape(-1, n_covars), groups)
                    
                    if effect_type == 'row':
                        sigma2_a_est = re_model.sigma_u**2
                        sigma2_b_est = 0.0
                    else:
                        sigma2_a_est = 0.0
                        sigma2_b_est = re_model.sigma_u**2
                
                results[method_name] = {
                    'sigma2_a': sigma2_a_est,
                    'sigma2_b': sigma2_b_est,
                    'A_corr': np.nan,  # Not directly available
                    'B_corr': np.nan,
                    'converged': re_model.converged,
                    'beta_est': re_model.beta,
                    'beta_converged': re_model.converged
                }
                
        except Exception as e:
            # If method fails, record NaN results
            results[method_name] = {
                'sigma2_a': np.nan,
                'sigma2_b': np.nan,
                'A_corr': np.nan,
                'B_corr': np.nan,
                'converged': False,
                'beta_est': np.full_like(true_params['beta'], np.nan),
                'beta_converged': False
            }
    
    return results


def run_comprehensive_study():
    """Run comprehensive delta method study"""
    print("=" * 80)
    print("COMPREHENSIVE DELTA METHOD STUDY")
    print("=" * 80)
    
    # Study parameters
    n_runs = 50  # Number of simulation runs per scenario
    n_rows, n_cols = 40, 30  # Moderate size for stability
    n_covars = 2
    
    true_params = {
        'beta': np.array([0.5, -0.3]),
        'sigma2_a': 0.25,
        'sigma2_b': 0.16
    }
    
    # Methods to compare
    methods = {
        'Delta_Unweighted': {'use_weights': False},
        'Delta_Weighted': {'use_weights': True},
        'MLE_Row_Only': {'effect_type': 'row'},
        'MLE_Col_Only': {'effect_type': 'column'}
    }
    
    # Scenarios to test
    scenarios = [
        {'missing_rate': 0.0, 'name': 'Complete Data'},
        {'missing_rate': 0.2, 'name': '20% Missing'},
        {'missing_rate': 0.4, 'name': '40% Missing'},
        {'missing_rate': 0.6, 'name': '60% Missing'}
    ]
    
    all_results = []
    
    print(f"Running {n_runs} simulations per scenario...")
    print(f"Data size: {n_rows} × {n_cols} = {n_rows * n_cols} observations")
    print(f"True σ²_a = {true_params['sigma2_a']:.3f}, σ²_b = {true_params['sigma2_b']:.3f}")
    print()
    
    for scenario in scenarios:
        print(f"Scenario: {scenario['name']}")
        missing_rate = scenario['missing_rate']
        
        scenario_results = []
        
        # Progress bar for this scenario
        for run in tqdm(range(n_runs), desc=f"{scenario['name'][:10]}", leave=False):
            seed = 1000 + run  # Reproducible seeds
            
            result = run_single_simulation(
                n_rows, n_cols, n_covars, missing_rate, 
                true_params, methods, seed
            )
            
            # Add metadata
            for method_name, method_result in result.items():
                method_result.update({
                    'scenario': scenario['name'],
                    'missing_rate': missing_rate,
                    'run': run,
                    'seed': seed
                })
                scenario_results.append({
                    'method': method_name,
                    **method_result
                })
        
        all_results.extend(scenario_results)
    
    # Convert to DataFrame for analysis
    df = pd.DataFrame(all_results)
    
    return df, true_params


def analyze_results(df, true_params):
    """Analyze the simulation results"""
    print("\n" + "=" * 80)
    print("COMPREHENSIVE ANALYSIS")
    print("=" * 80)
    
    # Remove failed runs
    df_clean = df[df['converged'] == True].copy()
    
    print(f"Total runs: {len(df)}")
    print(f"Successful runs: {len(df_clean)} ({100 * len(df_clean) / len(df):.1f}%)")
    print()
    
    # Calculate performance metrics
    df_clean['sigma2_a_bias'] = (df_clean['sigma2_a'] / true_params['sigma2_a'] - 1) * 100
    df_clean['sigma2_b_bias'] = (df_clean['sigma2_b'] / true_params['sigma2_b'] - 1) * 100
    df_clean['sigma2_a_abs_bias'] = np.abs(df_clean['sigma2_a_bias'])
    df_clean['sigma2_b_abs_bias'] = np.abs(df_clean['sigma2_b_bias'])
    
    # Summary statistics by method and scenario
    summary_stats = df_clean.groupby(['method', 'scenario']).agg({
        'sigma2_a': ['mean', 'std'],
        'sigma2_b': ['mean', 'std'],
        'sigma2_a_bias': ['mean', 'std'],
        'sigma2_b_bias': ['mean', 'std'],
        'sigma2_a_abs_bias': 'mean',
        'sigma2_b_abs_bias': 'mean',
        'A_corr': 'mean',
        'B_corr': 'mean',
        'converged': 'sum'
    }).round(4)
    
    print("SUMMARY STATISTICS BY METHOD AND SCENARIO")
    print("=" * 50)
    print(summary_stats)
    print()
    
    # Method comparison (averaged across scenarios)
    method_comparison = df_clean.groupby('method').agg({
        'sigma2_a_bias': ['mean', 'std'],
        'sigma2_b_bias': ['mean', 'std'],
        'sigma2_a_abs_bias': 'mean',
        'sigma2_b_abs_bias': 'mean',
        'A_corr': 'mean',
        'B_corr': 'mean',
        'converged': lambda x: f"{sum(x)}/{len(x)}"
    }).round(4)
    
    print("METHOD COMPARISON (AVERAGED ACROSS SCENARIOS)")
    print("=" * 50)
    print(method_comparison)
    print()
    
    # Delta method specific analysis
    delta_methods = df_clean[df_clean['method'].str.startswith('Delta')].copy()
    
    if not delta_methods.empty:
        print("DELTA METHOD COMPARISON: WEIGHTED vs UNWEIGHTED")
        print("=" * 50)
        
        delta_comparison = delta_methods.groupby(['method', 'scenario']).agg({
            'sigma2_a_bias': 'mean',
            'sigma2_b_bias': 'mean',
            'sigma2_a_abs_bias': 'mean',
            'sigma2_b_abs_bias': 'mean',
            'A_corr': 'mean',
            'B_corr': 'mean'
        }).round(3)
        
        print(delta_comparison)
        print()
        
        # Statistical test for weighted vs unweighted
        from scipy.stats import ttest_rel
        
        for scenario in delta_methods['scenario'].unique():
            scenario_data = delta_methods[delta_methods['scenario'] == scenario]
            
            if len(scenario_data['method'].unique()) >= 2:
                weighted_data = scenario_data[scenario_data['method'] == 'Delta_Weighted']
                unweighted_data = scenario_data[scenario_data['method'] == 'Delta_Unweighted']
                
                if len(weighted_data) > 0 and len(unweighted_data) > 0:
                    # Test difference in absolute bias for σ²_a
                    try:
                        t_stat_a, p_val_a = ttest_rel(
                            weighted_data['sigma2_a_abs_bias'].values,
                            unweighted_data['sigma2_a_abs_bias'].values
                        )
                        t_stat_b, p_val_b = ttest_rel(
                            weighted_data['sigma2_b_abs_bias'].values,
                            unweighted_data['sigma2_b_abs_bias'].values
                        )
                        
                        print(f"{scenario} - Weighted vs Unweighted (paired t-test):")
                        print(f"  σ²_a absolute bias: t={t_stat_a:.3f}, p={p_val_a:.4f}")
                        print(f"  σ²_b absolute bias: t={t_stat_b:.3f}, p={p_val_b:.4f}")
                        print()
                    except:
                        pass
    
    return df_clean, summary_stats


def create_comprehensive_visualization(df_clean, true_params):
    """Create comprehensive visualizations"""
    fig = plt.figure(figsize=(16, 12))
    
    # Set up the grid
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # 1. Bias comparison by method and scenario
    ax1 = fig.add_subplot(gs[0, :2])
    
    # Focus on Delta methods for main comparison
    delta_data = df_clean[df_clean['method'].str.startswith('Delta')]
    
    if not delta_data.empty:
        sns.boxplot(data=delta_data, x='scenario', y='sigma2_a_bias', 
                   hue='method', ax=ax1)
        ax1.set_title('σ²_a Bias: Weighted vs Unweighted Delta Method', fontweight='bold')
        ax1.set_ylabel('Bias (%)')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax1.grid(True, alpha=0.3)
    
    # 2. σ²_b Bias comparison
    ax2 = fig.add_subplot(gs[0, 2:])
    
    if not delta_data.empty:
        sns.boxplot(data=delta_data, x='scenario', y='sigma2_b_bias', 
                   hue='method', ax=ax2)
        ax2.set_title('σ²_b Bias: Weighted vs Unweighted Delta Method', fontweight='bold')
        ax2.set_ylabel('Bias (%)')
        ax2.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax2.grid(True, alpha=0.3)
    
    # 3. Absolute bias summary
    ax3 = fig.add_subplot(gs[1, :2])
    
    # Calculate mean absolute bias by method and scenario
    abs_bias_summary = df_clean.groupby(['method', 'scenario']).agg({
        'sigma2_a_abs_bias': 'mean',
        'sigma2_b_abs_bias': 'mean'
    }).reset_index()
    
    # Create a combined absolute bias metric
    abs_bias_summary['combined_abs_bias'] = (
        abs_bias_summary['sigma2_a_abs_bias'] + abs_bias_summary['sigma2_b_abs_bias']
    ) / 2
    
    sns.barplot(data=abs_bias_summary, x='scenario', y='combined_abs_bias', 
                hue='method', ax=ax3)
    ax3.set_title('Average Absolute Bias (Both Variances)', fontweight='bold')
    ax3.set_ylabel('Mean |Bias| (%)')
    ax3.grid(True, alpha=0.3)
    plt.setp(ax3.get_xticklabels(), rotation=45)
    
    # 4. Effect correlation comparison
    ax4 = fig.add_subplot(gs[1, 2:])
    
    # Only show delta methods for effect correlations
    if not delta_data.empty:
        corr_data = delta_data.melt(
            id_vars=['method', 'scenario'], 
            value_vars=['A_corr', 'B_corr'],
            var_name='effect_type', value_name='correlation'
        )
        corr_data['effect_type'] = corr_data['effect_type'].map({'A_corr': 'Row Effects', 'B_corr': 'Col Effects'})
        
        sns.boxplot(data=corr_data, x='scenario', y='correlation', 
                   hue='method', ax=ax4)
        ax4.set_title('Effect Recovery: Correlation with True Effects', fontweight='bold')
        ax4.set_ylabel('Correlation')
        ax4.set_ylim(0, 1)
        ax4.grid(True, alpha=0.3)
        plt.setp(ax4.get_xticklabels(), rotation=45)
    
    # 5. Variance estimates vs true values
    ax5 = fig.add_subplot(gs[2, :2])
    
    # Scatter plot of estimates vs true values for delta methods
    if not delta_data.empty:
        ax5.scatter(delta_data[delta_data['method'] == 'Delta_Unweighted']['sigma2_a'], 
                   delta_data[delta_data['method'] == 'Delta_Unweighted']['sigma2_b'], 
                   alpha=0.6, label='Unweighted', s=30)
        ax5.scatter(delta_data[delta_data['method'] == 'Delta_Weighted']['sigma2_a'], 
                   delta_data[delta_data['method'] == 'Delta_Weighted']['sigma2_b'], 
                   alpha=0.6, label='Weighted', s=30)
        
        # True values
        ax5.axvline(x=true_params['sigma2_a'], color='red', linestyle='--', alpha=0.8, label='True σ²_a')
        ax5.axhline(y=true_params['sigma2_b'], color='blue', linestyle='--', alpha=0.8, label='True σ²_b')
        ax5.scatter([true_params['sigma2_a']], [true_params['sigma2_b']], 
                   color='black', s=100, marker='x', linewidth=3, label='True Values')
        
        ax5.set_xlabel('σ²_a Estimate')
        ax5.set_ylabel('σ²_b Estimate')
        ax5.set_title('Variance Estimates: All Runs', fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. Convergence rates
    ax6 = fig.add_subplot(gs[2, 2:])
    
    convergence_rates = df.groupby(['method', 'scenario'])['converged'].agg(['sum', 'count']).reset_index()
    convergence_rates['success_rate'] = convergence_rates['sum'] / convergence_rates['count'] * 100
    
    sns.barplot(data=convergence_rates, x='scenario', y='success_rate', 
                hue='method', ax=ax6)
    ax6.set_title('Convergence Success Rates', fontweight='bold')
    ax6.set_ylabel('Success Rate (%)')
    ax6.set_ylim(0, 105)
    ax6.grid(True, alpha=0.3)
    plt.setp(ax6.get_xticklabels(), rotation=45)
    
    # Add text annotation with key findings
    fig.text(0.02, 0.02, 
             f"True Values: σ²_a = {true_params['sigma2_a']:.3f}, σ²_b = {true_params['sigma2_b']:.3f}\n"
             f"Based on {len(df_clean)} successful runs out of {len(df)} total runs",
             fontsize=10, style='italic')
    
    plt.suptitle('Comprehensive Delta Method Evaluation', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('results/comprehensive_delta_method_evaluation.png', dpi=300, bbox_inches='tight')
    print("Comprehensive visualization saved to results/comprehensive_delta_method_evaluation.png")


def save_detailed_results(df_clean, summary_stats):
    """Save detailed results to CSV files"""
    # Save raw results
    df_clean.to_csv('results/comprehensive_delta_method_results.csv', index=False)
    print("Detailed results saved to results/comprehensive_delta_method_results.csv")
    
    # Save summary statistics
    summary_stats.to_csv('results/comprehensive_delta_method_summary.csv')
    print("Summary statistics saved to results/comprehensive_delta_method_summary.csv")


if __name__ == "__main__":
    # Run the comprehensive study
    df, true_params = run_comprehensive_study()
    
    # Analyze results
    df_clean, summary_stats = analyze_results(df, true_params)
    
    # Create visualizations
    create_comprehensive_visualization(df_clean, true_params)
    
    # Save results
    save_detailed_results(df_clean, summary_stats)
    
    print("\n" + "=" * 80)
    print("STUDY COMPLETE")
    print("=" * 80)
    print("Key files generated:")
    print("- results/comprehensive_delta_method_evaluation.png")
    print("- results/comprehensive_delta_method_results.csv") 
    print("- results/comprehensive_delta_method_summary.csv")
    print("\nReview the visualization and summary statistics to determine")
    print("which delta method approach works best for your use case.")