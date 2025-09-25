"""
Comprehensive Bias Correction Validation Study

This script implements the crucial missing experiment: validating whether
bias-corrected coefficients β̂ = γ̂√(1 + σ̂_A² + σ̂_B²) actually work in practice.

Key Comparisons:
1. β̂ vs true β (convergence validation)
2. γ̂ bootstrap vs β̂ bootstrap (coverage comparison)
3. Use cases: γ̂ for hypothesis testing, β̂ for true effect confidence intervals

Author: Automated Analysis System
Date: December 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import our validated delta method
import sys
import os
sys.path.append('/Users/shihaoyang/Workspace/probitBootstrap')
from test_delta_method_effects import DeltaMethodEffects


class BiasCorrection:
    """Implements bias correction for probit coefficients"""
    
    def __init__(self):
        self.delta_method = DeltaMethodEffects(use_weights=True)
    
    def correct_coefficients(self, gamma_hat, sigma_A_sq_hat, sigma_B_sq_hat):
        """
        Apply bias correction: β̂ = γ̂ * √(1 + σ̂_A² + σ̂_B²)
        
        Returns:
            beta_hat: Bias-corrected coefficients
            correction_factor: The correction factor applied
        """
        correction_factor = np.sqrt(1 + sigma_A_sq_hat + sigma_B_sq_hat)
        beta_hat = gamma_hat * correction_factor
        return beta_hat, correction_factor


class BiasCorrectionsValidation:
    """
    Comprehensive validation of bias correction approach
    """
    
    def __init__(self, n_bootstrap=200, n_simulations=100, seed=42):
        self.n_bootstrap = n_bootstrap
        self.n_simulations = n_simulations
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.bias_corrector = BiasCorrection()
        
    def simulate_data(self, n_obs=5000, n_rows=100, n_cols=80, 
                     beta_true=None, sigma_A=0.8, sigma_B=0.6,
                     missing_rate=0.2):
        """
        Generate crossed random effects probit data
        
        Returns true β, attenuated γ, and simulated data
        """
        if beta_true is None:
            # More interesting coefficients for validation
            beta_true = np.array([0.5, -0.3, 0.4, -0.2])  # True coefficients
        
        p = len(beta_true)
        
        # Calculate attenuated coefficients (what marginal probit estimates)
        gamma_true = beta_true / np.sqrt(1 + sigma_A**2 + sigma_B**2)
        
        # Generate random effects
        a_i = self.rng.normal(0, sigma_A, n_rows)  # Row effects
        b_j = self.rng.normal(0, sigma_B, n_cols)  # Column effects
        
        # Generate observation indices (sparse sampling)
        n_potential = n_rows * n_cols
        n_observed = min(n_obs, int(n_potential * (1 - missing_rate)))
        
        all_indices = [(i, j) for i in range(n_rows) for j in range(n_cols)]
        observed_indices = self.rng.choice(len(all_indices), n_observed, replace=False)
        obs_indices = [all_indices[idx] for idx in observed_indices]
        
        # Generate covariates and responses
        Y = []
        X = []
        row_indices = []
        col_indices = []
        
        for idx_pos, (i, j) in enumerate(obs_indices):
            # Generate covariates (include intercept)
            x_ij = np.concatenate([[1], self.rng.normal(0, 1, p-1)])
            
            # True linear predictor with random effects
            eta_true = x_ij @ beta_true + a_i[i] + b_j[j]
            prob_true = norm.cdf(eta_true)
            y_ij = self.rng.binomial(1, prob_true)
            
            X.append(x_ij)
            Y.append(y_ij)
            row_indices.append(i)
            col_indices.append(j)
        
        return {
            'Y': np.array(Y),
            'X': np.array(X),
            'row_indices': np.array(row_indices),
            'col_indices': np.array(col_indices),
            'beta_true': beta_true,
            'gamma_true': gamma_true,
            'sigma_A_true': sigma_A,
            'sigma_B_true': sigma_B,
            'n_rows': n_rows,
            'n_cols': n_cols
        }
    
    def fit_marginal_probit(self, Y, X):
        """Fit marginal probit model to estimate γ"""
        from sklearn.linear_model import LogisticRegression
        from scipy.optimize import minimize
        
        def neg_log_likelihood(gamma, Y, X):
            eta = X @ gamma
            # Avoid numerical overflow
            eta = np.clip(eta, -10, 10)
            p = norm.cdf(eta)
            p = np.clip(p, 1e-10, 1-1e-10)
            return -np.sum(Y * np.log(p) + (1-Y) * np.log(1-p))
        
        # Initialize with logistic regression (scaled)
        logit_model = LogisticRegression(fit_intercept=False, max_iter=1000)
        logit_model.fit(X, Y)
        # Scale logistic to probit (approximate)
        init_gamma = logit_model.coef_[0] * (np.pi / (3**0.5))
        
        # Optimize probit likelihood
        result = minimize(neg_log_likelihood, init_gamma, args=(Y, X), 
                         method='BFGS')
        return result.x
    
    def _estimate_effects_sparse(self, Y, X, gamma, row_indices, col_indices, n_rows, n_cols):
        """
        Estimate row and column effects for sparse data using delta method
        """
        from scipy import stats
        
        # Compute pseudo-residuals
        eta = X @ gamma
        p_hat = stats.norm.cdf(eta)
        phi_hat = stats.norm.pdf(eta)
        
        # Use epsilon to avoid division by zero
        epsilon = 1e-6
        phi_safe = np.maximum(phi_hat, epsilon)
        residuals = (Y - p_hat) / phi_safe
        
        # Initialize effects
        row_effects = np.zeros(n_rows)
        col_effects = np.zeros(n_cols)
        row_counts = np.zeros(n_rows)
        col_counts = np.zeros(n_cols)
        
        # Accumulate residuals by row and column
        for idx in range(len(Y)):
            i, j = row_indices[idx], col_indices[idx]
            row_effects[i] += residuals[idx]
            col_effects[j] += residuals[idx]
            row_counts[i] += 1
            col_counts[j] += 1
        
        # Average residuals
        row_effects = np.where(row_counts > 0, row_effects / row_counts, 0)
        col_effects = np.where(col_counts > 0, col_effects / col_counts, 0)
        
        # Center effects (important for identifiability)
        if np.sum(row_counts > 0) > 0:
            row_effects = row_effects - np.mean(row_effects[row_counts > 0])
        if np.sum(col_counts > 0) > 0:
            col_effects = col_effects - np.mean(col_effects[col_counts > 0])
        
        return row_effects, col_effects

    def bootstrap_coefficients(self, data, coefficient_type='gamma'):
        """
        Bootstrap either γ̂ or β̂ coefficients
        
        coefficient_type: 'gamma' for attenuated, 'beta' for bias-corrected
        """
        Y, X = data['Y'], data['X']
        row_indices, col_indices = data['row_indices'], data['col_indices']
        n_obs = len(Y)
        
        bootstrap_estimates = []
        correction_factors = []
        
        for b in range(self.n_bootstrap):
            # Bootstrap resample
            boot_idx = self.rng.choice(n_obs, n_obs, replace=True)
            Y_boot = Y[boot_idx]
            X_boot = X[boot_idx]
            row_boot = row_indices[boot_idx]
            col_boot = col_indices[boot_idx]
            
            try:
                # Fit marginal probit
                gamma_boot = self.fit_marginal_probit(Y_boot, X_boot)
                
                if coefficient_type == 'beta':
                    # Estimate variance components using delta method
                    try:
                        row_effects, col_effects = self._estimate_effects_sparse(
                            Y_boot, X_boot, gamma_boot, 
                            row_boot, col_boot,
                            data['n_rows'], data['n_cols']
                        )
                        
                        sigma_A_sq_boot = np.var(row_effects) if len(row_effects) > 1 else 0.1
                        sigma_B_sq_boot = np.var(col_effects) if len(col_effects) > 1 else 0.1
                        
                        # Apply bias correction
                        beta_boot, correction_factor = self.bias_corrector.correct_coefficients(
                            gamma_boot, sigma_A_sq_boot, sigma_B_sq_boot
                        )
                        bootstrap_estimates.append(beta_boot)
                        correction_factors.append(correction_factor)
                        
                    except Exception as e:
                        # If delta method fails, skip this bootstrap sample
                        continue
                        
                else:  # gamma
                    bootstrap_estimates.append(gamma_boot)
                    correction_factors.append(1.0)  # No correction for gamma
                    
            except Exception as e:
                # Skip failed bootstrap samples
                continue
        
        if len(bootstrap_estimates) == 0:
            raise ValueError(f"All bootstrap samples failed for {coefficient_type}")
            
        return np.array(bootstrap_estimates), np.array(correction_factors)
    
    def compute_coverage(self, bootstrap_estimates, true_values, confidence_level=0.95):
        """Compute bootstrap confidence interval coverage"""
        alpha = 1 - confidence_level
        n_params = len(true_values)
        coverage = np.zeros(n_params)
        ci_lower = np.zeros(n_params)
        ci_upper = np.zeros(n_params)
        
        for p in range(n_params):
            if bootstrap_estimates.shape[0] > 10:  # Need enough bootstrap samples
                lower = np.percentile(bootstrap_estimates[:, p], 100 * alpha/2)
                upper = np.percentile(bootstrap_estimates[:, p], 100 * (1 - alpha/2))
                coverage[p] = (lower <= true_values[p]) & (true_values[p] <= upper)
                ci_lower[p] = lower
                ci_upper[p] = upper
            else:
                coverage[p] = np.nan
        
        return coverage, ci_lower, ci_upper
    
    def run_validation_study(self):
        """Run comprehensive bias correction validation"""
        print("🚀 Starting Comprehensive Bias Correction Validation")
        print("="*60)
        
        results = []
        
        # Test different scenarios
        scenarios = [
            {'n_obs': 3000, 'missing_rate': 0.0, 'sigma_A': 0.6, 'sigma_B': 0.4, 'name': 'Small_Complete'},
            {'n_obs': 3000, 'missing_rate': 0.2, 'sigma_A': 0.6, 'sigma_B': 0.4, 'name': 'Small_20Missing'},
            {'n_obs': 8000, 'missing_rate': 0.0, 'sigma_A': 0.8, 'sigma_B': 0.6, 'name': 'Large_Complete'},
            {'n_obs': 8000, 'missing_rate': 0.3, 'sigma_A': 0.8, 'sigma_B': 0.6, 'name': 'Large_30Missing'},
        ]
        
        for scenario in scenarios:
            print(f"\n📊 Testing Scenario: {scenario['name']}")
            print(f"   N={scenario['n_obs']}, Missing={scenario['missing_rate']*100:.0f}%, "
                  f"σA={scenario['sigma_A']}, σB={scenario['sigma_B']}")
            
            scenario_results = []
            
            for sim in tqdm(range(self.n_simulations), desc="Simulations"):
                try:
                    # Generate data
                    data = self.simulate_data(
                        n_obs=scenario['n_obs'],
                        missing_rate=scenario['missing_rate'],
                        sigma_A=scenario['sigma_A'],
                        sigma_B=scenario['sigma_B']
                    )
                    
                    # Fit marginal probit (γ̂)
                    gamma_hat = self.fit_marginal_probit(data['Y'], data['X'])
                    
                    # Estimate variance components
                    try:
                        row_effects, col_effects = self._estimate_effects_sparse(
                            data['Y'], data['X'], gamma_hat,
                            data['row_indices'], data['col_indices'],
                            data['n_rows'], data['n_cols']
                        )
                        
                        sigma_A_sq_hat = np.var(row_effects) if len(row_effects) > 1 else 0.1
                        sigma_B_sq_hat = np.var(col_effects) if len(col_effects) > 1 else 0.1
                        
                        # Bias-corrected coefficients
                        beta_hat, correction_factor = self.bias_corrector.correct_coefficients(
                            gamma_hat, sigma_A_sq_hat, sigma_B_sq_hat
                        )
                        
                        # Bootstrap γ̂
                        try:
                            gamma_bootstrap, _ = self.bootstrap_coefficients(data, 'gamma')
                            gamma_coverage, gamma_ci_lower, gamma_ci_upper = self.compute_coverage(
                                gamma_bootstrap, data['gamma_true']
                            )
                        except:
                            gamma_coverage = np.full(len(data['gamma_true']), np.nan)
                            gamma_ci_lower = gamma_ci_upper = np.full(len(data['gamma_true']), np.nan)
                        
                        # Bootstrap β̂
                        try:
                            beta_bootstrap, correction_factors = self.bootstrap_coefficients(data, 'beta')
                            beta_coverage, beta_ci_lower, beta_ci_upper = self.compute_coverage(
                                beta_bootstrap, data['beta_true']
                            )
                        except:
                            beta_coverage = np.full(len(data['beta_true']), np.nan)
                            beta_ci_lower = beta_ci_upper = np.full(len(data['beta_true']), np.nan)
                        
                        # Store results
                        for p in range(len(data['beta_true'])):
                            scenario_results.append({
                                'scenario': scenario['name'],
                                'simulation': sim,
                                'parameter': p,
                                'beta_true': data['beta_true'][p],
                                'gamma_true': data['gamma_true'][p],
                                'beta_hat': beta_hat[p],
                                'gamma_hat': gamma_hat[p],
                                'correction_factor': correction_factor,
                                'sigma_A_hat': np.sqrt(sigma_A_sq_hat),
                                'sigma_B_hat': np.sqrt(sigma_B_sq_hat),
                                'gamma_coverage': gamma_coverage[p],
                                'beta_coverage': beta_coverage[p],
                                'gamma_ci_width': gamma_ci_upper[p] - gamma_ci_lower[p],
                                'beta_ci_width': beta_ci_upper[p] - beta_ci_lower[p],
                                'bias_beta': beta_hat[p] - data['beta_true'][p],
                                'bias_gamma': gamma_hat[p] - data['gamma_true'][p]
                            })
                            
                    except Exception as e:
                        print(f"   ⚠️  Delta method failed in sim {sim}: {e}")
                        continue
                        
                except Exception as e:
                    print(f"   ⚠️  Simulation {sim} failed: {e}")
                    continue
            
            results.extend(scenario_results)
        
        return pd.DataFrame(results)
    
    def analyze_results(self, results_df):
        """Analyze validation results and create summary"""
        print("\n" + "="*60)
        print("📈 BIAS CORRECTION VALIDATION RESULTS")
        print("="*60)
        
        # Overall summary by scenario
        summary = results_df.groupby(['scenario', 'parameter']).agg({
            'beta_true': 'first',
            'gamma_true': 'first',
            'beta_hat': ['mean', 'std'],
            'gamma_hat': ['mean', 'std'],
            'bias_beta': ['mean', 'std'],
            'bias_gamma': ['mean', 'std'],
            'beta_coverage': ['mean', 'count'],
            'gamma_coverage': ['mean', 'count'],
            'correction_factor': ['mean', 'std'],
            'sigma_A_hat': ['mean', 'std'],
            'sigma_B_hat': ['mean', 'std']
        }).round(4)
        
        print("\n🎯 KEY FINDINGS:")
        print("-" * 40)
        
        # Check convergence
        for scenario in results_df['scenario'].unique():
            scenario_data = results_df[results_df['scenario'] == scenario]
            print(f"\n📊 {scenario}:")
            
            for p in sorted(scenario_data['parameter'].unique()):
                param_data = scenario_data[scenario_data['parameter'] == p]
                if len(param_data) > 0:
                    beta_true = param_data['beta_true'].iloc[0]
                    gamma_true = param_data['gamma_true'].iloc[0]
                    
                    beta_bias = param_data['bias_beta'].mean()
                    gamma_bias = param_data['bias_gamma'].mean()
                    
                    beta_coverage = param_data['beta_coverage'].mean()
                    gamma_coverage = param_data['gamma_coverage'].mean()
                    
                    print(f"   Parameter {p}: β_true={beta_true:.3f}, γ_true={gamma_true:.3f}")
                    print(f"     β̂ bias: {beta_bias:.4f}, coverage: {beta_coverage:.3f}")
                    print(f"     γ̂ bias: {gamma_bias:.4f}, coverage: {gamma_coverage:.3f}")
        
        return summary
    
    def create_visualizations(self, results_df, save_path='results/bias_correction_validation.png'):
        """Create comprehensive validation visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Bias comparison
        ax1 = axes[0, 0]
        bias_data = []
        for scenario in results_df['scenario'].unique():
            scenario_data = results_df[results_df['scenario'] == scenario]
            for coef_type in ['beta', 'gamma']:
                bias_col = f'bias_{coef_type}'
                for _, row in scenario_data.iterrows():
                    bias_data.append({
                        'scenario': scenario,
                        'coefficient_type': coef_type,
                        'bias': row[bias_col],
                        'parameter': row['parameter']
                    })
        
        bias_df = pd.DataFrame(bias_data)
        sns.boxplot(data=bias_df, x='scenario', y='bias', hue='coefficient_type', ax=ax1)
        ax1.set_title('Bias Comparison: β̂ vs γ̂')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Coverage comparison
        ax2 = axes[0, 1]
        coverage_data = []
        for scenario in results_df['scenario'].unique():
            scenario_data = results_df[results_df['scenario'] == scenario]
            beta_cov = scenario_data['beta_coverage'].mean()
            gamma_cov = scenario_data['gamma_coverage'].mean()
            
            coverage_data.extend([
                {'scenario': scenario, 'coefficient_type': 'beta', 'coverage': beta_cov},
                {'scenario': scenario, 'coefficient_type': 'gamma', 'coverage': gamma_cov}
            ])
        
        coverage_df = pd.DataFrame(coverage_data)
        sns.barplot(data=coverage_df, x='scenario', y='coverage', hue='coefficient_type', ax=ax2)
        ax2.set_title('Bootstrap Coverage Comparison')
        ax2.axhline(y=0.95, color='red', linestyle='--', alpha=0.7, label='Nominal 95%')
        ax2.set_ylim(0.8, 1.0)
        ax2.tick_params(axis='x', rotation=45)
        ax2.legend()
        
        # 3. Convergence plot
        ax3 = axes[0, 2]
        for scenario in results_df['scenario'].unique():
            scenario_data = results_df[results_df['scenario'] == scenario]
            param_0_data = scenario_data[scenario_data['parameter'] == 0]  # Focus on first parameter
            
            if len(param_0_data) > 0:
                # Rolling mean to show convergence
                beta_estimates = param_0_data['beta_hat'].values
                true_beta = param_0_data['beta_true'].iloc[0]
                
                cumulative_mean = np.cumsum(beta_estimates) / np.arange(1, len(beta_estimates) + 1)
                ax3.plot(cumulative_mean, label=f'{scenario}', alpha=0.7)
        
        if len(results_df) > 0:
            first_param_data = results_df[results_df['parameter'] == 0]
            if len(first_param_data) > 0:
                true_beta_0 = first_param_data['beta_true'].iloc[0]
                ax3.axhline(y=true_beta_0, color='red', linestyle='--', alpha=0.7, label='True β₀')
        
        ax3.set_title('β̂ Convergence (Parameter 0)')
        ax3.set_xlabel('Simulation')
        ax3.set_ylabel('Cumulative Mean β̂₀')
        ax3.legend()
        
        # 4. Correction factors
        ax4 = axes[1, 0]
        correction_data = results_df.groupby('scenario')['correction_factor'].apply(list).reset_index()
        for _, row in correction_data.iterrows():
            ax4.hist(row['correction_factor'], alpha=0.6, label=row['scenario'], bins=20)
        ax4.set_title('Correction Factors Distribution')
        ax4.set_xlabel('Correction Factor √(1 + σ̂ₐ² + σ̂ᵦ²)')
        ax4.legend()
        
        # 5. Variance estimates
        ax5 = axes[1, 1]
        var_data = []
        for scenario in results_df['scenario'].unique():
            scenario_data = results_df[results_df['scenario'] == scenario]
            for _, row in scenario_data.iterrows():
                var_data.extend([
                    {'scenario': scenario, 'variance_type': 'σ̂ₐ', 'estimate': row['sigma_A_hat']},
                    {'scenario': scenario, 'variance_type': 'σ̂ᵦ', 'estimate': row['sigma_B_hat']}
                ])
        
        var_df = pd.DataFrame(var_data)
        sns.boxplot(data=var_df, x='scenario', y='estimate', hue='variance_type', ax=ax5)
        ax5.set_title('Variance Component Estimates')
        ax5.tick_params(axis='x', rotation=45)
        
        # 6. Truth vs Estimates scatter
        ax6 = axes[1, 2]
        # Focus on first parameter for clarity
        param_0_data = results_df[results_df['parameter'] == 0]
        if len(param_0_data) > 0:
            ax6.scatter(param_0_data['beta_true'], param_0_data['beta_hat'], 
                       alpha=0.6, label='β̂ vs β_true')
            ax6.scatter(param_0_data['gamma_true'], param_0_data['gamma_hat'], 
                       alpha=0.6, label='γ̂ vs γ_true')
            
            # Add diagonal line
            all_values = np.concatenate([param_0_data['beta_true'], param_0_data['gamma_true']])
            lims = [np.min(all_values), np.max(all_values)]
            ax6.plot(lims, lims, 'r--', alpha=0.7, zorder=0)
            
            ax6.set_xlabel('True Values')
            ax6.set_ylabel('Estimates')
            ax6.set_title('Truth vs Estimates (Parameter 0)')
            ax6.legend()
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig


def main():
    """Run the complete bias correction validation study"""
    print("🧪 COMPREHENSIVE BIAS CORRECTION VALIDATION")
    print("=" * 60)
    
    # Initialize validation study
    validator = BiasCorrectionsValidation(
        n_bootstrap=150,  # Reduced for initial testing
        n_simulations=50,  # Reduced for initial testing
        seed=42
    )
    
    # Run validation study
    results_df = validator.run_validation_study()
    
    if len(results_df) == 0:
        print("❌ No valid results obtained!")
        return
    
    # Analyze results
    summary = validator.analyze_results(results_df)
    
    # Create visualizations
    validator.create_visualizations(results_df)
    
    # Save detailed results
    results_df.to_csv('results/bias_correction_validation_detailed.csv', index=False)
    summary.to_csv('results/bias_correction_validation_summary.csv')
    
    print(f"\n✅ Validation complete!")
    print(f"📁 Detailed results: results/bias_correction_validation_detailed.csv")
    print(f"📁 Summary: results/bias_correction_validation_summary.csv")  
    print(f"📊 Visualization: results/bias_correction_validation.png")


if __name__ == "__main__":
    main()