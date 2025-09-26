#!/usr/bin/env python3
"""
Comprehensive Marginal Probit Analysis with Bootstrap Calibration

This unified script combines:
1. Marginal probit bias verification with theoretical relationships
2. Bootstrap uncertainty calibration testing with null coefficients  
3. Delta method variance component estimation with interval coverage
4. Comprehensive visualizations including sigma_A, sigma_B, and scaling factors

Key features:
- Tests γ = β / √(1 + σ_A² + σ_B²) relationship
- Combined bootstrap for both gamma and variance components
- Coverage analysis for confidence intervals
- Type I error and power analysis for null vs non-null coefficients
- Comprehensive visualizations including variance component histograms
"""

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import sys
import os
from scipy.stats import norm, t
import pandas as pd
from tqdm import tqdm
import warnings
from functools import partial
from datetime import datetime
import gc  # For memory management in large-scale runs

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from probit_models import simulate_probit_data, MarginalProbit
from src.delta_method import DeltaMethodEffects
from src.interruption_handler import InterruptionHandler

# =============================================================================
# SIMULATION PARAMETERS - UNIFIED CONFIGURATION
# =============================================================================

# Core simulation parameters - LARGE SCALE PRODUCTION
N_SIMULATIONS = 100            # Number of repeated simulations (full large-scale analysis)
N_OBS = 8000                  # Number of observations per simulation (increased for stability)
N_ROWS = 100                   # Number of row effects (increased)
N_COLS = 500                   # Number of column effects (increased)
N_FEATURES = 6                 # Total features (4 non-zero + 2 null)
DENSITY = 0.4                  # Sparsity of (row, col) combinations (increased for more data)
RANDOM_SEED = 42               # For reproducibility

# Bootstrap parameters - LARGE SCALE PRODUCTION
N_BOOTSTRAP = 100              # Bootstrap samples per simulation (full large-scale analysis)
ALPHA = 0.10                   # Significance level for CIs (90% intervals)

# True parameters - INCLUDING NULL COEFFICIENTS FOR CALIBRATION
TRUE_BETA = np.array([-0.5, 0.8, -0.3, 0.6, 0.0, 0.0])  # Last 2 are null
TRUE_SIGMA_A = 0.4            # Row effect std dev
TRUE_SIGMA_B = 0.3            # Column effect std dev

# Parameter categorization
NULL_INDICES = [4, 5]         # Indices of null coefficients
NON_NULL_INDICES = [0, 1, 2, 3]  # Indices of non-null coefficients

# =============================================================================
# THEORETICAL COMPUTATIONS
# =============================================================================

def compute_theoretical_values():
    """Compute all theoretical values for bias analysis."""
    true_sigma_total = np.sqrt(1 + TRUE_SIGMA_A**2 + TRUE_SIGMA_B**2)
    theoretical_gamma = TRUE_BETA / true_sigma_total
    theoretical_bias = theoretical_gamma - TRUE_BETA
    scale_factor = 1 / true_sigma_total
    
    return {
        'gamma': theoretical_gamma,
        'bias': theoretical_bias,
        'scale_factor': scale_factor,
        'sigma_total': true_sigma_total
    }

# =============================================================================
# UNIFIED BOOTSTRAP FRAMEWORK
# =============================================================================

class UnifiedBootstrap:
    """
    Combined bootstrap approach for marginal probit and delta method analysis.
    
    Performs standard bootstrap resampling while maintaining consistency
    between gamma estimation and variance component estimation.
    """
    
    def __init__(self, n_bootstrap=100, alpha=0.05, max_delta_sweeps=20):
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self.max_delta_sweeps = max_delta_sweeps
    
    def bootstrap_analysis(self, X, y, row_indices, col_indices, n_rows, n_cols, verbose=False):
        """
        Perform unified bootstrap analysis for both gamma and variance components.
        
        Returns
        -------
        dict : Complete bootstrap results
        """
        # Fit original models
        if verbose:
            print("  Fitting original marginal probit model...")
        marginal_model = MarginalProbit()
        marginal_model.fit(X, y)
        original_gamma = marginal_model.gamma.copy()
        
        # Original delta method estimation
        if verbose:
            print("  Fitting original delta method model...")
        delta_estimates = None
        try:
            delta_model = DeltaMethodEffects(use_weights=True, max_sweeps=self.max_delta_sweeps)
            delta_model.fit_sparse(X, y, row_indices, col_indices, original_gamma, 
                                 n_rows=n_rows, n_cols=n_cols)
            sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
            
            delta_estimates = {
                'sigma_a': np.sqrt(sigma2_a_est),
                'sigma_b': np.sqrt(sigma2_b_est),
                'converged': delta_model.converged
            }
        except Exception as e:
            if verbose:
                print(f"    Delta method failed: {e}")
        
        # Combined bootstrap resampling
        if verbose:
            print(f"  Running combined bootstrap ({self.n_bootstrap} samples)...")
        
        gamma_bootstrap = np.zeros((self.n_bootstrap, len(original_gamma)))
        delta_sigma_a_bootstrap = []
        delta_sigma_b_bootstrap = []
        scaling_factor_bootstrap = []
        
        n = len(y)
        bootstrap_success_count = 0
        
        for b in range(self.n_bootstrap):
            try:
                # Standard bootstrap resampling
                boot_indices = np.random.choice(n, size=n, replace=True)
                X_boot = X[boot_indices]
                y_boot = y[boot_indices]
                row_boot = row_indices[boot_indices]
                col_boot = col_indices[boot_indices]
                
                # Bootstrap marginal probit
                boot_marginal = MarginalProbit()
                boot_marginal.fit(X_boot, y_boot, max_iter=100)  # Increased iterations for large-scale stability
                gamma_bootstrap[b] = boot_marginal.gamma.copy()
                
                # Bootstrap delta method (if original succeeded)
                if delta_estimates is not None:
                    try:
                        boot_delta = DeltaMethodEffects(use_weights=True, max_sweeps=self.max_delta_sweeps)
                        boot_delta.fit_sparse(X_boot, y_boot, row_boot, col_boot, 
                                            boot_marginal.gamma, n_rows=n_rows, n_cols=n_cols)
                        
                        sigma2_a_boot, sigma2_b_boot = boot_delta.estimate_variances()
                        sigma_a_boot = np.sqrt(sigma2_a_boot)
                        sigma_b_boot = np.sqrt(sigma2_b_boot)
                        
                        delta_sigma_a_bootstrap.append(sigma_a_boot)
                        delta_sigma_b_bootstrap.append(sigma_b_boot)
                        scaling_factor_bootstrap.append(1/np.sqrt(1 + sigma2_a_boot + sigma2_b_boot))
                        
                    except Exception:
                        # Use original estimates for failed bootstrap samples
                        if delta_estimates is not None:
                            delta_sigma_a_bootstrap.append(delta_estimates['sigma_a'])
                            delta_sigma_b_bootstrap.append(delta_estimates['sigma_b'])
                            scaling_factor_bootstrap.append(1/np.sqrt(1 + delta_estimates['sigma_a']**2 + delta_estimates['sigma_b']**2))
                
                bootstrap_success_count += 1
                
            except Exception as e:
                # Handle failed bootstrap samples
                gamma_bootstrap[b] = original_gamma.copy()
                continue
        
        # Compute bootstrap statistics
        gamma_se = np.std(gamma_bootstrap, axis=0, ddof=1)
        gamma_lower = np.percentile(gamma_bootstrap, 100 * self.alpha/2, axis=0)
        gamma_upper = np.percentile(gamma_bootstrap, 100 * (1 - self.alpha/2), axis=0)
        
        # Delta method bootstrap statistics
        delta_bootstrap_results = None
        if len(delta_sigma_a_bootstrap) > 0:
            delta_bootstrap_results = {
                'sigma_a_estimates': np.array(delta_sigma_a_bootstrap),
                'sigma_b_estimates': np.array(delta_sigma_b_bootstrap),
                'scaling_estimates': np.array(scaling_factor_bootstrap),
                'sigma_a_lower': np.percentile(delta_sigma_a_bootstrap, 100 * self.alpha/2),
                'sigma_a_upper': np.percentile(delta_sigma_a_bootstrap, 100 * (1 - self.alpha/2)),
                'sigma_b_lower': np.percentile(delta_sigma_b_bootstrap, 100 * self.alpha/2),
                'sigma_b_upper': np.percentile(delta_sigma_b_bootstrap, 100 * (1 - self.alpha/2)),
                'scaling_lower': np.percentile(scaling_factor_bootstrap, 100 * self.alpha/2),
                'scaling_upper': np.percentile(scaling_factor_bootstrap, 100 * (1 - self.alpha/2))
            }
        
        return {
            'original_gamma': original_gamma,
            'gamma_bootstrap': gamma_bootstrap,
            'gamma_se': gamma_se,
            'gamma_lower': gamma_lower,
            'gamma_upper': gamma_upper,
            'delta_estimates': delta_estimates,
            'delta_bootstrap': delta_bootstrap_results,
            'bootstrap_success_rate': bootstrap_success_count / self.n_bootstrap
        }

# =============================================================================
# SIMULATION EXECUTION
# =============================================================================

def run_unified_simulation(sim_idx, verbose=True):
    """Run a single comprehensive simulation with all analyses."""
    if verbose:
        print(f"\n--- Unified Simulation {sim_idx + 1}/{N_SIMULATIONS} ---")
    
    # Set seed for reproducibility
    np.random.seed(RANDOM_SEED + sim_idx)
    
    try:
        # Generate data
        if verbose:
            print(f"Generating {N_OBS:,} observations...")
        
        X, y, row_indices, col_indices, true_effects = simulate_probit_data(
            n_obs=N_OBS,
            n_rows=N_ROWS,
            n_cols=N_COLS,
            n_features=N_FEATURES,
            beta=TRUE_BETA,
            sigma_A=TRUE_SIGMA_A,
            sigma_B=TRUE_SIGMA_B,
            density=DENSITY,
            random_state=RANDOM_SEED + sim_idx
        )
        
        if verbose:
            print(f"  Data: {X.shape[0]} obs, {len(np.unique(row_indices))} rows, {len(np.unique(col_indices))} cols")
            print(f"  Response rate: {np.mean(y):.3f}")
        
        # Run unified bootstrap analysis
        bootstrap = UnifiedBootstrap(n_bootstrap=N_BOOTSTRAP, alpha=ALPHA, max_delta_sweeps=20)  # Full sweeps for large-scale analysis
        np.random.seed(RANDOM_SEED + sim_idx * 1000)  # Bootstrap-specific seed
        
        results = bootstrap.bootstrap_analysis(X, y, row_indices, col_indices, 
                                             N_ROWS, N_COLS, verbose=verbose)
        
        if verbose:
            print(f"  Bootstrap success rate: {results['bootstrap_success_rate']*100:.1f}%")
            print(f"  Original γ: {results['original_gamma']}")
            if results['delta_estimates']:
                print(f"  σ_A: {results['delta_estimates']['sigma_a']:.4f}")
                print(f"  σ_B: {results['delta_estimates']['sigma_b']:.4f}")
        
        return {
            'success': True,
            'original_gamma': results['original_gamma'],
            'gamma_bootstrap': results['gamma_bootstrap'],
            'gamma_se': results['gamma_se'],
            'gamma_lower': results['gamma_lower'],
            'gamma_upper': results['gamma_upper'],
            'delta_estimates': results['delta_estimates'],
            'delta_bootstrap': results['delta_bootstrap'],
            'bootstrap_success_rate': results['bootstrap_success_rate'],
            'n_obs_actual': X.shape[0],
            'response_rate': np.mean(y)
        }
        
    except Exception as e:
        print(f"  ❌ ERROR in simulation {sim_idx + 1}: {str(e)}")
        return {
            'success': False,
            'sim_idx': sim_idx,
            'error': str(e)
        }

# =============================================================================
# COMPREHENSIVE ANALYSIS
# =============================================================================

def analyze_comprehensive_results(results, theoretical_values):
    """Comprehensive analysis combining bias, coverage, and significance testing."""
    print("\n" + "="*100)
    print("COMPREHENSIVE MARGINAL PROBIT & BOOTSTRAP CALIBRATION ANALYSIS")
    print("="*100)
    
    successful_results = [r for r in results if r.get('success', False)]
    n_successful = len(successful_results)
    
    print(f"\nSimulation Summary:")
    print(f"  Total simulations: {len(results)}")
    print(f"  Successful simulations: {n_successful}")
    print(f"  Success rate: {n_successful/len(results)*100:.1f}%")
    
    if n_successful == 0:
        print("ERROR: No successful simulations!")
        return None
    
    # Extract arrays for analysis
    original_estimates = np.array([r['original_gamma'] for r in successful_results])
    gamma_ses = np.array([r['gamma_se'] for r in successful_results])
    gamma_lower = np.array([r['gamma_lower'] for r in successful_results])
    gamma_upper = np.array([r['gamma_upper'] for r in successful_results])
    
    theoretical_gamma = theoretical_values['gamma']
    theoretical_bias = theoretical_values['bias']
    
    print(f"\n" + "-"*80)
    print("1. MARGINAL PROBIT BIAS ANALYSIS")
    print("-"*80)
    
    print(f"\nTrue Parameters:")
    print(f"  β (true coefficients): {TRUE_BETA}")
    print(f"  σ_A: {TRUE_SIGMA_A}, σ_B: {TRUE_SIGMA_B}")
    print(f"  Scale factor: {theoretical_values['scale_factor']:.6f}")
    print(f"  Non-null indices: {NON_NULL_INDICES}")
    print(f"  Null indices: {NULL_INDICES}")
    
    print(f"\nTheoretical vs Empirical:")
    empirical_mean = np.mean(original_estimates, axis=0)
    empirical_bias = empirical_mean - TRUE_BETA
    bias_error = empirical_bias - theoretical_bias
    
    print(f"  Theoretical γ: {theoretical_gamma}")
    print(f"  Empirical γ (mean): {empirical_mean}")
    print(f"  Theoretical bias: {theoretical_bias}")
    print(f"  Empirical bias: {empirical_bias}")
    print(f"  Bias estimation error: {bias_error}")
    print(f"  Relative bias error (%): {100 * bias_error / np.abs(theoretical_bias)}")
    
    print(f"\n" + "-"*80)
    print("2. BOOTSTRAP INTERVAL COVERAGE ANALYSIS")
    print("-"*80)
    
    # Coverage analysis
    coverage_rates = np.zeros(N_FEATURES)
    for j in range(N_FEATURES):
        true_param = theoretical_gamma[j]
        in_ci = (gamma_lower[:, j] <= true_param) & (true_param <= gamma_upper[:, j])
        coverage_rates[j] = np.mean(in_ci)
    
    print(f"\nBootstrap Interval Coverage ({(1-ALPHA)*100:.0f}% target):")
    for j in range(N_FEATURES):
        param_type = "NULL" if j in NULL_INDICES else "NON-NULL"
        print(f"  γ_{j} ({param_type}): {coverage_rates[j]*100:.1f}% coverage")
    
    print(f"\nOverall Coverage Rates:")
    print(f"  All parameters: {np.mean(coverage_rates)*100:.1f}%")
    print(f"  Non-null parameters: {np.mean(coverage_rates[NON_NULL_INDICES])*100:.1f}%")
    print(f"  Null parameters: {np.mean(coverage_rates[NULL_INDICES])*100:.1f}%")
    
    print(f"\n" + "-"*80)
    print("3. SIGNIFICANCE TEST CALIBRATION")
    print("-"*80)
    
    # Significance testing
    z_stats = original_estimates / gamma_ses
    p_values = 2 * (1 - norm.cdf(np.abs(z_stats)))
    significant = p_values < ALPHA
    rejection_rates = np.mean(significant, axis=0)
    
    print(f"\nSignificance Test Results (α = {ALPHA}):")
    for j in range(N_FEATURES):
        expected = f"~{ALPHA*100:.0f}% (Type I)" if j in NULL_INDICES else "HIGH (Power)"
        print(f"  γ_{j}: {rejection_rates[j]*100:.1f}% rejection rate (expected: {expected})")
    
    print(f"\nCalibration Summary:")
    null_rejection_rate = np.mean(rejection_rates[NULL_INDICES])
    nonnull_rejection_rate = np.mean(rejection_rates[NON_NULL_INDICES])
    print(f"  Type I error rate (null coeffs): {null_rejection_rate*100:.2f}%")
    print(f"  Power (non-null coeffs): {nonnull_rejection_rate*100:.1f}%")
    
    # Delta method analysis
    delta_successful = [r for r in successful_results if r['delta_estimates'] is not None]
    n_delta = len(delta_successful)
    
    print(f"\n" + "-"*80)
    print("4. DELTA METHOD STANDARD DEVIATION COMPONENT ANALYSIS")
    print("-"*80)
    
    if n_delta > 0:
        print(f"\nDelta Method Success Rate: {n_delta}/{n_successful} ({n_delta/n_successful*100:.1f}%)")
        
        # Variance component estimates
        sigma_a_estimates = np.array([r['delta_estimates']['sigma_a'] for r in delta_successful])
        sigma_b_estimates = np.array([r['delta_estimates']['sigma_b'] for r in delta_successful])
        
        print(f"\nStandard Deviation Component Estimates:")
        print(f"  σ_A: {np.mean(sigma_a_estimates):.4f} ± {np.std(sigma_a_estimates):.4f} (True: {TRUE_SIGMA_A:.4f})")
        print(f"  σ_B: {np.mean(sigma_b_estimates):.4f} ± {np.std(sigma_b_estimates):.4f} (True: {TRUE_SIGMA_B:.4f})")
        
        # Coverage for standard deviation components
        variance_coverage_results = {}
        if delta_successful[0]['delta_bootstrap'] is not None:
            sigma_a_coverage = 0
            sigma_b_coverage = 0
            scaling_coverage = 0
            
            for r in delta_successful:
                if r['delta_bootstrap']:
                    db = r['delta_bootstrap']
                    if db['sigma_a_lower'] <= TRUE_SIGMA_A <= db['sigma_a_upper']:
                        sigma_a_coverage += 1
                    if db['sigma_b_lower'] <= TRUE_SIGMA_B <= db['sigma_b_upper']:
                        sigma_b_coverage += 1
                    if db['scaling_lower'] <= theoretical_values['scale_factor'] <= db['scaling_upper']:
                        scaling_coverage += 1
            
            variance_coverage_results = {
                'sigma_a_coverage': sigma_a_coverage / n_delta,
                'sigma_b_coverage': sigma_b_coverage / n_delta,
                'scaling_coverage': scaling_coverage / n_delta
            }
            
            print(f"\nStandard Deviation Component Coverage ({(1-ALPHA)*100:.0f}% target):")
            print(f"  σ_A: {variance_coverage_results['sigma_a_coverage']*100:.1f}%")
            print(f"  σ_B: {variance_coverage_results['sigma_b_coverage']*100:.1f}%")
            print(f"  Scaling factor: {variance_coverage_results['scaling_coverage']*100:.1f}%")
    else:
        print("\nDelta method failed for all simulations!")
        variance_coverage_results = {}
    
    return {
        'coverage_rates': coverage_rates,
        'rejection_rates': rejection_rates,
        'null_rejection_rate': null_rejection_rate,
        'nonnull_rejection_rate': nonnull_rejection_rate,
        'variance_coverage': variance_coverage_results,
        'n_delta_successful': n_delta,
        'empirical_bias': empirical_bias,
        'theoretical_bias': theoretical_bias
    }

# =============================================================================
# COMPREHENSIVE VISUALIZATIONS
# =============================================================================

def create_individual_bootstrap_pdf(results, theoretical_values):
    """Create PDF with individual pages for each dataset's bootstrap distributions."""
    print(f"\nCreating individual bootstrap distribution PDF...")
    
    successful_results = [r for r in results if r.get('success', False)]
    n_datasets = len(successful_results)
    
    if n_datasets == 0:
        print("No successful results for PDF generation")
        return
    
    # Add timestamp for large-scale runs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = f'results/individual_bootstrap_distributions_{timestamp}.pdf'
    
    with PdfPages(pdf_path) as pdf:
        for dataset_idx, result in enumerate(successful_results):
            print(f"  Creating page {dataset_idx + 1}/{n_datasets}...")
            
            # Create figure for this dataset
            fig = plt.figure(figsize=(16, 12))
            fig.suptitle(f'Bootstrap Distributions - Dataset {dataset_idx + 1}', 
                        fontsize=16, y=0.95)
            
            # Layout: 3 rows x 3 columns for this dataset's bootstrap distributions
            gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
            
            # Extract bootstrap data for this dataset
            gamma_bootstrap = result['gamma_bootstrap']  # Shape: (n_bootstrap, n_features)
            original_gamma = result['original_gamma']
            
            # Row 1: Bootstrap distributions for gamma parameters (first 4 non-null)
            for i in range(min(4, len(original_gamma))):
                row_idx = i // 2
                col_idx = (i % 2) if row_idx == 0 else (i % 2) + 1
                
                if i < 3:  # First row
                    ax = fig.add_subplot(gs[0, i])
                else:  # γ_3 goes to position (0,2) 
                    ax = fig.add_subplot(gs[0, 2])
                
                # Bootstrap distribution histogram
                bootstrap_values = gamma_bootstrap[:, i]
                ax.hist(bootstrap_values, bins=min(15, len(bootstrap_values)), alpha=0.7, 
                       density=True, color='blue', edgecolor='black')
                
                # Reference lines
                ax.axvline(original_gamma[i], color='red', linestyle='-', linewidth=2,
                          label=f'Original: {original_gamma[i]:.3f}')
                ax.axvline(theoretical_values['gamma'][i], color='green', linestyle='--', linewidth=2,
                          label=f'Theory: {theoretical_values["gamma"][i]:.3f}')
                ax.axvline(TRUE_BETA[i], color='orange', linestyle=':', linewidth=2,
                          label=f'True β: {TRUE_BETA[i]:.1f}')
                
                # Statistics
                boot_mean = np.mean(bootstrap_values)
                boot_std = np.std(bootstrap_values)
                
                ax.set_title(f'γ_{i} Bootstrap (n={len(bootstrap_values)})\nμ={boot_mean:.3f}, σ={boot_std:.3f}')
                ax.set_xlabel(f'γ_{i} Value')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
            
            # Row 2: Bootstrap distributions for NULL gamma parameters (γ_4, γ_5)
            for idx, i in enumerate(NULL_INDICES):
                ax = fig.add_subplot(gs[1, idx])
                
                bootstrap_values = gamma_bootstrap[:, i]
                ax.hist(bootstrap_values, bins=min(15, len(bootstrap_values)), alpha=0.7, 
                       density=True, color='red', edgecolor='black')
                
                # Reference lines  
                ax.axvline(original_gamma[i], color='darkred', linestyle='-', linewidth=2,
                          label=f'Original: {original_gamma[i]:.3f}')
                ax.axvline(0, color='black', linestyle='--', linewidth=2,
                          label='H₀: γ=0')
                
                boot_mean = np.mean(bootstrap_values)
                boot_std = np.std(bootstrap_values)
                
                ax.set_title(f'γ_{i} Bootstrap (NULL)\nμ={boot_mean:.3f}, σ={boot_std:.3f}')
                ax.set_xlabel(f'γ_{i} Value')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
            
            # Row 2, Col 3: Summary statistics for this dataset
            ax = fig.add_subplot(gs[1, 2])
            ax.axis('off')
            
            summary_text = f"""Dataset {dataset_idx + 1} Summary:
            
Bootstrap Samples: {gamma_bootstrap.shape[0]}
Observations: {result.get('n_obs_actual', 'N/A')}
Response Rate: {result.get('response_rate', 0):.3f}
Bootstrap Success: {result.get('bootstrap_success_rate', 0)*100:.1f}%

Original Estimates:
γ₀: {original_gamma[0]:.3f}  γ₁: {original_gamma[1]:.3f}
γ₂: {original_gamma[2]:.3f}  γ₃: {original_gamma[3]:.3f}  
γ₄: {original_gamma[4]:.3f}  γ₅: {original_gamma[5]:.3f}

Standard Errors:
SE₀: {result.get('gamma_se', [0]*6)[0]:.3f}  SE₁: {result.get('gamma_se', [0]*6)[1]:.3f}
SE₂: {result.get('gamma_se', [0]*6)[2]:.3f}  SE₃: {result.get('gamma_se', [0]*6)[3]:.3f}
SE₄: {result.get('gamma_se', [0]*6)[4]:.3f}  SE₅: {result.get('gamma_se', [0]*6)[5]:.3f}"""
            
            ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
            
            # Row 3: Standard deviation components (if available)
            if result['delta_estimates'] is not None and result['delta_bootstrap'] is not None:
                delta_bootstrap = result['delta_bootstrap']
                
                # σ_A bootstrap distribution
                ax = fig.add_subplot(gs[2, 0])
                sigma_a_values = delta_bootstrap['sigma_a_estimates']
                ax.hist(sigma_a_values, bins=min(15, len(sigma_a_values)), alpha=0.7,
                       density=True, color='green', edgecolor='black')
                
                ax.axvline(result['delta_estimates']['sigma_a'], color='darkgreen', 
                          linestyle='-', linewidth=2, label=f'Original: {result["delta_estimates"]["sigma_a"]:.3f}')
                ax.axvline(TRUE_SIGMA_A, color='red', linestyle='--', linewidth=2,
                          label=f'True: {TRUE_SIGMA_A:.2f}')
                
                sigma_a_mean = np.mean(sigma_a_values)
                sigma_a_std = np.std(sigma_a_values)
                
                ax.set_title(f'σ_A Bootstrap\nμ={sigma_a_mean:.3f}, σ={sigma_a_std:.3f}')
                ax.set_xlabel('σ_A Value')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                
                # σ_B bootstrap distribution  
                ax = fig.add_subplot(gs[2, 1])
                sigma_b_values = delta_bootstrap['sigma_b_estimates']
                ax.hist(sigma_b_values, bins=min(15, len(sigma_b_values)), alpha=0.7,
                       density=True, color='purple', edgecolor='black')
                
                ax.axvline(result['delta_estimates']['sigma_b'], color='darkmagenta',
                          linestyle='-', linewidth=2, label=f'Original: {result["delta_estimates"]["sigma_b"]:.3f}')
                ax.axvline(TRUE_SIGMA_B, color='red', linestyle='--', linewidth=2,
                          label=f'True: {TRUE_SIGMA_B:.2f}')
                
                sigma_b_mean = np.mean(sigma_b_values)
                sigma_b_std = np.std(sigma_b_values)
                
                ax.set_title(f'σ_B Bootstrap\nμ={sigma_b_mean:.3f}, σ={sigma_b_std:.3f}')
                ax.set_xlabel('σ_B Value')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                
                # Scaling factor bootstrap distribution
                ax = fig.add_subplot(gs[2, 2])
                scaling_values = delta_bootstrap['scaling_estimates']
                ax.hist(scaling_values, bins=min(15, len(scaling_values)), alpha=0.7,
                       density=True, color='darkorange', edgecolor='black')
                
                original_scaling = 1/np.sqrt(1 + result['delta_estimates']['sigma_a']**2 + result['delta_estimates']['sigma_b']**2)
                ax.axvline(original_scaling, color='darkorange', linestyle='-', linewidth=2,
                          label=f'Original: {original_scaling:.3f}')
                ax.axvline(theoretical_values['scale_factor'], color='red', linestyle='--', linewidth=2,
                          label=f'True: {theoretical_values["scale_factor"]:.3f}')
                
                scaling_mean = np.mean(scaling_values)
                scaling_std = np.std(scaling_values)
                
                ax.set_title(f'Scaling Factor Bootstrap\nμ={scaling_mean:.3f}, σ={scaling_std:.3f}')
                ax.set_xlabel('Scaling Factor')
                ax.set_ylabel('Density')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
            else:
                # Delta method not available for this dataset
                ax = fig.add_subplot(gs[2, :])
                ax.axis('off')
                ax.text(0.5, 0.5, 'Delta Method Standard Deviation Estimates Not Available\nfor this Dataset',
                       ha='center', va='center', fontsize=14, 
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightcoral', alpha=0.8))
            
            # Save this page to PDF
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    
    print(f"  ✅ Individual bootstrap distributions saved to {pdf_path}")
    print(f"  📄 Generated {n_datasets} pages for {n_datasets} datasets")

def create_comprehensive_visualizations(results, analysis_results, theoretical_values):
    """Create comprehensive visualizations including sigma histograms."""
    print(f"\nCreating comprehensive visualizations...")
    
    successful_results = [r for r in results if r.get('success', False)]
    original_estimates = np.array([r['original_gamma'] for r in successful_results])
    gamma_lower = np.array([r['gamma_lower'] for r in successful_results])
    gamma_upper = np.array([r['gamma_upper'] for r in successful_results])
    
    # Extract delta method results
    delta_successful = [r for r in successful_results if r['delta_estimates'] is not None]
    
    if len(delta_successful) > 0:
        sigma_a_estimates = np.array([r['delta_estimates']['sigma_a'] for r in delta_successful])
        sigma_b_estimates = np.array([r['delta_estimates']['sigma_b'] for r in delta_successful])
        
        # Extract bootstrap distributions
        all_sigma_a_bootstrap = []
        all_sigma_b_bootstrap = []
        all_scaling_bootstrap = []
        
        for r in delta_successful:
            if r['delta_bootstrap']:
                all_sigma_a_bootstrap.extend(r['delta_bootstrap']['sigma_a_estimates'])
                all_sigma_b_bootstrap.extend(r['delta_bootstrap']['sigma_b_estimates'])
                all_scaling_bootstrap.extend(r['delta_bootstrap']['scaling_estimates'])
    
    # Create comprehensive figure with multiple subplots
    fig = plt.figure(figsize=(24, 20))
    
    # Layout: 5 rows x 4 columns (expanded for null parameter visualizations)
    gs = fig.add_gridspec(5, 4, hspace=0.3, wspace=0.3)
    
    # Row 1: Parameter estimate distributions for NON-NULL parameters
    colors = ['blue' for i in range(4)]  # All non-null are blue
    
    for i in range(4):  # Only non-null parameters
        ax = fig.add_subplot(gs[0, i])
        
        # Histogram of estimates
        ax.hist(original_estimates[:, i], bins=15, alpha=0.7, density=True, 
                color=colors[i], edgecolor='black')
        
        # Add reference lines
        ax.axvline(TRUE_BETA[i], color='red', linestyle='--', linewidth=2, 
                  label=f'True β_{i}={TRUE_BETA[i]:.1f}')
        ax.axvline(theoretical_values['gamma'][i], color='green', linestyle='-', linewidth=2,
                  label=f'Theory γ_{i}={theoretical_values["gamma"][i]:.2f}')
        ax.axvline(np.mean(original_estimates[:, i]), color='orange', linestyle=':', linewidth=2,
                  label=f'Empirical γ̂_{i}={np.mean(original_estimates[:, i]):.2f}')
        
        ax.set_title(f'γ_{i} Distribution (NON-NULL)')
        ax.set_xlabel(f'γ_{i} Estimate')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Row 2: Parameter distributions for NULL parameters (γ_4, γ_5)
    for idx, i in enumerate(NULL_INDICES):  # [4, 5] 
        ax = fig.add_subplot(gs[1, idx])
        
        # Histogram of estimates
        ax.hist(original_estimates[:, i], bins=15, alpha=0.7, density=True, 
                color='red', edgecolor='black')
        
        # Add reference lines
        ax.axvline(TRUE_BETA[i], color='black', linestyle='--', linewidth=2, 
                  label=f'True β_{i}={TRUE_BETA[i]:.1f}')
        ax.axvline(theoretical_values['gamma'][i], color='green', linestyle='-', linewidth=2,
                  label=f'Theory γ_{i}={theoretical_values["gamma"][i]:.2f}')
        ax.axvline(np.mean(original_estimates[:, i]), color='orange', linestyle=':', linewidth=2,
                  label=f'Empirical γ̂_{i}={np.mean(original_estimates[:, i]):.3f}')
        
        # Add zero reference line
        ax.axvline(0, color='darkred', linestyle=':', linewidth=3, alpha=0.8,
                  label='H₀: γ=0')
        
        ax.set_title(f'γ_{i} Distribution (NULL - Should be ≈ 0)')
        ax.set_xlabel(f'γ_{i} Estimate')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Row 2, Col 3-4: Null parameter statistics
    ax = fig.add_subplot(gs[1, 2:])
    
    # Box plots for null parameters to show distributions around zero
    null_data = [original_estimates[:, i] for i in NULL_INDICES]
    bp = ax.boxplot(null_data, tick_labels=[f'γ_{i}' for i in NULL_INDICES], patch_artist=True)
    
    # Color the boxes
    for patch in bp['boxes']:
        patch.set_facecolor('lightcoral')
        patch.set_alpha(0.7)
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=2, label='True value = 0')
    ax.set_ylabel('Estimate Value')
    ax.set_title('NULL Parameter Distributions\n(Should be centered at 0)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add text annotations with statistics
    for idx, i in enumerate(NULL_INDICES):
        estimates_i = original_estimates[:, i]
        mean_val = np.mean(estimates_i)
        std_val = np.std(estimates_i)
        ax.text(idx + 1, mean_val + std_val + 0.01, 
               f'μ={mean_val:.3f}\nσ={std_val:.3f}', 
               ha='center', va='bottom', fontsize=9,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Row 3: Coverage and significance analysis
    # Row 3: Coverage and significance analysis
    ax = fig.add_subplot(gs[2, 0])
    coverage_rates = analysis_results['coverage_rates']
    target_coverage = (1 - ALPHA) * 100
    
    bars = ax.bar(range(N_FEATURES), coverage_rates * 100, 
                  color=['red' if i in NULL_INDICES else 'blue' for i in range(N_FEATURES)], alpha=0.7)
    ax.axhline(y=target_coverage, color='black', linestyle='--', linewidth=2, 
               label=f'Target: {target_coverage:.0f}%')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Coverage Rate (%)')
    ax.set_title('Bootstrap CI Coverage')
    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels([f'γ_{i}' for i in range(N_FEATURES)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add text annotations
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom')
    
    ax = fig.add_subplot(gs[2, 1])
    rejection_rates = analysis_results['rejection_rates']
    
    bars = ax.bar(range(N_FEATURES), rejection_rates * 100, 
                  color=['red' if i in NULL_INDICES else 'blue' for i in range(N_FEATURES)], alpha=0.7)
    ax.axhline(y=ALPHA * 100, color='black', linestyle='--', linewidth=2,
               label=f'Type I Target: {ALPHA*100:.0f}%')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Rejection Rate (%)')
    ax.set_title('Significance Test Calibration')
    ax.set_xticks(range(N_FEATURES))
    ax.set_xticklabels([f'γ_{i}' for i in range(N_FEATURES)])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for i, bar in enumerate(bars):
        height = bar.get_height()
        status = "Power" if i in NON_NULL_INDICES else "Type I"
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%\n({status})', ha='center', va='bottom', fontsize=8)
    
    # Row 3, Col 3-4: Bias comparison
    ax = fig.add_subplot(gs[2, 2:])
    empirical_bias = analysis_results['empirical_bias']
    theoretical_bias = analysis_results['theoretical_bias']
    
    x = np.arange(len(TRUE_BETA))
    width = 0.35
    
    ax.bar(x - width/2, empirical_bias, width, label='Empirical Bias', alpha=0.7, color='skyblue')
    ax.bar(x + width/2, theoretical_bias, width, label='Theoretical Bias', alpha=0.7, color='lightcoral')
    ax.set_xlabel('Parameter Index')
    ax.set_ylabel('Bias (γ - β)')
    ax.set_title('Bias Verification: Empirical vs Theoretical')
    ax.set_xticks(x)
    ax.set_xticklabels([f'β_{i}' for i in range(len(TRUE_BETA))])
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.8)
    
    # Row 4: Variance component analysis (NEW VISUALIZATIONS REQUESTED)
    if len(delta_successful) > 0:
        # Sigma_A histogram
        ax = fig.add_subplot(gs[3, 0])
        ax.hist(sigma_a_estimates, bins=15, alpha=0.7, density=True, 
                color='green', edgecolor='black', label='σ_A estimates')
        ax.axvline(TRUE_SIGMA_A, color='red', linestyle='--', linewidth=2, 
                  label=f'True σ_A = {TRUE_SIGMA_A:.2f}')
        ax.axvline(np.mean(sigma_a_estimates), color='orange', linestyle=':', linewidth=2,
                  label=f'Mean = {np.mean(sigma_a_estimates):.3f}')
        ax.set_xlabel('σ_A Estimate')
        ax.set_ylabel('Density')
        ax.set_title('Row Standard Deviation (σ_A)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Sigma_B histogram
        ax = fig.add_subplot(gs[3, 1])
        ax.hist(sigma_b_estimates, bins=15, alpha=0.7, density=True, 
                color='purple', edgecolor='black', label='σ_B estimates')
        ax.axvline(TRUE_SIGMA_B, color='red', linestyle='--', linewidth=2, 
                  label=f'True σ_B = {TRUE_SIGMA_B:.2f}')
        ax.axvline(np.mean(sigma_b_estimates), color='orange', linestyle=':', linewidth=2,
                  label=f'Mean = {np.mean(sigma_b_estimates):.3f}')
        ax.set_xlabel('σ_B Estimate')
        ax.set_ylabel('Density')
        ax.set_title('Column Standard Deviation (σ_B)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Scaling factor histogram
        ax = fig.add_subplot(gs[3, 2])
        scaling_estimates = 1 / np.sqrt(1 + sigma_a_estimates**2 + sigma_b_estimates**2)
        ax.hist(scaling_estimates, bins=15, alpha=0.7, density=True, 
                color='darkorange', edgecolor='black', label='Scaling factor')
        ax.axvline(theoretical_values['scale_factor'], color='red', linestyle='--', linewidth=2, 
                  label=f'True = {theoretical_values["scale_factor"]:.3f}')
        ax.axvline(np.mean(scaling_estimates), color='blue', linestyle=':', linewidth=2,
                  label=f'Mean = {np.mean(scaling_estimates):.3f}')
        ax.set_xlabel('Scaling Factor')
        ax.set_ylabel('Density')
        ax.set_title('Scaling Factor (1/√(1+σ_A²+σ_B²))')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Standard deviation component coverage
        ax = fig.add_subplot(gs[3, 3])
        if 'variance_coverage' in analysis_results and analysis_results['variance_coverage']:
            vc = analysis_results['variance_coverage']
            labels = ['σ_A', 'σ_B', 'Scaling']
            coverage_vals = [vc.get('sigma_a_coverage', 0) * 100,
                           vc.get('sigma_b_coverage', 0) * 100,
                           vc.get('scaling_coverage', 0) * 100]
            
            bars = ax.bar(labels, coverage_vals, alpha=0.7, 
                         color=['green', 'purple', 'darkorange'])
            ax.axhline(y=(1-ALPHA)*100, color='black', linestyle='--', linewidth=2, 
                      label=f'Target: {(1-ALPHA)*100:.0f}%')
            ax.set_ylabel('Coverage Rate (%)')
            ax.set_title('Standard Deviation Coverage')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            for bar, val in zip(bars, coverage_vals):
                ax.text(bar.get_x() + bar.get_width()/2., val + 2,
                        f'{val:.1f}%', ha='center', va='bottom')
    
    # Row 5: Bootstrap distribution comparisons (if available)
    if len(delta_successful) > 0 and len(all_sigma_a_bootstrap) > 0:
        ax = fig.add_subplot(gs[4, :2])
        ax.hist(all_sigma_a_bootstrap, bins=30, alpha=0.6, density=True, 
                color='green', label='σ_A bootstrap', edgecolor='black')
        ax.hist(all_sigma_b_bootstrap, bins=30, alpha=0.6, density=True,
                color='purple', label='σ_B bootstrap', edgecolor='black')
        ax.axvline(TRUE_SIGMA_A, color='red', linestyle='--', linewidth=2, label='True σ_A')
        ax.axvline(TRUE_SIGMA_B, color='blue', linestyle='--', linewidth=2, label='True σ_B')
        ax.set_xlabel('Standard Deviation Value')
        ax.set_ylabel('Density')
        ax.set_title('Bootstrap Distributions: Standard Deviations')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[4, 2:])
        ax.hist(all_scaling_bootstrap, bins=30, alpha=0.7, density=True,
                color='darkorange', label='Scaling factor bootstrap', edgecolor='black')
        ax.axvline(theoretical_values['scale_factor'], color='red', linestyle='--', linewidth=2,
                  label=f'True = {theoretical_values["scale_factor"]:.3f}')
        ax.set_xlabel('Scaling Factor')
        ax.set_ylabel('Density')
        ax.set_title('Bootstrap Distribution: Scaling Factor')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Comprehensive Marginal Probit Analysis with Bootstrap Calibration', 
                fontsize=16, y=0.98)
    
    # Add timestamp for large-scale runs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'results/comprehensive_marginal_probit_analysis_{timestamp}.png'
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"  ✓ Comprehensive visualization saved to {filename}")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def create_interruption_summary(results, theoretical_values):
    """Summary function for interrupted execution."""
    print(f"\n🛑 PARTIAL RESULTS ANALYSIS ({len(results)} simulations)")
    print("="*80)
    
    if len(results) == 0:
        print("No results available for analysis")
        return
    
    try:
        # Run the same comprehensive analysis on partial results
        analysis_results = analyze_comprehensive_results(results, theoretical_values)
        
        if analysis_results:
            # Create partial visualizations
            create_comprehensive_visualizations(results, analysis_results, theoretical_values)
            
            # Create partial individual PDF 
            create_individual_bootstrap_pdf(results, theoretical_values)
            
            print("\n✅ PARTIAL ANALYSIS COMPLETE")
            print("✓ Partial results analyzed successfully")
            print("✓ Visualizations created with available data")
            print("✓ You can resume by increasing N_SIMULATIONS")
            
    except Exception as e:
        print(f"❌ Error in partial analysis: {e}")
        # Fallback simple summary
        successful = [r for r in results if r.get('success', False)]
        if successful:
            gammas = np.array([r['original_gamma'] for r in successful])
            print(f"✓ {len(successful)} successful simulations")
            print(f"✓ Mean gamma estimates: {np.mean(gammas, axis=0)}")

def main():
    """Main function for comprehensive analysis with interruption handling."""
    print("COMPREHENSIVE MARGINAL PROBIT ANALYSIS WITH BOOTSTRAP CALIBRATION")
    print("="*80)
    print("This unified analysis combines:")
    print("• Marginal probit bias verification")
    print("• Bootstrap interval coverage testing")
    print("• Significance calibration with null coefficients")
    print("• Delta method variance component estimation")
    print("• Comprehensive visualizations including σ_A, σ_B, scaling factor")
    
    print(f"\nConfiguration:")
    print(f"  Simulations: {N_SIMULATIONS}")
    print(f"  Observations per simulation: {N_OBS:,}")
    print(f"  Bootstrap samples: {N_BOOTSTRAP}")
    print(f"  Features: {N_FEATURES} (4 non-null + 2 null)")
    print(f"  Rows: {N_ROWS}, Columns: {N_COLS}")
    print(f"  Significance level: {ALPHA}")
    
    # Estimate runtime for large-scale analysis
    estimated_time_per_sim = 120  # seconds per simulation (conservative estimate for 100 bootstrap)
    total_estimated_time = (N_SIMULATIONS * estimated_time_per_sim) / 3600
    print(f"  Estimated runtime: {total_estimated_time:.1f} hours")
    print(f"  Total bootstrap samples: {N_SIMULATIONS * N_BOOTSTRAP:,}")
    print(f"  📊 Large-scale production analysis configured")
    print(f"  ⚙️  Enhanced delta method convergence (20 sweeps, ε=1e-8)")
    print(f"  🔧 Marginal probit: 100 iterations for stability")
    print(f"  💾 Memory cleanup every 10 simulations, progress reports every 25")
    
    # Compute theoretical values
    theoretical_values = compute_theoretical_values()
    
    print(f"\nTheoretical Values:")
    print(f"  True β: {TRUE_BETA}")
    print(f"  True σ_A: {TRUE_SIGMA_A}, σ_B: {TRUE_SIGMA_B}")
    print(f"  Theoretical γ: {theoretical_values['gamma']}")
    print(f"  Scale factor: {theoretical_values['scale_factor']:.6f}")
    print(f"  Non-null indices: {NON_NULL_INDICES}")
    print(f"  Null indices: {NULL_INDICES}")
    
    # Run unified simulations with interruption handling
    print(f"\nRunning {N_SIMULATIONS} comprehensive simulations...")
    print("💡 Press Ctrl+C anytime to interrupt and analyze partial results")
    results = []
    
    # Create partial summary function that uses theoretical values
    def partial_summary_func(partial_results):
        create_interruption_summary(partial_results, theoretical_values)
    
    # Use InterruptionHandler for graceful interruption
    with InterruptionHandler(
        results_container=results,
        summary_function=partial_summary_func,
        save_path="results/partial_comprehensive_results.csv",
        min_results_for_summary=1
    ) as handler:
        
        for i in tqdm(range(N_SIMULATIONS), desc="Unified Simulations"):
            result = run_unified_simulation(i, verbose=(i < 3))
            handler.add_result(result)
            
            # Memory cleanup for large-scale runs
            if (i + 1) % 10 == 0:
                gc.collect()  # Force garbage collection every 10 simulations
                if (i + 1) % 25 == 0:
                    print(f"\n📊 Progress checkpoint: {i+1}/{N_SIMULATIONS} simulations completed")
                    if results and len([r for r in results if r.get('success')]) > 0:
                        success_rate = len([r for r in results if r.get('success')]) / len(results) * 100
                        print(f"   Current success rate: {success_rate:.1f}%")
    
    # Comprehensive analysis
    analysis_results = analyze_comprehensive_results(results, theoretical_values)
    
    # Create comprehensive visualizations
    if analysis_results:
        create_comprehensive_visualizations(results, analysis_results, theoretical_values)
        
        # Create individual bootstrap distribution PDF
        create_individual_bootstrap_pdf(results, theoretical_values)
        
        print(f"\n" + "="*100)
        print("COMPREHENSIVE ANALYSIS COMPLETE")
        print("="*100)
        print("✓ Marginal probit bias verification completed")
        print("✓ Bootstrap interval coverage analysis completed")
        print("✓ Significance test calibration completed")
        print("✓ Delta method variance component analysis completed")
        print("✓ Comprehensive visualizations created (includes σ_A, σ_B, scaling factor)")
        print(f"✓ Results saved with timestamp for large-scale analysis")
        print(f"✓ Individual bootstrap distributions PDF generated")
        
        # Summary statistics
        print(f"\nKey Findings Summary:")
        if 'coverage_rates' in analysis_results:
            print(f"• Overall coverage rate: {np.mean(analysis_results['coverage_rates'])*100:.1f}%")
        if 'null_rejection_rate' in analysis_results:
            print(f"• Type I error rate: {analysis_results['null_rejection_rate']*100:.1f}%")
        if 'nonnull_rejection_rate' in analysis_results:
            print(f"• Power (non-null): {analysis_results['nonnull_rejection_rate']*100:.1f}%")
        if 'n_delta_successful' in analysis_results:
            print(f"• Delta method success rate: {analysis_results['n_delta_successful']}/{len([r for r in results if r.get('success')])}")
        
        print("="*100)
    
    return results, analysis_results

if __name__ == "__main__":
    results, analysis_results = main()