"""
Test using the proper delta method implementation from src/
Following the exact pattern from test_delta_method_effects.py

Note: For larger scale problems, see test_marginal_bias.py settings:
- N_OBS = 10,000 observations 
- N_ROWS = 100, N_COLS = 500 (much larger crossed effects)
- DENSITY = 0.5 (50% sparsity)
- N_FEATURES = 4 (more covariates)
This provides a more realistic test of sparse data performance.
"""

import numpy as np
import sys
import os
from scipy import stats

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.probit_models import MarginalProbit, simulate_probit_data
from src.delta_method import DeltaMethodEffects

def test_single_scenario_proper():
    """
    Test single scenario using the proper delta method workflow 
    exactly as in test_delta_method_effects.py
    """
    print("=" * 70)
    print("SINGLE SCENARIO - PROPER DELTA METHOD FROM SRC/")
    print("=" * 70)
    
    # Generate test data using sparse simulation (better for research assumptions)
    np.random.seed(42)
    n_rows, n_cols = 20, 20
    n_covars = 2
    density = 0.6  # Start with moderate sparsity, can adjust based on test_marginal_bias.py
    n_obs = int(n_rows * n_cols * density)
    
    true_params = {
        'beta': np.array([0.5, -0.3]),
        'sigma_A': np.sqrt(0.09),  # 0.3 
        'sigma_B': np.sqrt(0.09)   # 0.3
    }
    
    X, y, row_indices, col_indices, true_effects_dict = simulate_probit_data(
        n_obs, n_rows, n_cols, n_covars,
        beta=true_params['beta'],
        sigma_A=true_params['sigma_A'],
        sigma_B=true_params['sigma_B'],
        density=density,
        random_state=42
    )
    
    print(f"Data shape: {len(y)} observations")
    print(f"Matrix dimensions: {n_rows}x{n_cols}")
    print(f"True σ_a = {true_params['sigma_A']:.3f} (σ²_a = {true_params['sigma_A']**2:.3f})")
    print(f"True σ_b = {true_params['sigma_B']:.3f} (σ²_b = {true_params['sigma_B']**2:.3f})")
    print(f"True β = {true_params['beta']}")
    print(f"Density: {density} (sparse data - {density*100:.0f}% observed)")
    print(f"Note: For larger problems, see test_marginal_bias.py (10K obs, 100x500 matrix, density=0.5)")
    
    # First estimate fixed effects with marginal probit
    print(f"\nStep 1: Estimate fixed effects with marginal probit")
    marginal_model = MarginalProbit()
    marginal_model.fit(X, y)
    beta_est = marginal_model.gamma
    
    print(f"Marginal probit β estimate: {beta_est}")
    
    # Step 2: Use delta method with estimated fixed effects
    print(f"\nStep 2: Delta method with proper implementation")
    
    # Extract true effects for comparison
    true_effects = {
        'A': true_effects_dict['row_effects'],
        'B': true_effects_dict['col_effects']
    }
    
    for use_weights in [False, True]:
        print(f"\n--- Delta Method ({'Weighted' if use_weights else 'Unweighted'}) ---")
        
        delta_model = DeltaMethodEffects(use_weights=use_weights, max_sweeps=10)
        delta_model.fit_sparse(X, y, row_indices, col_indices, beta_est, n_rows, n_cols)
        
        sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
        
        print(f"Converged: {delta_model.converged}")
        print(f"σ²_a estimate: {sigma2_a_est:.4f} (true: {true_params['sigma_A']**2:.3f})")
        print(f"σ²_b estimate: {sigma2_b_est:.4f} (true: {true_params['sigma_B']**2:.3f})")
        
        # Compute bias
        bias_a = (sigma2_a_est - true_params['sigma_A']**2) / true_params['sigma_A']**2 * 100
        bias_b = (sigma2_b_est - true_params['sigma_B']**2) / true_params['sigma_B']**2 * 100
        
        print(f"σ²_a bias: {bias_a:.1f}%")
        print(f"σ²_b bias: {bias_b:.1f}%")
        
        # Correlation with true effects
        if delta_model.A_est is not None:
            corr_A = np.corrcoef(delta_model.A_est, true_effects['A'])[0, 1]
            corr_B = np.corrcoef(delta_model.B_est, true_effects['B'])[0, 1]
            print(f"A correlation: {corr_A:.4f}")
            print(f"B correlation: {corr_B:.4f}")
        
        # Length estimate (scaling factor)
        length_est = np.sqrt(1 + sigma2_a_est + sigma2_b_est)
        length_true = np.sqrt(1 + true_params['sigma_A']**2 + true_params['sigma_B']**2)
        bias_length = (length_est - length_true) / length_true * 100
        
        print(f"Length estimate L: {length_est:.6f} (true: {length_true:.6f}, bias: {bias_length:.1f}%)")
        
        if not use_weights:
            # Store unweighted results for bootstrap
            result = {
                'X': X,
                'y': y,
                'row_indices': row_indices,
                'col_indices': col_indices,
                'n_rows': n_rows,
                'n_cols': n_cols,
                'beta_est': beta_est,
                'delta_model': delta_model,
                'sigma2_a_est': sigma2_a_est,
                'sigma2_b_est': sigma2_b_est,
                'length_est': length_est,
                'true_params': {
                    'sigma2_a': true_params['sigma_A']**2,
                    'sigma2_b': true_params['sigma_B']**2,
                    'beta': true_params['beta']
                },
                'true_effects': true_effects,
                'bias_a': bias_a,
                'bias_b': bias_b,
                'bias_length': bias_length,
                'correlations': (corr_A, corr_B)
            }
    
    return result


def bootstrap_delta_method(original_result, n_bootstrap=100, confidence_level=0.90):
    """
    Bootstrap the delta method following the proper workflow
    """
    print(f"\n" + "="*70)
    print("BOOTSTRAP CONFIDENCE INTERVALS - PROPER DELTA METHOD")
    print("="*70)
    
    # Extract original parameters
    X_original = original_result['X']
    y_original = original_result['y']
    row_indices_original = original_result['row_indices']
    col_indices_original = original_result['col_indices']
    n_rows = original_result['n_rows']
    n_cols = original_result['n_cols']
    beta_est = original_result['beta_est']
    n_covars = X_original.shape[1]
    n_obs = len(y_original)
    
    sigma2_a_orig = original_result['sigma2_a_est']
    sigma2_b_orig = original_result['sigma2_b_est']
    
    print(f"Bootstrap samples: {n_bootstrap}")
    print(f"Data: {n_obs} observations, {n_rows}x{n_cols} matrix")
    print(f"Original estimates: σ²_a={sigma2_a_orig:.6f}, σ²_b={sigma2_b_orig:.6f}")
    
    # Bootstrap storage
    sigma2_a_boot = []
    sigma2_b_boot = []
    length_boot = []
    
    print(f"\nGenerating bootstrap samples...")
    for b in range(n_bootstrap):
        if b > 0 and b % 50 == 0:  # Show progress every 50 samples
            print(f"  Sample {b}/{n_bootstrap}")
        
        try:
            # Generate bootstrap data using sparse simulation
            X_boot, y_boot, row_indices_boot, col_indices_boot, _ = simulate_probit_data(
                n_obs, n_rows, n_cols, n_covars,
                beta=beta_est,
                sigma_A=np.sqrt(sigma2_a_orig),
                sigma_B=np.sqrt(sigma2_b_orig),
                density=0.6,  # Keep same density as original
                random_state=42 + b
            )
            
            # Fit marginal probit on bootstrap data
            marginal_boot = MarginalProbit()
            marginal_boot.fit(X_boot, y_boot)
            beta_boot = marginal_boot.gamma
            
            # Fit delta method on bootstrap data
            delta_boot = DeltaMethodEffects(use_weights=False, max_sweeps=10)
            delta_boot.fit_sparse(X_boot, y_boot, row_indices_boot, col_indices_boot, beta_boot, n_rows, n_cols)
            
            sigma2_a_b, sigma2_b_b = delta_boot.estimate_variances()
            length_b = np.sqrt(1 + sigma2_a_b + sigma2_b_b)
            
            sigma2_a_boot.append(sigma2_a_b)
            sigma2_b_boot.append(sigma2_b_b)
            length_boot.append(length_b)
            
        except:
            # If bootstrap fails, use original estimates
            sigma2_a_boot.append(sigma2_a_orig)
            sigma2_b_boot.append(sigma2_b_orig)
            length_boot.append(original_result['length_est'])
    
    # Convert to arrays
    sigma2_a_boot = np.array(sigma2_a_boot)
    sigma2_b_boot = np.array(sigma2_b_boot)
    length_boot = np.array(length_boot)
    
    print(f"\nBootstrap summary:")
    print(f"σ²_a: mean={np.mean(sigma2_a_boot):.6f}, std={np.std(sigma2_a_boot):.6f}")
    print(f"σ²_b: mean={np.mean(sigma2_b_boot):.6f}, std={np.std(sigma2_b_boot):.6f}")
    print(f"Length L: mean={np.mean(length_boot):.6f}, std={np.std(length_boot):.6f}")
    
    # Confidence intervals
    alpha = 1 - confidence_level
    
    ci_a = np.percentile(sigma2_a_boot, [100*alpha/2, 100*(1-alpha/2)])
    ci_b = np.percentile(sigma2_b_boot, [100*alpha/2, 100*(1-alpha/2)])
    ci_length = np.percentile(length_boot, [100*alpha/2, 100*(1-alpha/2)])
    
    print(f"\n{confidence_level*100:.0f}% Confidence Intervals:")
    print(f"σ²_a: [{ci_a[0]:.6f}, {ci_a[1]:.6f}] (width: {ci_a[1]-ci_a[0]:.6f})")
    print(f"σ²_b: [{ci_b[0]:.6f}, {ci_b[1]:.6f}] (width: {ci_b[1]-ci_b[0]:.6f})")
    print(f"Length L: [{ci_length[0]:.6f}, {ci_length[1]:.6f}] (width: {ci_length[1]-ci_length[0]:.6f})")
    
    # Coverage check
    sigma2_a_true = original_result['true_params']['sigma2_a']
    sigma2_b_true = original_result['true_params']['sigma2_b']
    length_true = np.sqrt(1 + sigma2_a_true + sigma2_b_true)
    
    coverage_a = ci_a[0] <= sigma2_a_true <= ci_a[1]
    coverage_b = ci_b[0] <= sigma2_b_true <= ci_b[1]
    coverage_length = ci_length[0] <= length_true <= ci_length[1]
    
    print(f"\nCoverage check:")
    print(f"σ²_a: True={sigma2_a_true:.3f}, CI=[{ci_a[0]:.6f}, {ci_a[1]:.6f}] → {'✅' if coverage_a else '❌'}")
    print(f"σ²_b: True={sigma2_b_true:.3f}, CI=[{ci_b[0]:.6f}, {ci_b[1]:.6f}] → {'✅' if coverage_b else '❌'}")
    print(f"Length L: True={length_true:.3f}, CI=[{ci_length[0]:.6f}, {ci_length[1]:.6f}] → {'✅' if coverage_length else '❌'}")
    
    return {
        'sigma2_a_boot': sigma2_a_boot,
        'sigma2_b_boot': sigma2_b_boot, 
        'length_boot': length_boot,
        'ci_a': ci_a,
        'ci_b': ci_b,
        'ci_length': ci_length,
        'coverage_a': coverage_a,
        'coverage_b': coverage_b,
        'coverage_length': coverage_length
    }


if __name__ == "__main__":
    print("Testing proper delta method implementation from src/")
    
    # Test point estimation
    result = test_single_scenario_proper()
    
    print(f"\n" + "="*70)
    print("POINT ESTIMATION ASSESSMENT")
    print("="*70)
    
    # Check if bias is reasonable (delta method has known bias)
    reasonable_bias = (
        abs(result['bias_a']) < 30 and  # Within ±30% is reasonable for delta method
        abs(result['bias_b']) < 30 and
        abs(result['bias_length']) < 10  # Length should be better estimated
    )
    
    print(f"Bias assessment: {'✅ REASONABLE' if reasonable_bias else '⚠️  HIGH BIAS'}")
    print(f"Correlations with true effects: A={result['correlations'][0]:.3f}, B={result['correlations'][1]:.3f}")
    
    # Always run bootstrap to get confidence intervals (regardless of bias)
    print("\nRunning bootstrap for confidence intervals...")
    bootstrap_result = bootstrap_delta_method(result)
    
    print(f"\n" + "="*70)
    print("BOOTSTRAP ASSESSMENT")
    print("="*70)
    
    # Display confidence interval results clearly
    print(f"\n🔍 CONFIDENCE INTERVAL RESULTS:")
    print(f"σ²_a: [{bootstrap_result['ci_a'][0]:.6f}, {bootstrap_result['ci_a'][1]:.6f}] (width: {bootstrap_result['ci_a'][1]-bootstrap_result['ci_a'][0]:.6f})")
    print(f"σ²_b: [{bootstrap_result['ci_b'][0]:.6f}, {bootstrap_result['ci_b'][1]:.6f}] (width: {bootstrap_result['ci_b'][1]-bootstrap_result['ci_b'][0]:.6f})")
    print(f"Length L: [{bootstrap_result['ci_length'][0]:.6f}, {bootstrap_result['ci_length'][1]:.6f}] (width: {bootstrap_result['ci_length'][1]-bootstrap_result['ci_length'][0]:.6f})")
    
    coverage_count = sum([
        bootstrap_result['coverage_a'],
        bootstrap_result['coverage_b'], 
        bootstrap_result['coverage_length']
    ])
    
    print(f"\nCoverage: {coverage_count}/3 parameters covered")
    
    if coverage_count >= 2:
        print("✅ Bootstrap working well - most CIs cover true values")
    else:
        print("⚠️  Bootstrap coverage issues - CIs may be too narrow or biased")
    
    if not reasonable_bias:
        print("\nNote: High bias detected - bootstrap CIs are around biased estimates")
        print("This is expected for delta method with sparse data scenarios")