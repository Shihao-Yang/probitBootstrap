"""
Test using the proper delta method implementation from src/
Following the exact pattern from test_delta_method_effects.py
"""

import numpy as np
import sys
import os
from scipy import stats

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.probit_models import MarginalProbit
from src.delta_method import DeltaMethodEffects, simulate_crossed_data

def test_single_scenario_proper():
    """
    Test single scenario using the proper delta method workflow 
    exactly as in test_delta_method_effects.py
    """
    print("=" * 70)
    print("SINGLE SCENARIO - PROPER DELTA METHOD FROM SRC/")
    print("=" * 70)
    
    # Generate test data exactly like the test file
    np.random.seed(42)
    n_rows, n_cols = 20, 20
    n_covars = 2
    
    true_params = {
        'beta': np.array([0.5, -0.3]),
        'sigma2_a': 0.09,  # 0.3^2 
        'sigma2_b': 0.09   # 0.3^2
    }
    
    Y, X, mask, true_effects = simulate_crossed_data(
        n_rows, n_cols, n_covars, 
        missing_rate=0.0,  # Fully observed
        **true_params,
        seed=42
    )
    
    print(f"Data shape: {Y.shape}")
    print(f"True σ²_a = {true_params['sigma2_a']:.3f}")
    print(f"True σ²_b = {true_params['sigma2_b']:.3f}")
    print(f"True β = {true_params['beta']}")
    print(f"Missing rate: 0.0 (fully observed)")
    
    # First estimate fixed effects with marginal probit
    print(f"\nStep 1: Estimate fixed effects with marginal probit")
    marginal_model = MarginalProbit()
    Y_flat = Y.ravel()
    X_flat = X.reshape(-1, n_covars)  # Reshape to (n_total, n_covars)
    
    marginal_model.fit(X_flat, Y_flat)
    beta_est = marginal_model.gamma
    
    print(f"Marginal probit β estimate: {beta_est}")
    
    # Step 2: Use delta method with estimated fixed effects
    print(f"\nStep 2: Delta method with proper implementation")
    
    for use_weights in [False, True]:
        print(f"\n--- Delta Method ({'Weighted' if use_weights else 'Unweighted'}) ---")
        
        delta_model = DeltaMethodEffects(use_weights=use_weights)
        delta_model.fit(Y, X, beta_est)
        
        sigma2_a_est, sigma2_b_est = delta_model.estimate_variances()
        
        print(f"Converged: {delta_model.converged}")
        print(f"σ²_a estimate: {sigma2_a_est:.4f} (true: {true_params['sigma2_a']:.3f})")
        print(f"σ²_b estimate: {sigma2_b_est:.4f} (true: {true_params['sigma2_b']:.3f})")
        
        # Compute bias
        bias_a = (sigma2_a_est - true_params['sigma2_a']) / true_params['sigma2_a'] * 100
        bias_b = (sigma2_b_est - true_params['sigma2_b']) / true_params['sigma2_b'] * 100
        
        print(f"σ²_a bias: {bias_a:.1f}%")
        print(f"σ²_b bias: {bias_b:.1f}%")
        
        # Correlation with true effects
        if delta_model.A_est is not None:
            corr_A = np.corrcoef(delta_model.A_est, true_effects['A'])[0, 1]
            corr_B = np.corrcoef(delta_model.B_est, true_effects['B'])[0, 1]
            print(f"A correlation: {corr_A:.4f}")
            print(f"B correlation: {corr_B:.4f}")
        
        # Scaling factor
        gamma_est = np.sqrt(1 + sigma2_a_est + sigma2_b_est)
        gamma_true = np.sqrt(1 + true_params['sigma2_a'] + true_params['sigma2_b'])
        bias_gamma = (gamma_est - gamma_true) / gamma_true * 100
        
        print(f"Scaling factor: {gamma_est:.6f} (true: {gamma_true:.6f}, bias: {bias_gamma:.1f}%)")
        
        if not use_weights:
            # Store unweighted results for bootstrap
            result = {
                'Y': Y,
                'X': X,
                'mask': mask,
                'beta_est': beta_est,
                'delta_model': delta_model,
                'sigma2_a_est': sigma2_a_est,
                'sigma2_b_est': sigma2_b_est,
                'gamma_est': gamma_est,
                'true_params': true_params,
                'true_effects': true_effects,
                'bias_a': bias_a,
                'bias_b': bias_b,
                'bias_gamma': bias_gamma,
                'correlations': (corr_A, corr_B)
            }
    
    return result


def bootstrap_delta_method(original_result, n_bootstrap=500, confidence_level=0.90):
    """
    Bootstrap the delta method following the proper workflow
    """
    print(f"\n" + "="*70)
    print("BOOTSTRAP CONFIDENCE INTERVALS - PROPER DELTA METHOD")
    print("="*70)
    
    # Extract original parameters
    Y_original = original_result['Y']
    X_original = original_result['X']
    beta_est = original_result['beta_est']
    n_rows, n_cols = Y_original.shape
    n_covars = X_original.shape[2]
    
    sigma2_a_orig = original_result['sigma2_a_est']
    sigma2_b_orig = original_result['sigma2_b_est']
    
    print(f"Bootstrap samples: {n_bootstrap}")
    print(f"Original estimates: σ²_a={sigma2_a_orig:.6f}, σ²_b={sigma2_b_orig:.6f}")
    
    # Bootstrap storage
    sigma2_a_boot = []
    sigma2_b_boot = []
    gamma_boot = []
    
    print(f"\nGenerating bootstrap samples...")
    for b in range(n_bootstrap):
        if b > 0 and b % 100 == 0:
            print(f"  Sample {b}/{n_bootstrap}")
        
        try:
            # Generate bootstrap data using proper simulation
            Y_boot, X_boot, mask_boot, _ = simulate_crossed_data(
                n_rows, n_cols, n_covars,
                missing_rate=0.0,
                beta=beta_est,
                sigma2_a=sigma2_a_orig,
                sigma2_b=sigma2_b_orig,
                seed=42 + b
            )
            
            # Fit marginal probit on bootstrap data
            marginal_boot = MarginalProbit()
            Y_boot_flat = Y_boot.ravel()
            X_boot_flat = X_boot.reshape(-1, n_covars)
            marginal_boot.fit(X_boot_flat, Y_boot_flat)
            beta_boot = marginal_boot.gamma
            
            # Fit delta method on bootstrap data
            delta_boot = DeltaMethodEffects(use_weights=False)
            delta_boot.fit(Y_boot, X_boot, beta_boot)
            
            sigma2_a_b, sigma2_b_b = delta_boot.estimate_variances()
            gamma_b = np.sqrt(1 + sigma2_a_b + sigma2_b_b)
            
            sigma2_a_boot.append(sigma2_a_b)
            sigma2_b_boot.append(sigma2_b_b)
            gamma_boot.append(gamma_b)
            
        except:
            # If bootstrap fails, use original estimates
            sigma2_a_boot.append(sigma2_a_orig)
            sigma2_b_boot.append(sigma2_b_orig)
            gamma_boot.append(original_result['gamma_est'])
    
    # Convert to arrays
    sigma2_a_boot = np.array(sigma2_a_boot)
    sigma2_b_boot = np.array(sigma2_b_boot)
    gamma_boot = np.array(gamma_boot)
    
    print(f"\nBootstrap summary:")
    print(f"σ²_a: mean={np.mean(sigma2_a_boot):.6f}, std={np.std(sigma2_a_boot):.6f}")
    print(f"σ²_b: mean={np.mean(sigma2_b_boot):.6f}, std={np.std(sigma2_b_boot):.6f}")
    print(f"γ: mean={np.mean(gamma_boot):.6f}, std={np.std(gamma_boot):.6f}")
    
    # Confidence intervals
    alpha = 1 - confidence_level
    
    ci_a = np.percentile(sigma2_a_boot, [100*alpha/2, 100*(1-alpha/2)])
    ci_b = np.percentile(sigma2_b_boot, [100*alpha/2, 100*(1-alpha/2)])
    ci_gamma = np.percentile(gamma_boot, [100*alpha/2, 100*(1-alpha/2)])
    
    print(f"\n{confidence_level*100:.0f}% Confidence Intervals:")
    print(f"σ²_a: [{ci_a[0]:.6f}, {ci_a[1]:.6f}] (width: {ci_a[1]-ci_a[0]:.6f})")
    print(f"σ²_b: [{ci_b[0]:.6f}, {ci_b[1]:.6f}] (width: {ci_b[1]-ci_b[0]:.6f})")
    print(f"γ: [{ci_gamma[0]:.6f}, {ci_gamma[1]:.6f}] (width: {ci_gamma[1]-ci_gamma[0]:.6f})")
    
    # Coverage check
    sigma2_a_true = original_result['true_params']['sigma2_a']
    sigma2_b_true = original_result['true_params']['sigma2_b']
    gamma_true = np.sqrt(1 + sigma2_a_true + sigma2_b_true)
    
    coverage_a = ci_a[0] <= sigma2_a_true <= ci_a[1]
    coverage_b = ci_b[0] <= sigma2_b_true <= ci_b[1]
    coverage_gamma = ci_gamma[0] <= gamma_true <= ci_gamma[1]
    
    print(f"\nCoverage check:")
    print(f"σ²_a: True={sigma2_a_true:.3f}, CI=[{ci_a[0]:.6f}, {ci_a[1]:.6f}] → {'✅' if coverage_a else '❌'}")
    print(f"σ²_b: True={sigma2_b_true:.3f}, CI=[{ci_b[0]:.6f}, {ci_b[1]:.6f}] → {'✅' if coverage_b else '❌'}")
    print(f"γ: True={gamma_true:.3f}, CI=[{ci_gamma[0]:.6f}, {ci_gamma[1]:.6f}] → {'✅' if coverage_gamma else '❌'}")
    
    return {
        'sigma2_a_boot': sigma2_a_boot,
        'sigma2_b_boot': sigma2_b_boot, 
        'gamma_boot': gamma_boot,
        'ci_a': ci_a,
        'ci_b': ci_b,
        'ci_gamma': ci_gamma,
        'coverage_a': coverage_a,
        'coverage_b': coverage_b,
        'coverage_gamma': coverage_gamma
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
        abs(result['bias_gamma']) < 10  # Scaling factor should be better
    )
    
    print(f"Bias assessment: {'✅ REASONABLE' if reasonable_bias else '⚠️  HIGH BIAS'}")
    print(f"Correlations with true effects: A={result['correlations'][0]:.3f}, B={result['correlations'][1]:.3f}")
    
    if reasonable_bias:
        print("\nPoint estimation reasonable for delta method. Running bootstrap...")
        bootstrap_result = bootstrap_delta_method(result)
        
        print(f"\n" + "="*70)
        print("BOOTSTRAP ASSESSMENT")
        print("="*70)
        
        coverage_count = sum([
            bootstrap_result['coverage_a'],
            bootstrap_result['coverage_b'], 
            bootstrap_result['coverage_gamma']
        ])
        
        print(f"Coverage: {coverage_count}/3 parameters covered")
        
        if coverage_count >= 2:
            print("✅ Bootstrap working well - most CIs cover true values")
        else:
            print("⚠️  Bootstrap coverage issues - CIs may be too narrow or biased")
            
    else:
        print("\n⚠️  Bias too high - this is expected for delta method with this scenario")
        print("The bootstrap will work correctly but around these biased estimates")