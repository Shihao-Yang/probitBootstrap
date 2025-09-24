#!/usr/bin/env python3
"""
Quick test of the EM algorithm for probit variance estimation.
"""

import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils import simulate_crossed_re_data, estimate_variance_components_em_probit


def test_em_probit():
    """Quick test of EM algorithm for probit variance estimation."""
    
    print("QUICK TEST: EM Algorithm for Probit Variance Estimation")
    print("=" * 60)
    
    # Simple test case
    np.random.seed(42)
    n_rows, n_cols = 8, 6
    beta_true = np.array([0.2, -0.3])
    sigma_a_true = 0.5
    sigma_b_true = 0.3
    
    print(f"Test setup:")
    print(f"  Data size: {n_rows} × {n_cols} = {n_rows * n_cols} observations")
    print(f"  True σ_A = {sigma_a_true}, σ_B = {sigma_b_true}")
    print(f"  True σ_A² = {sigma_a_true**2:.4f}, σ_B² = {sigma_b_true**2:.4f}")
    print(f"  True total variance = {sigma_a_true**2 + sigma_b_true**2:.4f}")
    print()
    
    # Generate test data
    X, y, row_groups, col_groups, a_true, b_true = simulate_crossed_re_data(
        n_rows, n_cols, beta_true, sigma_a_true, sigma_b_true, seed=42
    )
    
    print(f"Data generated:")
    print(f"  Response rate: {y.mean():.3f}")
    print(f"  True row effects: mean={a_true.mean():.4f}, std={a_true.std():.4f}")
    print(f"  True col effects: mean={b_true.mean():.4f}, std={b_true.std():.4f}")
    print()
    
    # Test EM algorithm
    print("Running EM algorithm...")
    result = estimate_variance_components_em_probit(
        X, y, row_groups, col_groups, max_iter=50, verbose=True
    )
    
    print(f"\nRESULTS:")
    print(f"  Estimated σ_A² = {result['sigma_a_sq']:.4f} (true: {sigma_a_true**2:.4f})")
    print(f"  Estimated σ_B² = {result['sigma_b_sq']:.4f} (true: {sigma_b_true**2:.4f})")
    print(f"  Estimated total = {result['sigma_a_sq'] + result['sigma_b_sq']:.4f} (true: {sigma_a_true**2 + sigma_b_true**2:.4f})")
    print()
    
    # Check biases
    row_bias = result['sigma_a_sq'] - sigma_a_true**2
    col_bias = result['sigma_b_sq'] - sigma_b_true**2
    total_bias = (result['sigma_a_sq'] + result['sigma_b_sq']) - (sigma_a_true**2 + sigma_b_true**2)
    
    print(f"BIAS ANALYSIS:")
    print(f"  Row component bias: {row_bias:.4f} ({100*row_bias/sigma_a_true**2:.1f}%)")
    print(f"  Column component bias: {col_bias:.4f} ({100*col_bias/sigma_b_true**2:.1f}%)")
    print(f"  Total variance bias: {total_bias:.4f} ({100*total_bias/(sigma_a_true**2 + sigma_b_true**2):.1f}%)")
    print()
    
    print(f"ALGORITHM PERFORMANCE:")
    print(f"  Converged: {result['converged']}")
    print(f"  Iterations: {result['n_iter']}")
    print(f"  Final log-likelihood: {result['log_likelihood']:.4f}")
    print(f"  Computation time: {result['computation_time']:.4f}s")
    print(f"  Method: {result['method']}")
    
    # Check effect recovery
    print(f"\nEFFECT RECOVERY:")
    row_effect_corr = np.corrcoef(result['row_effects'], a_true)[0, 1] if len(a_true) > 1 else np.nan
    col_effect_corr = np.corrcoef(result['col_effects'], b_true)[0, 1] if len(b_true) > 1 else np.nan
    
    print(f"  Row effect correlation with true: {row_effect_corr:.3f}")
    print(f"  Column effect correlation with true: {col_effect_corr:.3f}")
    
    return result


if __name__ == "__main__":
    test_result = test_em_probit()
    
    print(f"\n{'='*60}")
    print("TEST CONCLUSION:")
    
    # Quick assessment
    if test_result['converged']:
        print("✅ EM algorithm converged successfully")
    else:
        print("⚠️ EM algorithm did not converge")
    
    if test_result['computation_time'] < 0.5:
        print("✅ Fast computation (< 0.5s)")
    elif test_result['computation_time'] < 2.0:
        print("✅ Reasonable computation (< 2s)")  
    else:
        print("⚠️ Slower computation")
    
    # Check if total variance is well recovered
    sigma_a_true_sq = 0.5**2
    sigma_b_true_sq = 0.3**2
    true_total = sigma_a_true_sq + sigma_b_true_sq
    est_total = test_result['sigma_a_sq'] + test_result['sigma_b_sq']
    recovery_error = abs(est_total - true_total) / true_total
    
    if recovery_error < 0.2:
        print("✅ Good total variance recovery (< 20% error)")
    else:
        print("⚠️ Moderate total variance recovery")
    
    print("Ready for full comparison test!")