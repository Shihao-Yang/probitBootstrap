#!/usr/bin/env python3
"""
Unit test: What do univariate random effects models estimate when applied to crossed RE data?

This focused test examines the fundamental question: when we have data generated from
crossed random effects (both row and column effects), what variance components do
we recover when fitting:
1. Row-only random effects model
2. Column-only random effects model

This is crucial to understand before proceeding with bias correction.

Author: GitHub Copilot
Date: September 24, 2025
"""

import numpy as np
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.random_effects_probit import RandomEffectsProbit
from src.utils import simulate_crossed_re_data
import scipy.stats as stats

def test_univariate_on_crossed_data():
    """
    Test what univariate RE models estimate when applied to crossed RE data.
    """
    print("UNIT TEST: Univariate Random Effects on Crossed Random Effects Data")
    print("=" * 70)
    
    # Set up one specific scenario
    np.random.seed(12345)  # Fixed seed for reproducibility
    
    # True crossed random effects structure
    n_rows, n_cols = 20, 15
    beta_true = np.array([0.3, -0.6, 0.4])
    sigma_a_true = 0.5  # Row variance
    sigma_b_true = 0.3  # Column variance
    
    print("TRUE DATA GENERATING PROCESS:")
    print(f"  Model: P(Y_ij = 1) = Φ(X_ij β + a_i + b_j)")
    print(f"  β_true: {beta_true}")
    print(f"  σ_A_true: {sigma_a_true} (σ_A² = {sigma_a_true**2:.4f})")
    print(f"  σ_B_true: {sigma_b_true} (σ_B² = {sigma_b_true**2:.4f})")
    print(f"  Total RE variance: σ_A² + σ_B² = {sigma_a_true**2 + sigma_b_true**2:.4f}")
    print()
    
    # Generate crossed random effects data
    X, y, row_groups, col_groups, a_true, b_true = simulate_crossed_re_data(
        n_rows, n_cols, beta_true, sigma_a_true, sigma_b_true, seed=12345
    )
    
    print("GENERATED DATA:")
    print(f"  Observations: {len(y)}")
    print(f"  Rows: {n_rows}, Columns: {n_cols}")
    print(f"  Response rate: {y.mean():.3f}")
    print(f"  Row effects range: [{np.min(a_true):.3f}, {np.max(a_true):.3f}]")
    print(f"  Column effects range: [{np.min(b_true):.3f}, {np.max(b_true):.3f}]")
    
    # DEBUG: Check group assignments
    print(f"  Row groups range: [{np.min(row_groups)}, {np.max(row_groups)}]")
    print(f"  Col groups range: [{np.min(col_groups)}, {np.max(col_groups)}]")
    print(f"  Unique row groups: {len(np.unique(row_groups))}")
    print(f"  Unique col groups: {len(np.unique(col_groups))}")
    print(f"  First 10 row groups: {row_groups[:10]}")
    print(f"  First 10 col groups: {col_groups[:10]}")
    print()
    
    # Diagnostic: Check empirical variances
    print("EMPIRICAL VERIFICATION:")
    print(f"  Empirical var(a_i): {np.var(a_true):.4f} (should ≈ {sigma_a_true**2:.4f})")
    print(f"  Empirical var(b_j): {np.var(b_true):.4f} (should ≈ {sigma_b_true**2:.4f})")
    print()
    
    # Test 1: Fit row-only random effects model
    print("TEST 1: ROW-ONLY RANDOM EFFECTS MODEL")
    print("-" * 40)
    print("Fitting: P(Y_ij = 1) = Φ(X_ij β + u_i) where u_i ~ N(0, σ²)")
    print("(This model ignores column effects b_j)")
    
    try:
        row_model = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
        row_model.fit(X, y, row_groups)
        
        print("Row-only model results:")
        print(f"  Estimated β: {row_model.beta_}")
        print(f"  Estimated σ: {row_model.sigma_:.4f}")
        print(f"  Estimated σ²: {row_model.sigma_**2:.4f}")
        print(f"  Log-likelihood: {row_model.log_likelihood_:.2f}")
        print()
        
        # Interpretation
        sigma_row_sq = row_model.sigma_**2
        print("INTERPRETATION:")
        print(f"  True total RE variance: {sigma_a_true**2 + sigma_b_true**2:.4f}")
        print(f"  Row model captures: {sigma_row_sq:.4f}")
        print(f"  Fraction captured: {sigma_row_sq / (sigma_a_true**2 + sigma_b_true**2):.3f}")
        print()
        
    except Exception as e:
        print(f"Row model fitting failed: {e}")
        row_model = None
        sigma_row_sq = np.nan
    
    # Test 2: Fit column-only random effects model  
    print("TEST 2: COLUMN-ONLY RANDOM EFFECTS MODEL")
    print("-" * 40)
    print("Fitting: P(Y_ij = 1) = Φ(X_ij β + v_j) where v_j ~ N(0, σ²)")
    print("(This model ignores row effects a_i)")
    
    try:
        col_model = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
        col_model.fit(X, y, col_groups)
        
        print("Column-only model results:")
        print(f"  Estimated β: {col_model.beta_}")
        print(f"  Estimated σ: {col_model.sigma_:.4f}")
        print(f"  Estimated σ²: {col_model.sigma_**2:.4f}")
        print(f"  Log-likelihood: {col_model.log_likelihood_:.2f}")
        print()
        
        # Interpretation
        sigma_col_sq = col_model.sigma_**2
        print("INTERPRETATION:")
        print(f"  True total RE variance: {sigma_a_true**2 + sigma_b_true**2:.4f}")
        print(f"  Column model captures: {sigma_col_sq:.4f}")
        print(f"  Fraction captured: {sigma_col_sq / (sigma_a_true**2 + sigma_b_true**2):.3f}")
        print()
        
    except Exception as e:
        print(f"Column model fitting failed: {e}")
        col_model = None
        sigma_col_sq = np.nan
    
    # Test 3: Compare with marginal probit
    print("TEST 3: MARGINAL PROBIT COMPARISON")
    print("-" * 40)
    
    from src.probit_models import MarginalProbit
    
    # Add intercept for marginal probit
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    marginal_model = MarginalProbit()
    marginal_model.fit(X_with_intercept, y)
    
    print("Marginal probit results:")
    print(f"  Estimated γ: {marginal_model.gamma}")
    print()
    
    # Theoretical analysis
    print("THEORETICAL ANALYSIS:")
    print("-" * 40)
    
    # The marginal model should recover γ = β / sqrt(1 + σ_A² + σ_B²)
    total_var = 1 + sigma_a_true**2 + sigma_b_true**2
    theoretical_gamma = np.concatenate([[beta_true[0]], beta_true[1:]]) / np.sqrt(total_var)
    
    print(f"Expected marginal γ = β / sqrt(1 + σ_A² + σ_B²):")
    print(f"  Total variance: 1 + {sigma_a_true**2:.4f} + {sigma_b_true**2:.4f} = {total_var:.4f}")
    print(f"  Shrinkage factor: 1/sqrt({total_var:.4f}) = {1/np.sqrt(total_var):.4f}")
    print(f"  Theoretical γ: {theoretical_gamma}")
    print(f"  Estimated γ: {marginal_model.gamma}")
    print(f"  Difference: {marginal_model.gamma - theoretical_gamma}")
    print()
    
    # Summary and assessment
    print("ASSESSMENT FOR BIAS CORRECTION:")
    print("=" * 40)
    
    if row_model is not None and col_model is not None:
        estimated_total = sigma_row_sq + sigma_col_sq
        true_total = sigma_a_true**2 + sigma_b_true**2
        
        print(f"1. True variance components:")
        print(f"   σ_A² = {sigma_a_true**2:.4f}, σ_B² = {sigma_b_true**2:.4f}")
        print(f"   Total = {true_total:.4f}")
        print()
        
        print(f"2. Univariate model estimates:")
        print(f"   Row-only σ² = {sigma_row_sq:.4f}")
        print(f"   Column-only σ² = {sigma_col_sq:.4f}")
        print(f"   Sum = {estimated_total:.4f}")
        print()
        
        print(f"3. Bias correction feasibility:")
        recovery_ratio = estimated_total / true_total
        print(f"   Recovery ratio: {recovery_ratio:.3f}")
        
        if recovery_ratio < 0.5:
            print("   ⚠ WARNING: Univariate models capture < 50% of true variance")
            print("   Bias correction may be limited in effectiveness")
        elif recovery_ratio < 0.8:
            print("   ⚠ CAUTION: Partial variance recovery")
            print("   Bias correction will provide partial improvement")
        else:
            print("   ✓ GOOD: Reasonable variance recovery")
            print("   Bias correction should be effective")
            
        # Proposed correction factor
        if not np.isnan(estimated_total) and estimated_total > 0:
            proposed_correction = 1 / np.sqrt(1 + estimated_total)
            true_correction = 1 / np.sqrt(1 + true_total)
            print()
            print(f"4. Correction factors:")
            print(f"   True correction: {true_correction:.4f}")
            print(f"   Proposed correction: {proposed_correction:.4f}")
            print(f"   Factor ratio: {proposed_correction/true_correction:.3f}")
            
        print()
        print("RECOMMENDATION:")
        if recovery_ratio >= 0.7:
            print("✓ Proceed with bias correction using these variance estimates")
        elif recovery_ratio >= 0.4:
            print("⚠ Proceed with caution - partial bias correction expected")
        else:
            print("✗ Reconsider approach - poor variance recovery")
    
    else:
        print("Cannot assess - model fitting failed")
    
    # TRANSPOSE TEST - Critical validation!
    print("\n" + "="*70)
    print("TRANSPOSE TEST: Swap rows and columns")
    print("="*70)
    print("If implementation is correct, variance estimates should swap:")
    print(f"  Original: Row σ² = {sigma_row_sq:.4f}, Column σ² = {sigma_col_sq:.4f}")
    print()
    
    # Create transposed data: swap row and column group assignments
    X_transposed = X.copy()  # Predictors stay the same
    y_transposed = y.copy()  # Responses stay the same  
    row_groups_transposed = col_groups.copy()  # What were columns become rows
    col_groups_transposed = row_groups.copy()  # What were rows become columns
    
    # Also need to swap the true effects for comparison
    # In transposed data: "rows" have true effects b_true, "columns" have true effects a_true
    
    print("TRANSPOSED DATA STRUCTURE:")
    print(f"  Original structure: {n_rows} rows × {n_cols} columns")
    print(f"  Transposed structure: {n_cols} rows × {n_rows} columns")
    print(f"  Row groups (was col): range [{np.min(row_groups_transposed)}, {np.max(row_groups_transposed)}]")
    print(f"  Col groups (was row): range [{np.min(col_groups_transposed)}, {np.max(col_groups_transposed)}]")
    print()
    
    # Test transposed row-only model (should capture what was originally column variance)
    print("TRANSPOSED ROW-ONLY MODEL:")
    print("(Should capture original column variance σ_B²)")
    
    try:
        row_model_T = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
        row_model_T.fit(X_transposed, y_transposed, row_groups_transposed)
        
        sigma_row_sq_T = row_model_T.sigma_**2
        print(f"  Transposed row-only σ²: {sigma_row_sq_T:.4f}")
        print(f"  Should match original column σ²: {sigma_col_sq:.4f}")
        print(f"  Difference: {abs(sigma_row_sq_T - sigma_col_sq):.6f}")
        
    except Exception as e:
        print(f"  Failed: {e}")
        sigma_row_sq_T = np.nan
    
    print()
    
    # Test transposed column-only model (should capture what was originally row variance)  
    print("TRANSPOSED COLUMN-ONLY MODEL:")
    print("(Should capture original row variance σ_A²)")
    
    try:
        col_model_T = RandomEffectsProbit(method='gauss_hermite', quad_points=15)
        col_model_T.fit(X_transposed, y_transposed, col_groups_transposed)
        
        sigma_col_sq_T = col_model_T.sigma_**2
        print(f"  Transposed column-only σ²: {sigma_col_sq_T:.4f}")
        print(f"  Should match original row σ²: {sigma_row_sq:.4f}")
        print(f"  Difference: {abs(sigma_col_sq_T - sigma_row_sq):.6f}")
        
    except Exception as e:
        print(f"  Failed: {e}")
        sigma_col_sq_T = np.nan
    
    print()
    
    # VALIDATION RESULTS
    print("TRANSPOSE TEST RESULTS:")
    print("-" * 40)
    
    if not (np.isnan(sigma_row_sq_T) or np.isnan(sigma_col_sq_T)):
        # Check if estimates swapped correctly
        row_swap_error = abs(sigma_row_sq_T - sigma_col_sq)
        col_swap_error = abs(sigma_col_sq_T - sigma_row_sq)
        
        tolerance = 0.01  # Allow small numerical differences
        
        print(f"Original estimates:")
        print(f"  Row σ² = {sigma_row_sq:.4f}, Column σ² = {sigma_col_sq:.4f}")
        print(f"Transposed estimates:")
        print(f"  Row σ² = {sigma_row_sq_T:.4f}, Column σ² = {sigma_col_sq_T:.4f}")
        print()
        
        if row_swap_error < tolerance and col_swap_error < tolerance:
            print("✅ TRANSPOSE TEST PASSED!")
            print("   Variance estimates swapped correctly")
            print("   Random effects implementation is CORRECT")
        else:
            print("❌ TRANSPOSE TEST FAILED!")
            print(f"   Row swap error: {row_swap_error:.6f} (tolerance: {tolerance})")
            print(f"   Column swap error: {col_swap_error:.6f} (tolerance: {tolerance})")
            print("   There may be a bug in the random effects implementation")
            
        print()
        transpose_test_passed = (row_swap_error < tolerance and col_swap_error < tolerance)
    else:
        print("❓ TRANSPOSE TEST INCONCLUSIVE")
        print("   One or both transposed models failed to fit")
        transpose_test_passed = False
    
    # Update the final return to include transpose test results
    return {
        'row_model': row_model,
        'col_model': col_model,
        'marginal_model': marginal_model,
        'transpose_test': {
            'row_model_T': row_model_T if 'row_model_T' in locals() else None,
            'col_model_T': col_model_T if 'col_model_T' in locals() else None,
            'passed': transpose_test_passed
        },
        'true_params': {
            'beta': beta_true,
            'sigma_a': sigma_a_true,
            'sigma_b': sigma_b_true
        },
        'data': (X, y, row_groups, col_groups, a_true, b_true)
    }

if __name__ == "__main__":
    test_univariate_on_crossed_data()