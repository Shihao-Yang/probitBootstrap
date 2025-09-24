#!/usr/bin/env python3
"""
Debug: Why are row-only and column-only models giving identical results?
"""

import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.random_effects_probit import RandomEffectsProbit
from src.utils import simulate_crossed_re_data

def debug_identical_estimates():
    """Debug why row and column models give same estimates."""
    
    print("DEBUGGING IDENTICAL ESTIMATES")
    print("=" * 50)
    
    # Simple test case
    np.random.seed(999)
    n_rows, n_cols = 5, 4  # Very small for debugging
    beta_true = np.array([0.0, 1.0])  # Simple: intercept + one coef
    sigma_a_true = 0.8  # Large row effect
    sigma_b_true = 0.2  # Small column effect
    
    X, y, row_groups, col_groups, a_true, b_true = simulate_crossed_re_data(
        n_rows, n_cols, beta_true, sigma_a_true, sigma_b_true, seed=999
    )
    
    print("SETUP:")
    print(f"  Data: {len(y)} obs, {n_rows} rows, {n_cols} cols")
    print(f"  True σ_A = {sigma_a_true} (large), σ_B = {sigma_b_true} (small)")
    print(f"  True row effects: {a_true}")
    print(f"  True col effects: {b_true}")
    print(f"  Response: {y}")
    print()
    
    print("GROUP ASSIGNMENTS:")
    for i in range(min(20, len(y))):
        print(f"  obs {i}: row={row_groups[i]}, col={col_groups[i]}, y={y[i]}")
    print()
    
    # Fit row-only model with debugging
    print("ROW-ONLY MODEL:")
    print(f"  Groups: {row_groups}")
    print(f"  Unique groups: {np.unique(row_groups)}")
    
    row_model = RandomEffectsProbit(method='gauss_hermite', quad_points=10)
    
    # Check if the fit method is working correctly
    try:
        row_model.fit(X, y, row_groups)
        print(f"  Success: β={row_model.beta_}, σ={row_model.sigma_:.4f}")
    except Exception as e:
        print(f"  Failed: {e}")
    print()
    
    # Fit column-only model with debugging  
    print("COLUMN-ONLY MODEL:")
    print(f"  Groups: {col_groups}")
    print(f"  Unique groups: {np.unique(col_groups)}")
    
    col_model = RandomEffectsProbit(method='gauss_hermite', quad_points=10)
    
    try:
        col_model.fit(X, y, col_groups)
        print(f"  Success: β={col_model.beta_}, σ={col_model.sigma_:.4f}")
    except Exception as e:
        print(f"  Failed: {e}")
    print()
    
    # Test with clearly different group structures
    print("SANITY CHECK WITH ARTIFICIAL GROUPS:")
    print("-" * 40)
    
    # Create obviously different grouping
    artificial_groups_1 = np.zeros(len(y))  # All observations in one group
    artificial_groups_2 = np.arange(len(y))  # Each observation its own group
    
    print("Test 1: All obs in one group (should give σ≈0)")
    try:
        test1_model = RandomEffectsProbit(method='gauss_hermite', quad_points=10)
        test1_model.fit(X, y, artificial_groups_1)
        print(f"  Result: β={test1_model.beta_}, σ={test1_model.sigma_:.4f}")
    except Exception as e:
        print(f"  Failed: {e}")
        
    print("Test 2: Each obs its own group (should fail or give large σ)")
    try:
        test2_model = RandomEffectsProbit(method='gauss_hermite', quad_points=10)
        test2_model.fit(X, y, artificial_groups_2)
        print(f"  Result: β={test2_model.beta_}, σ={test2_model.sigma_:.4f}")
    except Exception as e:
        print(f"  Failed: {e}")
    
    # Check if the optimization is getting stuck
    print("\nOPTIMIZATION CHECK:")
    print("-" * 20)
    
    # Try different starting values for row model
    initial_params_1 = np.array([0.0, 0.5, np.log(0.1)])  # Small σ start
    initial_params_2 = np.array([0.0, 0.5, np.log(1.0)])  # Large σ start
    
    print("Row model with different starting values:")
    for i, init_params in enumerate([initial_params_1, initial_params_2]):
        try:
            test_model = RandomEffectsProbit()
            test_model.fit(X, y, row_groups, initial_params=init_params)
            print(f"  Init {i+1}: β={test_model.beta_}, σ={test_model.sigma_:.4f}")
        except Exception as e:
            print(f"  Init {i+1}: Failed - {e}")

if __name__ == "__main__":
    debug_identical_estimates()