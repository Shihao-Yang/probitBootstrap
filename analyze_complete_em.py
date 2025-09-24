#!/usr/bin/env python3
"""
Focused analysis of EM algorithm for complete data only.
Extract and visualize results from the large scale test, focusing on the 
Large_Complete scenario to avoid outliers from missing data cases.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the results
try:
    df = pd.read_csv('results/em_large_scale_combined.csv')
    print("Loaded combined results from previous run")
except FileNotFoundError:
    print("❌ Could not find results/em_large_scale_combined.csv")
    print("Please run the large scale test first")
    exit(1)

# Filter to complete data only
complete_df = df[df['scenario'] == 'Large_Complete'].copy()

print("FOCUSED ANALYSIS: COMPLETE DATA ONLY")
print("=" * 60)
print(f"Data: {len(complete_df)} runs of 25×20 fully observed design")
print()

# Basic statistics
print("PERFORMANCE SUMMARY:")
print("-" * 30)
print(f"  Convergence rate: {complete_df['converged'].mean():.1%}")
print(f"  Average iterations: {complete_df['n_iter'].mean():.1f}")
print(f"  Average time: {complete_df['computation_time'].mean():.3f}s")
print(f"  Data size per run: {complete_df['n_obs'].iloc[0]} observations")
print()

# Variance component analysis
print("VARIANCE COMPONENT RECOVERY:")
print("-" * 40)

sigma_a_true = complete_df['sigma_a_true'].iloc[0]
sigma_b_true = complete_df['sigma_b_true'].iloc[0]
total_true = complete_df['total_true'].iloc[0]

row_est_mean = complete_df['sigma_a_est'].mean()
row_est_std = complete_df['sigma_a_est'].std()
col_est_mean = complete_df['sigma_b_est'].mean()
col_est_std = complete_df['sigma_b_est'].std()
total_est_mean = complete_df['total_est'].mean()
total_est_std = complete_df['total_est'].std()

print(f"  Row (σ_A²):")
print(f"    True: {sigma_a_true:.4f}")
print(f"    Estimated: {row_est_mean:.4f} ± {row_est_std:.4f}")
print(f"    Bias: {row_est_mean - sigma_a_true:+.4f} ({100*(row_est_mean - sigma_a_true)/sigma_a_true:+.1f}%)")

print(f"  Column (σ_B²):")
print(f"    True: {sigma_b_true:.4f}")
print(f"    Estimated: {col_est_mean:.4f} ± {col_est_std:.4f}")
print(f"    Bias: {col_est_mean - sigma_b_true:+.4f} ({100*(col_est_mean - sigma_b_true)/sigma_b_true:+.1f}%)")

print(f"  Total:")
print(f"    True: {total_true:.4f}")
print(f"    Estimated: {total_est_mean:.4f} ± {total_est_std:.4f}")
print(f"    Bias: {total_est_mean - total_true:+.4f} ({100*(total_est_mean - total_true)/total_true:+.1f}%)")
print()

# Effect correlation analysis
print("EFFECT STRUCTURE RECOVERY:")
print("-" * 35)
print(f"  Row effects correlation: {complete_df['row_corr'].mean():.3f} ± {complete_df['row_corr'].std():.3f}")
print(f"  Column effects correlation: {complete_df['col_corr'].mean():.3f} ± {complete_df['col_corr'].std():.3f}")
print()

# Create focused visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('EM Algorithm: Complete Data Analysis (25×20 Design)', fontsize=16)

# Plot 1: Variance component estimates
ax = axes[0, 0]
components = ['Row\n(σ_A²)', 'Column\n(σ_B²)', 'Total']
true_values = [sigma_a_true, sigma_b_true, total_true]
est_means = [row_est_mean, col_est_mean, total_est_mean]
est_stds = [row_est_std, col_est_std, total_est_std]

x = np.arange(len(components))
width = 0.35

bars1 = ax.bar(x - width/2, true_values, width, label='True', alpha=0.8, color='lightblue')
bars2 = ax.bar(x + width/2, est_means, width, yerr=est_stds, label='Estimated', 
               alpha=0.8, color='lightcoral', capsize=5)

ax.set_xlabel('Variance Component')
ax.set_ylabel('Variance')
ax.set_title('Variance Component Recovery')
ax.set_xticks(x)
ax.set_xticklabels(components)
ax.legend()
ax.grid(True, alpha=0.3)

# Add value labels on bars
for bar1, bar2, true_val, est_mean in zip(bars1, bars2, true_values, est_means):
    height1 = bar1.get_height()
    height2 = bar2.get_height()
    ax.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.01,
            f'{true_val:.3f}', ha='center', va='bottom', fontsize=9)
    ax.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.05,
            f'{est_mean:.3f}', ha='center', va='bottom', fontsize=9)

# Plot 2: Recovery ratio distribution
ax = axes[0, 1]
ax.hist(complete_df['total_recovery'], bins=12, alpha=0.7, edgecolor='black', color='skyblue')
ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, label='Perfect Recovery')
ax.axvline(x=complete_df['total_recovery'].mean(), color='blue', linestyle='-', 
           linewidth=2, label=f'Mean: {complete_df["total_recovery"].mean():.3f}')
ax.set_xlabel('Total Variance Recovery Ratio')
ax.set_ylabel('Frequency')
ax.set_title('Recovery Ratio Distribution')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Effect correlations
ax = axes[0, 2]
ax.scatter(complete_df['row_corr'], complete_df['col_corr'], alpha=0.7, s=100, color='green')
ax.set_xlabel('Row Effect Correlation')
ax.set_ylabel('Column Effect Correlation')
ax.set_title('Effect Structure Recovery')
ax.plot([0, 1], [0, 1], 'r--', alpha=0.5)
ax.axhline(y=0.7, color='orange', linestyle=':', alpha=0.7, label='Good Threshold')
ax.axvline(x=0.7, color='orange', linestyle=':', alpha=0.7)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# Plot 4: Individual component bias
ax = axes[1, 0]
row_bias_pct = 100 * complete_df['row_bias'] / sigma_a_true
col_bias_pct = 100 * complete_df['col_bias'] / sigma_b_true

ax.scatter(row_bias_pct, col_bias_pct, alpha=0.7, s=100, color='purple')
ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
ax.axvline(x=0, color='red', linestyle='--', alpha=0.7)
ax.set_xlabel('Row Variance Bias (%)')
ax.set_ylabel('Column Variance Bias (%)')
ax.set_title('Component Bias Patterns')
ax.grid(True, alpha=0.3)

# Add quadrant labels
ax.text(0.95, 0.95, 'Both\nOverest.', transform=ax.transAxes, ha='right', va='top',
        bbox=dict(boxstyle='round', alpha=0.3, facecolor='lightcoral'))
ax.text(0.05, 0.05, 'Both\nUnderest.', transform=ax.transAxes, ha='left', va='bottom',
        bbox=dict(boxstyle='round', alpha=0.3, facecolor='lightblue'))

# Plot 5: Convergence analysis  
ax = axes[1, 1]
converged_df = complete_df[complete_df['converged']]
non_converged_df = complete_df[~complete_df['converged']]

if len(converged_df) > 0:
    ax.hist(converged_df['n_iter'], bins=10, alpha=0.7, label=f'Converged (n={len(converged_df)})',
            edgecolor='black', color='lightgreen')

if len(non_converged_df) > 0:
    # Show non-converged as hitting max iterations
    ax.axvline(x=200, color='red', linestyle='--', linewidth=2, 
               label=f'Max Iter (n={len(non_converged_df)})')

if len(converged_df) > 0:
    ax.axvline(x=converged_df['n_iter'].mean(), color='blue', linestyle='-',
               linewidth=2, label=f'Mean: {converged_df["n_iter"].mean():.1f}')

ax.set_xlabel('Iterations to Convergence')
ax.set_ylabel('Frequency')
ax.set_title('Convergence Analysis')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 6: Computation time vs accuracy
ax = axes[1, 2]
scatter = ax.scatter(complete_df['computation_time'], complete_df['total_recovery'], 
                    c=complete_df['n_iter'], cmap='viridis', alpha=0.7, s=100)
ax.set_xlabel('Computation Time (s)')
ax.set_ylabel('Total Variance Recovery Ratio')
ax.set_title('Speed vs Accuracy Trade-off')
ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Recovery')
ax.legend()
ax.grid(True, alpha=0.3)
plt.colorbar(scatter, ax=ax, label='Iterations')

plt.tight_layout()

# Save the focused plot
plt.savefig('results/em_complete_data_analysis.png', dpi=300, bbox_inches='tight')
print("📊 Complete data visualization saved: results/em_complete_data_analysis.png")
plt.show()

# Summary conclusions
print("\nSUMMARY CONCLUSIONS:")
print("=" * 30)

conv_rate = complete_df['converged'].mean()
if conv_rate > 0.8:
    print("✅ Excellent convergence reliability")
elif conv_rate > 0.6:
    print("✅ Good convergence reliability") 
else:
    print("⚠️ Moderate convergence issues")

recovery_mean = complete_df['total_recovery'].mean()
if 0.9 <= recovery_mean <= 1.1:
    print("✅ Excellent variance recovery")
elif 0.8 <= recovery_mean <= 1.2:
    print("✅ Good variance recovery")
elif 0.6 <= recovery_mean <= 1.5:
    print("⚠️ Moderate variance recovery")
else:
    print("❌ Poor variance recovery")

corr_mean = (complete_df['row_corr'].mean() + complete_df['col_corr'].mean()) / 2
if corr_mean > 0.8:
    print("✅ Excellent effect structure recovery")
elif corr_mean > 0.6:
    print("✅ Good effect structure recovery")
else:
    print("⚠️ Moderate effect structure recovery")

speed_mean = complete_df['computation_time'].mean()
print(f"🚀 Fast computation: {speed_mean:.3f}s average")

print(f"\n🎯 KEY INSIGHT: EM works well for complete data with {conv_rate:.0%} convergence")
print(f"   and {recovery_mean:.2f}x variance recovery on {complete_df['n_obs'].iloc[0]}-observation datasets")