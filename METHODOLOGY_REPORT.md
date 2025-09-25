# Comprehensive Methodology Report: Probit Models with Crossed Random Effects

## Executive Summary

This document provides a comprehensive analysis of variance estimation methods for probit models with crossed random effects, with particular focus on missing data patterns and honest assessment of current capabilities. Our investigation reveals that while delta method approaches show promise for variance component estimation, significant gaps remain in bias correction validation and complete ARC method implementation.

## Table of Contents

1. [Mathematical Foundation and Notation](#1-mathematical-foundation-and-notation)
2. [Missing Data Patterns and Observation Index](#2-missing-data-patterns-and-observation-index)
3. [What We Have: Validated Components](#3-what-we-have-validated-components)
4. [What We Don't Have: Open Questions](#4-what-we-dont-have-open-questions)
5. [Method Implementation and Results](#5-method-implementation-and-results)
6. [Alternative Method Failures](#6-alternative-method-failures)
7. [Future Work and Research Directions](#7-future-work-and-research-directions)
8. [Conclusions and Practical Recommendations](#8-conclusions-and-practical-recommendations)

---

## 1. Mathematical Foundation and Notation

### 1.1 Model Specification (Following Original ARC Paper)

We consider a probit model with crossed random effects following the notation from Bellio et al. (2023):

**True Model:**
$$\text{Pr}(Y_{ij} = 1 | a_i, b_j) = \Phi(\mathbf{x}_{ij}^T \boldsymbol{\beta} + a_i + b_j)$$

where:
- $Y_{ij} \in \{0,1\}$ is the binary response for row $i$ and column $j$
- $\mathbf{x}_{ij} \in \mathbb{R}^p$ are covariates 
- $\boldsymbol{\beta} \in \mathbb{R}^p$ are the **true** (unattenuated) coefficients
- $a_i \sim \mathcal{N}(0, \sigma_A^2)$ are row random effects ($i = 1, \ldots, R$)
- $b_j \sim \mathcal{N}(0, \sigma_B^2)$ are column random effects ($j = 1, \ldots, C$)
- $\Phi(\cdot)$ is the standard normal CDF

**Marginal Model:**
$$\text{Pr}(Y_{ij} = 1) = \Phi(\mathbf{x}_{ij}^T \boldsymbol{\gamma})$$

where $\boldsymbol{\gamma} = \boldsymbol{\beta} / \sqrt{1 + \sigma_A^2 + \sigma_B^2}$ are the **attenuated coefficients**.

### 1.2 Critical Notation Distinction

**IMPORTANT**: This follows the original ARC paper notation exactly:
- $\boldsymbol{\beta}$: True coefficients (what we ultimately want)
- $\boldsymbol{\gamma}$: Attenuated coefficients (what marginal probit estimates)
- Relationship: $\boldsymbol{\beta} = \boldsymbol{\gamma} \sqrt{1 + \sigma_A^2 + \sigma_B^2}$

---

## 2. Missing Data Patterns and Observation Index

### 2.1 The Missing Data Reality

**Critical Missing Component in Previous Analysis**: We do NOT have a fully observed $R \times C$ matrix. Instead:

- **Observation Set**: $\mathcal{S} \subset \{1, 2, \ldots, R\} \times \{1, 2, \ldots, C\}$
- **Observed Data**: $\{(Y_{ij}, \mathbf{x}_{ij}) : (i,j) \in \mathcal{S}\}$  
- **Missing Pattern**: Typically $|\mathcal{S}| = N \ll R \times C$ (sparse sampling)

### 2.2 Missing Data Structure in Our Simulations

Our empirical studies considered:
- **Complete Data**: All $(i,j)$ pairs observed
- **20% Missing**: Random missing pattern 
- **40% Missing**: Random missing pattern
- **60% Missing**: Random missing pattern

### 2.3 Index Notation for Clarity

For row $i$: $\mathcal{J}_i = \{j : (i,j) \in \mathcal{S}\}$ (observed columns for row $i$)
For column $j$: $\mathcal{I}_j = \{i : (i,j) \in \mathcal{S}\}$ (observed rows for column $j$)

**Missing Data Assumption**: Missing at random (MAR) - the missingness pattern is non-informative.

---

## 3. What We Have: Validated Components

### 3.1 ✅ Marginal Probit Estimation

**Status**: **VALIDATED**

We have confirmed that:
1. **Marginal probit MLE** consistently estimates $\boldsymbol{\gamma}$ (attenuated coefficients)
2. **Systematic bias relationship**: $\boldsymbol{\gamma} = \boldsymbol{\beta} / \sqrt{1 + \sigma_A^2 + \sigma_B^2}$
3. **Bootstrap coverage**: Even with biased estimates, bootstrap provides correct coverage for the biased parameters

**Evidence**: Bootstrap calibration studies show nominal 95% coverage for $\boldsymbol{\gamma}$ estimates.

### 3.2 ✅ Delta Method for Variance Components

**Status**: **VALIDATED FOR VARIANCE ESTIMATION**

Our delta method implementation provides:

**Pseudo-residuals**:
$$r_{ij} = \frac{Y_{ij} - \hat{p}_{ij}}{\max\{\phi(\hat{\eta}_{ij}), \epsilon\}}$$
where $\hat{p}_{ij} = \Phi(\mathbf{x}_{ij}^T \hat{\boldsymbol{\gamma}})$ and $\hat{\eta}_{ij} = \mathbf{x}_{ij}^T \hat{\boldsymbol{\gamma}}$.

**Effect Estimation**:
- **Complete data**: Simple averaging over observed indices
- **Missing data**: Iterative Gauss-Seidel updates

**Variance Components**:
$$\hat{\sigma}_A^2 = \text{Var}(\hat{a}_i), \quad \hat{\sigma}_B^2 = \text{Var}(\hat{b}_j)$$

### 3.3 ✅ Method Comparison and Reliability

**Status**: **VALIDATED**

**Delta Method Performance** (200 simulation runs):
- ✅ **100% convergence rate** (vs 50% for MLE alternatives)  
- ✅ **Stable estimates** across missing data scenarios
- ✅ **Reasonable bias**: 14-21% with ≤40% missing data

**Performance by Missing Data Level**:
- Complete data: ~15% absolute bias, 0.88 effect correlations
- 20% missing: ~18% absolute bias, 0.85 effect correlations  
- 40% missing: ~21% absolute bias, 0.81 effect correlations
- 60% missing: ~36% absolute bias, 0.75 effect correlations

### 3.4 ✅ Alternative Method Limitations

**Status**: **DOCUMENTED**

1. **EM Algorithms**: Fail to converge due to identifiability issues
2. **Single-Effect MLE**: Severe bias in variance estimates (50%+ errors)
3. **Regularized EM**: Still suffers from fundamental identifiability problems

---

## 4. What We Don't Have: Open Questions

### 4.1 ❌ Bias Correction Validation

**Status**: **UNKNOWN QUALITY**

**What We Know**:
- Theoretical bias correction: $\hat{\boldsymbol{\beta}} = \hat{\boldsymbol{\gamma}} \sqrt{1 + \hat{\sigma}_A^2 + \hat{\sigma}_B^2}$
- We can compute this correction

**What We DON'T Know**:
- **How good is this bias correction?** No empirical validation
- **Bootstrap performance for corrected estimates**: Unknown coverage properties
- **Uncertainty propagation**: How estimation errors in $(\hat{\sigma}_A^2, \hat{\sigma}_B^2)$ affect $\hat{\boldsymbol{\beta}}$

### 4.2 ❌ Complete ARC Method Implementation

**Status**: **NOT IMPLEMENTED**

**Missing Components**:
- Row-wise likelihood estimation: $L_{\text{row}}(\tau_A^2)$
- Column-wise likelihood estimation: $L_{\text{col}}(\tau_B^2)$ 
- Three-stage estimation procedure from original paper
- Sandwich variance estimator for final parameters

### 4.3 ❌ Theoretical Guarantees for Delta Method

**Status**: **LACKS THEORY**

**Unknown Properties**:
- Asymptotic distribution of $(\hat{\sigma}_A^2, \hat{\sigma}_B^2)$
- Consistency conditions for missing data scenarios
- Optimal weighting scheme theoretical justification

### 4.4 ❌ Large-Scale Performance

**Status**: **UNTESTED**

**Simulation Limitations**:
- Small-scale simulations only ($N \leq 10,000$)
- No computational scalability assessment
- Limited missing data pattern exploration

---

## 5. Method Implementation and Results

### 5.1 Delta Method Implementation

**Core Algorithm** (from `test_delta_method_effects.py`):

```python
class DeltaMethodEffects:
    def __init__(self, weighted=True):
        self.weighted = weighted
        
    def estimate_effects(self, Y, X, gamma_hat, missing_mask=None):
        # Compute pseudo-residuals
        eta = X @ gamma_hat
        p_hat = norm.cdf(eta)
        weights = norm.pdf(eta) if self.weighted else np.ones_like(eta)
        residuals = (Y - p_hat) / np.maximum(weights, 1e-8)
        
        # Estimate effects (Gauss-Seidel for missing data)
        # ... implementation details
        
        return row_effects, col_effects
```

### 5.2 Empirical Results Summary

![Delta Method Performance](results/comprehensive_delta_method_evaluation.png)

**Key Findings**:
1. **Weighted method marginally better** than unweighted
2. **Stable convergence** across all scenarios
3. **Performance degrades gracefully** with increasing missingness

### 5.3 Statistical Validation

**Comprehensive evaluation results** (saved in `results/comprehensive_delta_method_results.csv`):
- 200 simulation runs × 4 missing data scenarios
- Statistical significance testing (paired t-tests)
- Effect size analysis (Cohen's d)
- Stability metrics (coefficient of variation)

---

## 6. Alternative Method Failures

### 6.1 EM Algorithm Issues

**Fundamental Problems**:
1. **Identifiability**: Cannot separate $a_i$, $b_j$, and intercept terms
2. **Numerical instability**: Variance estimates become negative
3. **Non-convergence**: Frequently fails to reach convergence criteria

**Evidence**: Multiple EM implementations tested, all showing <50% convergence rates.

### 6.2 Single-Effect MLE Problems  

**Severe Bias Issues**:
- Row-only model: Attributes all variation to row effects
- Column-only model: Attributes all variation to column effects
- Neither provides unbiased variance component estimates

**Documented Failure**: >50% bias in variance estimates across all scenarios.

---

## 7. Future Work and Research Directions

### 7.1 Immediate Priorities

#### 7.1.1 Bias Correction Validation
- **Design empirical study** to validate $\hat{\boldsymbol{\beta}} = \hat{\boldsymbol{\gamma}} \sqrt{1 + \hat{\sigma}_A^2 + \hat{\sigma}_B^2}$
- **Bootstrap analysis** for bias-corrected coefficients
- **Coverage studies** for confidence intervals

#### 7.1.2 Complete ARC Implementation
- **Implement row/column likelihoods** following original paper
- **Three-stage estimation** with proper variance estimation
- **Comparative study** vs delta method approach

#### 7.1.3 Theoretical Development
- **Asymptotic theory** for delta method estimators
- **Consistency proofs** under missing data
- **Optimal weighting** theoretical justification

### 7.2 Research Extensions

#### 7.2.1 Methodology Extensions
- **Logistic regression** adaptation
- **Multiple random effects** (three-way, etc.)
- **Informative missingness** handling

#### 7.2.2 Computational Scalability
- **Large-scale implementation** ($N > 100,000$)
- **Parallel computing** algorithms
- **Memory-efficient** storage patterns

#### 7.2.3 Real Data Applications
- **E-commerce datasets** (like Stitch Fix)
- **Educational assessment** data
- **Healthcare outcomes** research

---

## 8. Conclusions and Practical Recommendations

### 8.1 Current State Assessment

**What Works**:
- ✅ Delta method provides stable variance component estimates
- ✅ Marginal probit gives consistent (though biased) coefficient estimates  
- ✅ Bootstrap provides valid inference for what we estimate

**What Needs Work**:
- ❌ Bias correction validation is incomplete
- ❌ Full ARC method implementation missing
- ❌ Large-scale computational performance unknown

### 8.2 Practical Guidance

**For Current Use**:
1. **Use delta method** for variance component estimation
2. **Apply weighted version** (marginally better performance)
3. **Bootstrap marginal estimates** for valid inference on $\boldsymbol{\gamma}$
4. **Be cautious with bias correction** until validation complete

**Not Recommended**:
- EM algorithms (convergence issues)
- Single-effect MLE (severe bias)
- Bias correction without validation

### 8.3 Research Priority Ranking

**High Priority**:
1. Bias correction empirical validation
2. Complete ARC method implementation  
3. Large-scale computational studies

**Medium Priority**:
4. Theoretical development for delta method
5. Alternative missing data mechanisms
6. Extension to other link functions

**Lower Priority**:
7. Multi-way crossed effects
8. Computational optimization
9. Software package development

### 8.4 Final Assessment

Our investigation has established a **solid foundation** for variance estimation in crossed random effects probit models, but **significant gaps remain** in bias correction and complete methodology implementation. The delta method approach shows promise but requires further validation before deployment in practice.

**Honest Conclusion**: We have made substantial progress on variance estimation, but a complete, validated solution for bias-corrected inference in crossed random effects probit models remains future work.

---

## Appendix: Key Files and Results

### Generated Results Files
- `results/comprehensive_delta_method_evaluation.png`: Main visualization
- `results/comprehensive_delta_method_results.csv`: Raw simulation data  
- `results/comprehensive_delta_method_summary.csv`: Statistical summaries
- `results/delta_method_evaluation_summary.txt`: Executive summary

### Implementation Files
- `test_delta_method_effects.py`: Core delta method implementation
- `comprehensive_delta_method_study.py`: Large-scale empirical evaluation
- `focused_delta_method_analysis.py`: Weighted vs unweighted comparison
- `src/probit_models.py`: Marginal probit implementation
- `src/random_effects_probit.py`: Single-effect MLE (for comparison)

### Key Dependencies
- Python 3.11+ 
- NumPy, SciPy (numerical computation)
- Pandas (data manipulation)
- Matplotlib, Seaborn (visualization)  
- tqdm (progress tracking)

---

*Document prepared: December 2024*  
*Status: Living document - updates as research progresses*