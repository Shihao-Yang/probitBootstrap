# Notes on Bias, Inference, and Variance Estimation

## Bias Results and Regularization Analogy

The bias results, and especially the $\sigma_A^2$ and $\sigma_B^2$, 
reminded me of injecting noise in the covariates. 

This results in biased estimates of $\beta$ that essentially achieve a ridge regression.  
In a way, having noise in the problem model and ignoring it is like having an L2 ridge-type regularization.  

Therefore, I shouldn't be too worried about the bias itself, but rather focus on the inference.

## Inference Coverage

The inference coverage intervals seem correct except for $\gamma_0$.  
I will need to look further into why this is the case.  

Also, the current number of bootstrap runs is not too large. I need to run more.  
However, the initial results already show very interesting and promising behavior.

## Bias Correction Strategy

In order to do bias correction, we need:

$$
\sigma_A^2, \quad \sigma_B^2
$$

These two numbers may be estimable with a random effect model run twice:

1. Once using only the row random effect (ignoring the column random effect).
2. Once using only the column random effect (ignoring the row random effect).

Both approaches should be computationally fast, and each individually will give an estimate of $\sigma_A^2$ and $\sigma_B^2$.  

I need to examine whether they are consistent estimators.


# 
## Alternative Estimation of $\sigma_A^2$ and $\sigma_B^2$

Another idea to estimate $\sigma_A^2$ and $\sigma_B^2$ is to start from 
the **marginal model** that ignores all random effects.  
This gives a biased estimate of $\beta$, but more importantly it provides the **residuals**.  

From the residuals (ignoring bias), we know they are correlated.  
If the random effects model is correct, the residuals have a **low-rank additive structure**:

$$
\hat{\varepsilon}_{ij} \;\approx\; A_i + B_j
$$

That is, each residual can be approximated by a row effect $A_i$ plus a column effect $B_j$.  

### Matrix Decomposition Approach
- Perform a decomposition of the residual matrix so that  
  $\hat{\varepsilon}_{ij} \approx A_i + B_j$ for all observed entries.  
- This is not low rank in the matrix multiplication sense, but rather an **additive row/column decomposition**.  
- Once $A_i$ and $B_j$ are recovered:
  - Compute the empirical standard deviation of $\{A_i\}$ to estimate $\sigma_A^2$.
  - Compute the empirical standard deviation of $\{B_j\}$ to estimate $\sigma_B^2$.
  - Adjust by degrees of freedom ($n-1$, $n-2$, etc.) if necessary.

### Optimization Formulation
We can formalize it as a quadratic optimization problem:

$$
\min_{\{A_i\}, \{B_j\}} 
\sum_{i,j} \big( A_i + B_j - \hat{\varepsilon}_{ij} \big)^2
$$

- This objective is quadratic and convex.  
- Solving it provides closed-form solutions or can be done with standard quadratic programming solvers.  
- The simplicity suggests there may be a **direct closed-form formula** for $A_i$ and $B_j$.  

This approach only requires a matrix decomposition step, making it a **fast and practical method** to estimate $\sigma_A^2$ and $\sigma_B^2$.

Yes — you can get a closed-form solution. The optimization problem you described is:

\min_{\{A_i\}, \{B_j\}}
\sum_{i=1}^n \sum_{j=1}^m \Big( \hat{\varepsilon}_{ij} - (A_i + B_j)\Big)^2

This is essentially an additive two-way ANOVA decomposition without interaction.

⸻

Step 1. Identifiability

Notice that if you add a constant c to all A_i and subtract c from all B_j, the objective does not change.
So we need a normalization constraint, e.g.:

\sum_{j=1}^m B_j = 0 \quad \text{(fix column effects to be centered)}

⸻

Step 2. Closed-Form for A_i and B_j

Let:
	•	\bar{\varepsilon}{i\cdot} = \frac{1}{m} \sum{j=1}^m \hat{\varepsilon}_{ij} (row means)
	•	\bar{\varepsilon}{\cdot j} = \frac{1}{n} \sum{i=1}^n \hat{\varepsilon}_{ij} (column means)
	•	\bar{\varepsilon}{\cdot\cdot} = \frac{1}{nm} \sum{i=1}^n \sum_{j=1}^m \hat{\varepsilon}_{ij} (grand mean)

Then the least-squares solutions are:

\boxed{A_i = \bar{\varepsilon}{i\cdot} - \bar{\varepsilon}{\cdot\cdot}},
\qquad
\boxed{B_j = \bar{\varepsilon}_{\cdot j}}

This satisfies the constraint \sum_j B_j = 0 if we redefine B_j = \bar{\varepsilon}{\cdot j} - \bar{\varepsilon}{\cdot\cdot}.
Alternatively, you can center either the A_i or B_j; both conventions are equivalent up to a constant shift.

⸻

Step 3. Variance Estimates

Once you have the decomposition:
	•	Estimate \sigma_A^2 by the variance of \{A_i\}:
\hat{\sigma}A^2 = \frac{1}{n-1} \sum{i=1}^n \big(A_i - \bar{A}\big)^2
	•	Estimate \sigma_B^2 by the variance of \{B_j\}:
\hat{\sigma}B^2 = \frac{1}{m-1} \sum{j=1}^m \big(B_j - \bar{B}\big)^2

⸻

✅ So the closed-form exists and is simple: just subtract out the grand mean and take row/column averages.
It’s equivalent to the standard two-way additive model with no interaction in linear models.

Would you like me to also write a short Python function that takes a residual matrix and returns A_i, B_j, \hat{\sigma}_A^2, \hat{\sigma}_B^2?

Totally—since $Y_{ij}\in\{0,1\}$ and you’re using a **probit** link, the right formulation is an MLE for additive row/column effects on the *latent* normal scale, holding $\beta^\top x_{ij}$ fixed.

# Probit setup and MLE for $A_i,B_j$

Let

$$
\eta_{ij} \;=\; \beta^\top x_{ij} \;+\; A_i \;+\; B_j,\qquad
p_{ij} \;=\; \Phi(\eta_{ij}),\qquad Y_{ij}\sim\mathrm{Bernoulli}(p_{ij}),
$$

with identifiability constraints (choose one set), e.g.

$$
\sum_i A_i = 0,\qquad \sum_j B_j = 0.
$$

The (observed-data) log-likelihood over observed pairs $(i,j)\in\Omega$ is

$$
\ell(A,B)
= \sum_{(i,j)\in\Omega} \Big[ Y_{ij}\log \Phi(\eta_{ij}) + (1-Y_{ij})\log\big(1-\Phi(\eta_{ij})\big)\Big].
$$

This objective is **not globally concave** in $(A,B)$ under a probit link, so there’s no single-shot closed form. But you *can* use a very simple **EM** (latent-Gaussian) scheme that has **closed-form updates at each iteration**.

---

## EM algorithm with closed-form M-step

The probit model admits a latent variable $Z_{ij}$ such that

$$
Z_{ij} \;=\; \eta_{ij} + \varepsilon_{ij},\quad \varepsilon_{ij}\sim N(0,1),\qquad
Y_{ij}=\mathbf{1}\{Z_{ij}>0\}.
$$

### E-step (compute conditional expectations)

Define $\kappa_{ij}=2Y_{ij}-1\in\{-1,+1\}$, the standard normal pdf $\varphi(\cdot)$, and cdf $\Phi(\cdot)$.
Given current $(A,B)$ (hence current $\eta_{ij}$), the truncated-normal identity gives

$$
\boxed{\;Z^{\star}_{ij}\;=\; \mathbb{E}[Z_{ij}\mid Y_{ij},\eta_{ij}]
\;=\; \eta_{ij} + \kappa_{ij}\,\frac{\varphi\big(\kappa_{ij}\eta_{ij}\big)}{\Phi\big(\kappa_{ij}\eta_{ij}\big)}\;}
$$

for all $(i,j)\in\Omega$.

Let the “offset-removed” pseudo-response be

$$
r_{ij} \;=\; Z^{\star}_{ij} - \beta^\top x_{ij}.
$$

### M-step (least squares for additive effects)

Given $\{r_{ij}\}$, update $A_i,B_j$ by solving

$$
\min_{A,B}\;\sum_{(i,j)\in\Omega} \big(r_{ij} - A_i - B_j\big)^2
\quad\text{s.t.}\quad \sum_i A_i=0,\;\sum_j B_j=0.
$$

* **If the matrix is complete** (all $n\times m$ entries observed), the **closed-form** solution is

$$
\boxed{A_i \;=\; \bar r_{i\cdot} - \bar r_{\cdot\cdot}},\qquad
\boxed{B_j \;=\; \bar r_{\cdot j} - \bar r_{\cdot\cdot}},
$$

where $\bar r_{i\cdot}=\frac{1}{m}\sum_{j} r_{ij}$, $\bar r_{\cdot j}=\frac{1}{n}\sum_{i} r_{ij}$, and $\bar r_{\cdot\cdot}=\frac{1}{nm}\sum_{i,j} r_{ij}$.

* **With holes / missing entries** $(i,j)\notin\Omega$, the normal equations are

$$
m_i A_i + \sum_{j\in\Omega_i} B_j = \sum_{j\in\Omega_i} r_{ij},\qquad
n_j B_j + \sum_{i\in\Omega^j} A_i = \sum_{i\in\Omega^j} r_{ij},
$$

where $m_i=|\Omega_i|$ is the number of observed columns in row $i$, and $n_j=|\Omega^j|$ is the number of observed rows in column $j$.
You can solve this sparse linear system directly, or use **alternating closed-form updates** (Gauss–Seidel):

$$
A_i \leftarrow \frac{1}{m_i}\sum_{j\in\Omega_i}\big(r_{ij}-B_j\),\quad
\text{then center }A\text{ so }\sum_i A_i=0;
$$

$$
B_j \leftarrow \frac{1}{n_j}\sum_{i\in\Omega^j}\big(r_{ij}-A_i\),\quad
\text{then center }B\text{ so }\sum_j B_j=0.
$$

Repeat the E- and M-steps until convergence. Each substep is **closed-form**.

> Intuition: the E-step “Gaussianizes” the binary data via the truncated-normal expectation; the M-step is just a two-way additive least-squares fit to the pseudo-responses.

---

## Estimating $\sigma_A^2$ and $\sigma_B^2$

After convergence, $\{A_i\}$ and $\{B_j\}$ are on the **latent probit scale** (unit residual variance). Estimate the variance components simply by the empirical variances (they’re already mean-zero under the constraints):

$$
\boxed{\;\hat\sigma_A^2 \;=\; \frac{1}{n-1}\sum_{i=1}^n A_i^2,\qquad
\hat\sigma_B^2 \;=\; \frac{1}{m-1}\sum_{j=1}^m B_j^2.\;}
$$

(Use $n-1$ and $m-1$ or your preferred d.f. correction.)

---

## Alternative: IRLS view (also closed-form per iteration)

You can also maximize $\ell(A,B)$ via **Iteratively Reweighted Least Squares** treating $\eta_{ij}$ as the linear predictor:

* $\mu_{ij}=\Phi(\eta_{ij})$, $g^{-1}(\eta)=\Phi(\eta)$, $d\mu/d\eta = \varphi(\eta)$.
* Working response: $z_{ij}=\eta_{ij} + \dfrac{Y_{ij}-\mu_{ij}}{d\mu/d\eta} = \eta_{ij} + \dfrac{Y_{ij}-\Phi(\eta_{ij})}{\varphi(\eta_{ij})}$.
* Weights: $w_{ij}=\dfrac{(d\mu/d\eta)^2}{\mu_{ij}(1-\mu_{ij})} = \dfrac{\varphi(\eta_{ij})^2}{\Phi(\eta_{ij})(1-\Phi(\eta_{ij}))}$.

At each IRLS step, solve the **weighted** two-way additive least squares for $z_{ij}$ with weights $w_{ij}$. With complete data, there are fast solvers; with holes, alternate row/column weighted means as above.

The EM route is often simpler to implement and numerically stable for probit.

