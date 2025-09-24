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
