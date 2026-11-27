# FM-MSTC

**Finite mixtures of multivariate skew-t distributions for censored data**

R and C++ code for maximum likelihood estimation of finite mixtures of multivariate skew-t (FM-MST) distributions when the data are subject to censoring (left, right or interval) and/or missing values. Parameters are estimated with an ECME algorithm, and standard errors are obtained from an empirical information matrix (including the degrees of freedom ν).

The model uses the centered parameterization of the article: for component *j*,

```
Y | Z_ij = 1 ~ ST_p(μ_j + κ_j Δ_j, Σ_j, λ_j, ν_j),    μ_j = E[Y | Z_ij = 1],
```

so `mu` in the code is always the **component mean**.

## Files (`R/`)

| File | Description |
|------|-------------|
| `FMST_utils.R` | R functions: data generation (`rMMSTC()`), model fitting (`fit.FMMSTC()`), model selection (`select.FMMSTC()`), standard errors (`SE.FMMSTC.at()`), log-likelihood and classification accuracy. |
| `AlgorithmFMST_MC.cpp` | C++ (RcppArmadillo) implementation of the ECME algorithm and the empirical information matrix. |
| `example_FMMSTC.R` | Short example: simulates censored data from a two-component FM-MST and fits the model. |

## Requirements

R (≥ 4.0) with the packages `Rcpp`, `RcppArmadillo`, `MomTrunc`, `relliptical` and `mvtnorm`, and a C++ compiler (Rtools on Windows, Xcode command line tools on macOS).

```r
install.packages(c("Rcpp", "RcppArmadillo", "MomTrunc", "relliptical", "mvtnorm"))
```

## Usage

```r
setwd("path/to/FM-MSTC/R")
source("FMST_utils.R")
Rcpp::sourceCpp("AlgorithmFMST_MC.cpp")

set.seed(123)
dat <- rMMSTC(n = 500, pii = c(0.6, 0.4),
              mu     = list(c(-2, 1), c(5, -3)),
              Sigma  = list(matrix(c(1, 0.3, 0.3, 1), 2), matrix(c(2, -0.5, -0.5, 1.5), 2)),
              lambda = list(c(3, 2), c(2.5, 4)),
              nu     = c(5, 3),
              pcens  = 0.10, tcens = "left")

fit <- fit.FMMSTC(y = dat$y, cc = dat$cc, LI = dat$LI, LS = dat$LS,
                  g = 2, nu0 = 5, lambda.init = 3, verbose = TRUE)
fit$SE.table   # estimates and standard errors of (pi, mu, Sigma, lambda, nu)
```

Input format: `y` is an *n × p* matrix; `cc` is an *n × p* indicator matrix (1 = censored/missing); `LI` and `LS` are the lower and upper limits for the censored entries (left censoring: `LI = -Inf`, `LS = limit`; right censoring: `LI = limit`, `LS = Inf`; missing: `LI = -Inf`, `LS = Inf`).

## Authors

Maria Yessenia Alvarez Gil, Aldo William Medina Garay and Víctor Hugo Lachos Dávila.
