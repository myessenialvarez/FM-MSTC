# =============================================================================
# FM-MSTC: finite mixture of multivariate skew-t distributions, censored data
# Centered parameterization: 'mu' is always the component MEAN,
#     Y | Z_ij = 1 ~ ST_p(mu_j + kappa_j Delta_j, Sigma_j, lambda_j, nu_j).
# Needs, in the same folder: FMST_utils.R, AlgorithmFMST_MC.cpp
# =============================================================================
# setwd("path/to/FM-MSTC/R")   # folder with the files of this repository

source("FMST_utils.R")                  # also loads Rcpp, MomTrunc, relliptical, mvtnorm
Rcpp::sourceCpp("AlgorithmFMST_MC.cpp")

# 2 components, p = 2, 10% left censoring. mu = MEANS of the components.
set.seed(123)
dat2 <- rMMSTC(n = 500,
               pii    = c(0.6, 0.4),
               mu     = list(c(-2, 1), c(5, -3)),
               Sigma  = list(matrix(c(1, 0.3, 0.3, 1), 2), matrix(c(2, -0.5, -0.5, 1.5), 2)),
               lambda = list(c(3, 2), c(2.5, 4)),
               nu     = c(5, 3),
               pcens  = 0.10, tcens = "left")        # param = "mean" is the default

fit2 <- fit.FMMSTC(y = dat2$y, cc = dat2$cc, LI = dat2$LI, LS = dat2$LS,
                   g = 2, nu0 = 5, lambda.init = 3,
                   error = 1e-5, iter.max = 700, verbose = TRUE)
fit2                    # mu_mean = component means; location = mu + kappa*Delta
fit2$mu                 # means (parameter of the model)
fit2$location           # ST locations (reference)
fit2$SE.table           # standard errors: pii, mu (mean), Sigma, lambda, nu
table(estimated = fit2$group, true = dat2$cluster)
