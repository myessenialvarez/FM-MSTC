# =============================================================================
#  FM-MSTC: finite mixtures of multivariate skew-t distributions with censored
#  data. R functions (the EM algorithm runs in C++, AlgorithmFMST_MC.cpp).
#
#  Usage:
#     source("FMST_utils.R")
#     Rcpp::sourceCpp("AlgorithmFMST_MC.cpp")
#
#  PARAMETERIZATION (centered, as in the article)
#  ----------------------------------------------
#  Component j:  Y | Z_ij = 1 ~ ST_p(mu_j + kappa_j Delta_j, Sigma_j, lambda_j, nu_j)
#     mu_j     : MEAN vector, E[Y | Z_ij = 1]
#     xi_j     : ST location vector, xi_j = mu_j + kappa_j Delta_j ('location')
#     Sigma_j  : dispersion matrix
#     Delta_j  = Sigma_j^{1/2} lambda_j / sqrt(1 + lambda_j' lambda_j)
#     kappa_j  = -sqrt(nu_j/pi) Gamma((nu_j-1)/2) / Gamma(nu_j/2)   (< 0)
#
#  Every 'mu' given or returned by these functions is the component mean:
#     - rMMST(), rMMSTC():  'mu' = mean (param = "mean" by default)
#     - init_FMST():        $mu = mean, $location = xi
#     - fit.FMMSTC():       $mu = mean, $location = xi
#     - $SE.table / $Cov:   standard errors of (pii, mu_j, vech Sigma_j,
#                           lambda_j, nu_j), from the empirical information
#                           matrix of the centered model.
#  The EM and the information matrix are computed in the location
#  parameterization; since the map xi_j = mu_j + kappa(nu_j) Delta_j is one-to-one,
#  the ML estimates coincide and Cov^C = A Cov^L A', A = d theta_C / d theta_L
#  (exact). Location-parameterization results: $SE.table.location, $Cov.location.
#
#  Main functions: rMMSTC(), fit.FMMSTC(), select.FMMSTC(), SE.FMMSTC.at(),
#  loglik.FMMSTC(), class.accuracy().
# =============================================================================

suppressPackageStartupMessages({
  library(Rcpp)
  library(RcppArmadillo)
  library(MomTrunc)
  library(relliptical)
  library(mvtnorm)
})

# -----------------------------------------------------------------------------
# Basic helpers
# -----------------------------------------------------------------------------
sqrtm_sym <- function(A){
  e <- eigen((A + t(A))/2, symmetric = TRUE)
  e$vectors %*% diag(sqrt(pmax(e$values, 0)), nrow(A)) %*% t(e$vectors)
}

kappaST <- function(nu){
  if (any(nu <= 1)) stop("nu must be > 1 for the mean to exist.")
  -sqrt(nu/pi) * exp(lgamma((nu - 1)/2) - lgamma(nu/2))
}

DeltaST <- function(Sigma, lambda){
  as.vector(sqrtm_sym(Sigma) %*% lambda) / sqrt(1 + sum(lambda^2))
}

# location -> mean
loc2mean <- function(mu, Sigma, lambda, nu){
  as.vector(mu) - kappaST(nu) * DeltaST(Sigma, lambda)
}

# mean -> location
mean2loc <- function(mean, Sigma, lambda, nu){
  as.vector(mean) + kappaST(nu) * DeltaST(Sigma, lambda)
}

# Converts the output of estMvSkew(..., distr="st") with intercept-only design
# (x = kronecker(rep(1,n), diag(p))) into location parameterization.
stcr2loc <- function(fitST){
  beta <- as.vector(fitST$beta)
  list(mean   = beta,
       mu     = mean2loc(beta, fitST$Sigma, as.vector(fitST$lambda), fitST$nu),
       Sigma  = fitST$Sigma,
       lambda = as.vector(fitST$lambda),
       nu     = fitST$nu)
}

# Mean vector and covariance matrix of ST_p(mu, Sigma, lambda, nu)  (nu > 2)
momentsST <- function(mu, Sigma, lambda, nu){
  k <- kappaST(nu); D <- DeltaST(Sigma, lambda)
  list(mean = as.vector(mu) - k*D,
       var  = nu/(nu - 2)*Sigma - k^2*D %*% t(D))
}

# -----------------------------------------------------------------------------
# Random generation
# -----------------------------------------------------------------------------
# One ST_p(mu, Sigma, lambda, nu) sample of size n (location parameterization)
rMST <- function(n, mu, Sigma, lambda, nu){
  p <- length(mu)
  D <- DeltaST(Sigma, lambda)
  G <- Sigma - D %*% t(D)
  u <- rgamma(n, nu/2, nu/2)
  t0 <- abs(rnorm(n))/sqrt(u)
  W <- mvtnorm::rmvnorm(n, sigma = (G + t(G))/2)/sqrt(u)
  matrix(mu, n, p, byrow = TRUE) + outer(t0, D) + W
}

# Finite mixture of ST. mu, Sigma, lambda: lists (one element per component)
# param = "mean" (default: mu = component means) or "location": how 'mu' is given.
rMMST <- function(n, pii, mu, Sigma, lambda, nu, param = c("mean", "location")){
  param <- match.arg(param)
  g <- length(pii)
  if (length(nu) == 1) nu <- rep(nu, g)
  if (param == "mean") mu <- lapply(1:g, function(j) mean2loc(mu[[j]], Sigma[[j]], lambda[[j]], nu[j]))
  cl <- sample(1:g, n, replace = TRUE, prob = pii)
  p <- length(mu[[1]])
  y <- matrix(0, n, p)
  for (j in 1:g){
    id <- which(cl == j)
    if (length(id) > 0) y[id, ] <- rMST(length(id), mu[[j]], Sigma[[j]], lambda[[j]], nu[j])
  }
  list(y = y, cluster = cl)
}

# Mixture + censoring (same censoring scheme as rcskew: a global quantile)
#  tcens = "left" or "right"; pcens = proportion of censored cells
rMMSTC <- function(n, pii, mu, Sigma, lambda, nu, pcens = 0.1, tcens = c("left", "right"),
                   param = c("mean", "location")){
  tcens <- match.arg(tcens); param <- match.arg(param)
  sim <- rMMST(n, pii, mu, Sigma, lambda, nu, param)
  yt <- sim$y; p <- ncol(yt)
  ycomp <- yt
  if (pcens == 0){
    return(list(y = yt, cc = matrix(0, n, p), LI = yt, LS = yt, cluster = sim$cluster, ycomplete = ycomp))
  }
  if (tcens == "left"){
    cutoff <- quantile(yt, pcens)
    cc <- (yt <= cutoff) + 0
    yt[cc == 1] <- cutoff
    LI <- LS <- yt
    LI[cc == 1] <- -Inf
  } else {
    cutoff <- quantile(yt, 1 - pcens)
    cc <- (yt >= cutoff) + 0
    yt[cc == 1] <- cutoff
    LI <- LS <- yt
    LS[cc == 1] <- Inf
  }
  list(y = yt, cc = cc, LI = LI, LS = LS, cluster = sim$cluster, ycomplete = ycomp, cutoff = cutoff)
}

# -----------------------------------------------------------------------------
# Initial values (k-means + moments). $mu = MEAN, $location = ST location
# -----------------------------------------------------------------------------
skew_cols <- function(X){
  n <- nrow(X)
  apply(X, 2, function(x){
    m <- mean(x); s <- sqrt(sum((x - m)^2)/(n - 1))
    if (!is.finite(s) || s < 1e-10) return(0)          # constant column (e.g. all censored)
    (n^2*mean((x - m)^3))/((n - 1)*(n - 2)*s^3)
  })
}

#  lambda.init : NULL -> lambda_kj = truncated sample skewness (previous rule)
#                number -> lambda_kj = lambda.init * sign(skewness of column j in group k)
#  lambda.sign : "component" (skewness within each initial group) or "global"
init_FMST <- function(y, g, nu0 = 10, lambda.max = 5, kmeans.nstart = 10, cluster = NULL,
                      cc = NULL, lambda.scale = 1, lambda.init = NULL,
                      lambda.sign = c("component", "global")){
  lambda.sign <- match.arg(lambda.sign)
  n <- nrow(y); p <- ncol(y)
  y1 <- y
  for (j in 1:p) y1[is.na(y1[, j]), j] <- median(y1[, j], na.rm = TRUE)
  if (is.null(cluster)){
    if (g == 1){
      cluster <- rep(1, n)
    } else {
      # k-means on the COMPLETE rows (censored rows pile up at the limits and
      # can form an artificial group); censored rows go to the nearest center
      comp <- if (is.null(cc)) rep(TRUE, n) else rowSums(cc) == 0
      if (sum(comp) < 5*g*(p + 1)) comp <- rep(TRUE, n)
      km <- kmeans(y1[comp, , drop = FALSE], g, iter.max = 100, nstart = kmeans.nstart)
      cluster <- integer(n)
      cluster[comp] <- km$cluster
      if (any(!comp)){
        d <- sapply(1:g, function(k) colSums((t(y1[!comp, , drop = FALSE]) - km$centers[k, ])^2))
        cluster[!comp] <- apply(matrix(d, ncol = g), 1, which.min)
      }
    }
  }
  if (length(nu0) == 1) nu0 <- rep(nu0, g)
  completo <- if (is.null(cc)) rep(TRUE, n) else rowSums(as.matrix(cc)) == 0
  sgn <- function(x) ifelse(is.finite(x) & x < 0, -1, 1)          # sign(0) -> +1
  sk_rows <- function(id){                                           # skewness on complete rows
    idc <- id & completo
    skew_cols(y1[if (sum(idc) >= 5*(p + 1)) idc else id, , drop = FALSE])
  }
  sk_global <- if (lambda.sign == "global") sk_rows(rep(TRUE, n)) else NULL
  mu <- location <- Sigma <- lambda <- list(); pii <- numeric(g)
  for (k in 1:g){
    yk <- y1[cluster == k, , drop = FALSE]
    if (nrow(yk) <= p + 1) stop("Initial cluster ", k, " is too small. Change g or the initial values.")
    m  <- colMeans(yk)
    S  <- cov(yk)
    # regularization: a column can be constant within a group (e.g. all its
    # values censored at the same limit) -> singular S. Floor each variance at
    # 5% of the overall variance of the column and keep S positive definite.
    vfloor <- 0.05*apply(y1, 2, var)
    dS <- diag(S); dS[!is.finite(dS)] <- 0
    if (any(dS < vfloor)) S <- S + diag(pmax(vfloor - dS, 0), p)
    ev <- eigen(S, symmetric = TRUE, only.values = TRUE)$values
    if (min(ev) < 1e-6*max(ev)) S <- S + diag(1e-6*max(ev) - min(ev) + 1e-10, p)
    if (is.null(lambda.init)){
      sk  <- skew_cols(yk)
      lam <- lambda.scale*pmax(pmin(sk, lambda.max), -lambda.max)
    } else {
      sk  <- if (lambda.sign == "component") sk_rows(cluster == k) else sk_global
      lam <- lambda.scale*lambda.init*sgn(sk)
    }
    # crude scale correction for the t tails (Var ~ nu/(nu-2) Sigma)
    Sig <- S*(nu0[k] - 2)/nu0[k]
    Sig <- (Sig + t(Sig))/2
    mu[[k]]     <- as.vector(m)                    # mu = (sample) MEAN
    location[[k]] <- mean2loc(m, Sig, lam, nu0[k]) # ST location = mean + kappa*Delta
    Sigma[[k]]  <- Sig
    lambda[[k]] <- lam
    pii[k]      <- nrow(yk)/n
  }
  list(pii = pii, mu = mu, location = location, Sigma = Sigma, lambda = lambda, nu = nu0, cluster = cluster)
}

# -----------------------------------------------------------------------------
# Main fitting function
# -----------------------------------------------------------------------------
#  y       : n x p matrix (censored cells may hold the censoring limit or NA)
#  cc      : n x p censoring indicator (1 = censored / missing)
#  LI, LS  : n x p lower / upper limits (only used where cc = 1).
#            left censoring: LI = -Inf, LS = limit; right: LI = limit, LS = Inf;
#            missing: LI = -Inf, LS = Inf; interval: LI = a, LS = b.
#  g       : number of components
#  init    : optional list(pii, mu, Sigma, lambda, nu) (lists per component)
#  init.param: "mean" (default) or "location" -> how init$mu is given
#  nu.type : "individual" (nu_j), "common" (one nu) or "fixed" (keep init nu)
#  uni.Gamma: common Gamma_j = Gamma for all components
#  moments : "exact" -> analytic truncated moments (MomTrunc::meanvarTMD /
#            onlymeanTMD), much faster; falls back to Monte Carlo if they fail.
#            "MC" -> Monte Carlo, as in AlgorithmSkew_MC.cpp (MCmeanvarTMD /
#            relliptical::mvtelliptical)
#  nMC     : Monte Carlo size (only used with moments = "MC" or in a fallback)
#  nu.tol  : tolerance of the 1-D search for nu (larger = fewer evaluations)
#  stop.rule: "aitken" (default): stop when the Aitken-extrapolated log-likelihood
#            is within 'error' (absolute) of the current one; "relative":
#            |l_k / l_{k-1} - 1| < error (previous behaviour)
#  native1d: TRUE computes rows with ONE censored coordinate in C++ (fast)
#  n.restart: if the EM fails (empty component, singular matrix), it is
#            restarted up to n.restart times from new initial values
# -----------------------------------------------------------------------------
fit.FMMSTC <- function(y, cc = NULL, LI = NULL, LS = NULL, g = 2, init = NULL,
                       init.param = c("mean", "location"), nu0 = 10,
                       nu.type = c("individual", "common", "fixed"), uni.Gamma = FALSE,
                       error = 1e-4, iter.max = 1000, iter.min = 5, nMC = 1e4,
                       nu.lower = 2, nu.upper = 100, calc.SE = TRUE, verbose = TRUE,
                       kmeans.nstart = 10, lambda.max = 5,
                       moments = c("exact", "MC"), nu.tol = 0.05,
                       stop.rule = c("aitken_rel", "aitken", "aitken_old", "relative"), nconsec = 3,
                       native1d = TRUE, n.restart = 3,
                       penalize = TRUE, pen.c1 = 0.875913, pen.c2 = 0.856250, nu.window = 3,
                       lambda.init = NULL, lambda.sign = c("component", "global"),
                       se.nu = TRUE, se.center = TRUE, hnu = 1e-3, nu.method = c("quad", "fd")){
  nu.method <- match.arg(nu.method)
  # nu.method = "quad" -> score of nu with E[log U | .] by numerical integration
  # se.nu = TRUE adds the degrees of freedom to the information matrix
  #            (score of nu by a central difference of the observed log-density);
  #            se.center = TRUE uses Meilijson's formula with the -(1/n) S S' term.
  init.param <- match.arg(init.param); nu.type <- match.arg(nu.type)
  lambda.sign <- match.arg(lambda.sign)
  moments <- match.arg(moments); stop.rule <- match.arg(stop.rule)
  y <- as.matrix(y); dimnames(y) <- NULL
  n <- nrow(y); p <- ncol(y)
  if (is.null(cc)) cc <- matrix(0, n, p)
  cc <- as.matrix(cc) + 0
  if (is.null(LI)) LI <- y
  if (is.null(LS)) LS <- y
  LI <- as.matrix(LI); LS <- as.matrix(LS)
  if (any(dim(cc) != c(n, p)) || any(dim(LI) != c(n, p)) || any(dim(LS) != c(n, p)))
    stop("y, cc, LI and LS must be n x p matrices.")
  if (any(is.na(y[cc == 0]))) stop("NA found in an uncensored cell: set cc = 1, LI = -Inf, LS = Inf for missing values.")
  if (any(is.na(LI[cc == 1])) || any(is.na(LS[cc == 1]))) stop("NA in LI/LS for censored cells.")
  if (any(LI[cc == 1] >= LS[cc == 1])) stop("LI must be < LS for censored cells.")
  if (g < 1) stop("g must be >= 1.")

  # censored cells: put a finite value in y (only used by the initial values)
  yw <- y
  idc <- which(cc == 1)
  if (length(idc) > 0){
    v <- ifelse(is.finite(LS[idc]), LS[idc], ifelse(is.finite(LI[idc]), LI[idc], NA))
    yw[idc] <- v
  }
  LIw <- LI; LSw <- LS
  LIw[cc == 0] <- 0; LSw[cc == 0] <- 0   # not used for observed cells
  yC <- yw; yC[is.na(yC)] <- 0           # NA cells are censored -> not used in C++

  # ---------------- initial values
  if (is.null(init)){
    init <- init_FMST(yw, g, nu0 = nu0, lambda.max = lambda.max, kmeans.nstart = kmeans.nstart, cc = cc,
                      lambda.init = lambda.init, lambda.sign = lambda.sign)
    init.param <- "mean"
  } else {
    if (length(init$nu) == 1) init$nu <- rep(init$nu, g)
  }
  if (nu.type == "common") init$nu <- rep(mean(init$nu), g)
  # init$mu = MEAN (centered); init$location = ST location used by the C++ code
  if (init.param == "mean"){
    init$location <- lapply(1:g, function(k) mean2loc(init$mu[[k]], init$Sigma[[k]], init$lambda[[k]], init$nu[k]))
  } else {
    init$location <- lapply(init$mu, as.vector)
    init$mu <- lapply(1:g, function(k) loc2mean(init$location[[k]], init$Sigma[[k]], init$lambda[[k]], init$nu[k]))
  }
  # reference means of the first initial values (used to give each nu to the
  # right group when the EM is restarted)
  ref.mean <- init$mu
  ref.nu   <- init$nu

  run_em <- function(ini){
    pii0 <- ini$pii/sum(ini$pii)
    mu0  <- matrix(unlist(lapply(ini$location, as.vector)), p, g)   # C++ works with the location
    lam0 <- matrix(unlist(lapply(ini$lambda, as.vector)), p, g)
    Sig0 <- array(unlist(ini$Sigma), dim = c(p, p, g))
    EM_FMST(yC, cc, LIw, LSw, pii0, mu0, Sig0, lam0, as.numeric(ini$nu),
            nutype = nu.type, uniGamma = uni.Gamma, maxiter = iter.max, error = error,
            miniter = iter.min, nMC = as.integer(nMC), nu_lower = nu.lower,
            nu_upper = nu.upper, calcSE = calc.SE, verbose = verbose,
            exact = (moments == "exact"), nu_tol = nu.tol,
            native1d = native1d, stoprule = stop.rule, nconsec = as.integer(nconsec),
            penalize = penalize, pen_c1 = pen.c1, pen_c2 = pen.c2, nu_window = nu.window,
            se_nu = se.nu, se_center = se.center, hnu = hnu, nu_method = nu.method)
  }
  # new initial values for restart r: more k-means starts, smaller initial
  # skewness, and nu assigned to the group closest to the original components
  new_init <- function(r){
    ini <- init_FMST(yw, g, nu0 = mean(ref.nu), lambda.max = lambda.max,
                     kmeans.nstart = 10*(r + 1), cc = if (r %% 2 == 1) cc else NULL,
                     lambda.scale = 1/(r + 1), lambda.init = lambda.init, lambda.sign = lambda.sign)
    if (g > 1 && length(unique(ref.nu)) > 1){
      gm <- lapply(1:g, function(k) colMeans(yw[ini$cluster == k, , drop = FALSE]))
      best <- NULL; dbest <- Inf
      for (pm in perms(1:g)){
        d <- sum(sapply(1:g, function(k) sum((gm[[k]] - ref.mean[[pm[k]]])^2)))
        if (d < dbest){ dbest <- d; best <- pm }
      }
      ini <- init_FMST(yw, g, nu0 = ref.nu[best], lambda.max = lambda.max, cluster = ini$cluster,
                       cc = cc, lambda.scale = 1/(r + 1), lambda.init = lambda.init,
                       lambda.sign = lambda.sign)
    }
    ini
  }

  t0 <- Sys.time()
  out <- NULL; restarts <- 0; errs <- character(0)
  for (r in 0:n.restart){
    ini <- if (r == 0) init else tryCatch(new_init(r), error = function(e) NULL)
    if (is.null(ini)) next
    out <- tryCatch(run_em(ini), error = function(e){ errs <<- c(errs, conditionMessage(e)); NULL })
    if (!is.null(out)) break
    restarts <- restarts + 1
    if (verbose) message("EM failed (", tail(errs, 1), "); restart ", restarts, " of ", n.restart)
  }
  if (is.null(out)) stop(paste0("EM failed after ", n.restart, " restarts. Last error: ", tail(errs, 1)))
  time <- Sys.time() - t0

  # ---------------- organize output
  g <- length(out$pii)
  mu <- location <- Sigma <- lambda <- Delta <- Gamma <- list()
  for (k in 1:g){
    location[[k]] <- as.vector(out$mu[, k])        # ST location (C++ 'mu')
    mu[[k]]     <- as.vector(out$mean[, k])        # mu = MEAN = location - kappa*Delta
    Sigma[[k]]  <- out$Sigma[, , k]
    lambda[[k]] <- as.vector(out$lambda[, k])
    Delta[[k]]  <- as.vector(out$Delta[, k])
    Gamma[[k]]  <- out$Gamma[, , k]
  }
  res <- list(mu = mu, location = location, mean = mu, Sigma = Sigma, lambda = lambda, nu = as.vector(out$nu),
              pii = as.vector(out$pii), Delta = Delta, Gamma = Gamma, kappa = as.vector(out$kappa),
              Z = out$Z, group = apply(out$Z, 1, which.max), yest = out$yest,
              loglik = out$loglik, loglik.trace = as.vector(out$loglik_trace),
              aic = out$AIC, bic = out$BIC, edc = out$EDC, npar = out$npar,
              iter = out$iter, converged = isTRUE(as.logical(out$converged)),
              loglik.pen = out$loglik_pen,
              delta = sapply(1:g, function(k){ l <- as.vector(out$lambda[, k]); sqrt(sum(l^2)/(1 + sum(l^2))) }),
              time = time, nu.type = nu.type, uni.Gamma = uni.Gamma,
              moments = moments, stop.rule = stop.rule, restarts = restarts, errors = errs,
              n.fallback = out$n_fallback, n.nativefail = out$n_nativefail, n.gammafix = out$n_gammafix,
              n = n, p = p, g = g)

  if (calc.SE && length(out$SE) > 0){
    nnu <- if (is.null(out$SE_nnu)) 0 else out$SE_nnu
    nm <- SE_names(p, g, nnu)
    CovL <- out$Cov
    dimnames(CovL) <- list(nm, nm)
    vecpar <- function(m) c(if (g > 1) res$pii[-g] else NULL,
             unlist(lapply(1:g, function(k) c(m[[k]], Sigma[[k]][upper.tri(Sigma[[k]], diag = TRUE)], lambda[[k]]))),
             if (nnu == g) res$nu else if (nnu == 1) res$nu[1] else NULL)
    # location parameterization (what the C++ code returns), kept for reference
    res$Cov.location      <- CovL
    res$SE.table.location <- data.frame(Estimate = vecpar(location), SE = as.vector(out$SE), row.names = nm)
    # CENTERED parameterization (mu = mean), Cov^C = A Cov^L A'
    cen <- Cov_loc2cen(p, g, location, Sigma, lambda, res$nu, CovL)
    res$Cov      <- cen$Cov
    res$SE.table <- data.frame(Estimate = vecpar(mu), SE = sqrt(pmax(diag(cen$Cov), 0)), row.names = nm)
    res$nu.in.Cov <- cen$nu.included      # FALSE: nu treated as known in the SE of mu
    res$se.pii <- if (g > 1){ Vp <- cen$Cov[1:(g - 1), 1:(g - 1), drop = FALSE]
                              c(sqrt(diag(Vp)), sqrt(sum(Vp))) } else 0
    res$SE.mean <- res$SE.table[grep("^mu[0-9]+_", nm), , drop = FALSE]   # (alias, same as the mu rows)
  }
  class(res) <- "FMMSTC"
  res
}

# names of the parameter vector used in the information matrix
# (nnu = number of nu entries at the end: g, 1 or 0)
SE_names <- function(p, g, nnu = 0){
  nm <- if (g > 1) paste0("pii_", 1:(g - 1)) else character(0)
  for (k in 1:g){
    ij <- which(upper.tri(diag(p), diag = TRUE), arr.ind = TRUE)
    nm <- c(nm, paste0("mu", k, "_", 1:p),
            paste0("sigma", k, "_", ij[, 1], ij[, 2]),
            paste0("lambda", k, "_", 1:p))
  }
  if (nnu == g && g > 1) nm <- c(nm, paste0("nu_", 1:g))
  else if (nnu >= 1)     nm <- c(nm, if (g == 1) "nu_1" else "nu")
  nm
}

# -----------------------------------------------------------------------------
# covariance matrix in the CENTERED parameterization.
#   Input : Cov = inverse empirical information in the LOCATION parameterization
#           theta_L = (pii, xi_k, vech Sigma_k, lambda_k, [nu]) with dimnames
#           given by SE_names(); location, Sigma, lambda: lists; nu: vector.
#   Output: Cov^C = A Cov A' for theta_C = (pii, mu_k, vech Sigma_k, lambda_k, [nu]),
#           mu_k = xi_k - kappa(nu_k) Delta_k  (the component mean).
#   A = d theta_C / d theta_L is the identity except for the rows of mu_k.
#   This equals the inverse of the empirical information matrix built with the
#   scores of the centered model (s_i^C = J' s_i^L, J = A^{-1}).
#   nu_k enters when Cov has a row for it ("nu_k" for nu.type = "individual",
#   "nu" for "common", "nu_1" if g = 1); otherwise nu_k is treated as known.
# -----------------------------------------------------------------------------
Cov_loc2cen <- function(p, g, location, Sigma, lambda, nu, Cov, h = 1e-6){
  ns <- p*(p + 1)/2; nq <- 2*p + ns
  nmC <- rownames(Cov); d <- nrow(Cov)
  A <- diag(d)
  nu.included <- logical(g)
  for (k in 1:g){
    pos <- (g - 1) + (k - 1)*nq + (1:nq)
    pnu <- NA
    if (!is.null(nmC)){
      cand <- c(if (g == 1) "nu_1" else paste0("nu_", k), "nu")
      pnu  <- match(cand, nmC); pnu <- pnu[!is.na(pnu)][1]
    }
    with.nu <- !is.na(pnu)
    nu.included[k] <- with.nu
    th <- c(location[[k]], Sigma[[k]][upper.tri(Sigma[[k]], diag = TRUE)], lambda[[k]],
            if (with.nu) nu[k] else NULL)
    fmean <- function(t){
      S <- matrix(0, p, p); S[upper.tri(S, diag = TRUE)] <- t[p + 1:ns]
      S <- S + t(S) - diag(diag(S), p)
      loc2mean(t[1:p], S, t[p + ns + 1:p], if (with.nu) t[nq + 1] else nu[k])
    }
    J <- sapply(seq_along(th), function(i){
      e <- rep(0, length(th)); e[i] <- h*max(1, abs(th[i]))
      (fmean(th + e) - fmean(th - e))/(2*e[i]) })
    J <- matrix(J, p, length(th))
    A[pos[1:p], pos] <- J[, 1:nq, drop = FALSE]
    if (with.nu) A[pos[1:p], pnu] <- J[, nq + 1]
  }
  CovC <- A %*% Cov %*% t(A)
  CovC <- (CovC + t(CovC))/2
  dimnames(CovC) <- dimnames(Cov)
  list(Cov = CovC, A = A, nu.included = nu.included)
}

print.FMMSTC <- function(x, digits = 4, ...){
  cat("-------------------------------------------------------------\n")
  cat(" Finite mixture of multivariate skew-t (censored data)\n")
  cat(" Centered parameterization: mu = component mean\n")
  cat("-------------------------------------------------------------\n")
  cat("Components =", x$g, " | n =", x$n, " p =", x$p, " | nu.type =", x$nu.type, "\n")
  cat("Iterations =", x$iter, " | time =", format(x$time), "\n\n")
  for (k in 1:x$g){
    cat("== Component", k, "  (pii =", round(x$pii[k], digits), ", nu =", round(x$nu[k], 3), ")\n")
    tab <- rbind(mu_mean = x$mu[[k]], location = x$location[[k]], lambda = x$lambda[[k]])
    colnames(tab) <- paste0("Y", 1:x$p)
    print(round(tab, digits))
    cat("Sigma:\n"); print(round(x$Sigma[[k]], digits)); cat("\n")
  }
  crit <- round(c(loglik = x$loglik, AIC = x$aic, BIC = x$bic, EDC = x$edc), 3)
  print(crit)
  invisible(x)
}

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
# Log-likelihood of a fitted model (or any parameters) on (possibly new) data
loglik.FMMSTC <- function(fit, y, cc = NULL, LI = NULL, LS = NULL){
  y <- as.matrix(y); n <- nrow(y); p <- ncol(y)
  if (is.null(cc)) cc <- matrix(0, n, p)
  if (is.null(LI)) LI <- y
  if (is.null(LS)) LS <- y
  y[is.na(y)] <- 0; LI[cc == 0] <- 0; LS[cc == 0] <- 0
  # fit$mu is the MEAN; the C++ code needs the location
  g <- length(fit$pii)
  loc <- if (!is.null(fit$location)) fit$location else
    lapply(1:g, function(k) mean2loc(fit$mu[[k]], fit$Sigma[[k]], fit$lambda[[k]], fit$nu[k]))
  FMST_loglik(y, cc, LI, LS, fit$pii, matrix(unlist(loc), p),
              array(unlist(fit$Sigma), c(p, p, length(fit$pii))),
              matrix(unlist(fit$lambda), p), fit$nu)
}

# Fit g = 1..G and compare information criteria
select.FMMSTC <- function(y, cc, LI, LS, G = 1:3, ...){
  fits <- lapply(G, function(g){
    f <- try(fit.FMMSTC(y, cc, LI, LS, g = g, ...), silent = TRUE)
    if (inherits(f, "try-error")) { message("g = ", g, " failed: ", f); NULL } else f
  })
  tab <- do.call(rbind, lapply(seq_along(G), function(i){
    f <- fits[[i]]
    if (is.null(f)) return(data.frame(g = G[i], loglik = NA, AIC = NA, BIC = NA, EDC = NA))
    data.frame(g = G[i], loglik = f$loglik, AIC = f$aic, BIC = f$bic, EDC = f$edc)
  }))
  list(table = tab, fits = fits, best.BIC = G[which.min(tab$BIC)])
}

# Agreement between estimated and true labels (best permutation, small g)
perms <- function(v){ if (length(v) <= 1) return(list(v)); out <- list()
  for (i in seq_along(v)) for (r in perms(v[-i])) out[[length(out) + 1]] <- c(v[i], r); out }
class.accuracy <- function(est, true){
  g <- max(c(est, true)); best <- 0
  for (pm in perms(1:g)) best <- max(best, mean(pm[est] == true))
  best
}


# -----------------------------------------------------------------------------
# standard errors at GIVEN parameter values (no EM)
#   pii: g vector; mu, Sigma, lambda: lists of length g; nu: g vector
#   mu = MEAN (param = "mean", default) or ST location (param = "location");
#   the SE table and Cov are returned in the CENTERED parameterization.
#   Returns the SE table (same names as fit.FMMSTC), Cov and the log-likelihood.
# -----------------------------------------------------------------------------
SE.FMMSTC.at <- function(y, cc = NULL, LI = NULL, LS = NULL, pii, mu, Sigma, lambda, nu,
                         nu.type = c("individual", "common", "fixed"), se.nu = TRUE,
                         center = TRUE, nMC = 1e4, moments = c("exact", "MC"),
                         native1d = TRUE, hnu = 1e-3, nu.method = c("quad", "fd"),
                         param = c("mean", "location")){
  # nu.method = "quad" (score of nu with E[log U | .] by numerical integration,
  #            as written in the article) or "fd" (derivative of log f)
  nu.type <- match.arg(nu.type); moments <- match.arg(moments); nu.method <- match.arg(nu.method)
  y <- as.matrix(y); dimnames(y) <- NULL
  n <- nrow(y); p <- ncol(y); g <- length(pii)
  param <- match.arg(param)
  if (length(nu) == 1) nu <- rep(nu, g)
  if (param == "mean"){
    location <- lapply(1:g, function(k) mean2loc(mu[[k]], Sigma[[k]], lambda[[k]], nu[k]))
  } else {
    location <- lapply(mu, as.vector)
    mu <- lapply(1:g, function(k) loc2mean(location[[k]], Sigma[[k]], lambda[[k]], nu[k]))
  }
  if (is.null(cc)) cc <- matrix(0, n, p)
  cc <- as.matrix(cc) + 0
  if (is.null(LI)) LI <- y
  if (is.null(LS)) LS <- y
  LI <- as.matrix(LI); LS <- as.matrix(LS)
  yw <- y
  idc <- which(cc == 1)
  if (length(idc) > 0){
    v <- ifelse(is.finite(LS[idc]), LS[idc], ifelse(is.finite(LI[idc]), LI[idc], NA))
    yw[idc] <- v
  }
  LIw <- LI; LSw <- LS
  LIw[cc == 0] <- 0; LSw[cc == 0] <- 0
  yC <- yw; yC[is.na(yC)] <- 0
  out <- FMST_SE(yC, cc, LIw, LSw, as.numeric(pii),
                 matrix(unlist(lapply(location, as.vector)), p, g),
                 array(unlist(Sigma), dim = c(p, p, g)),
                 matrix(unlist(lapply(lambda, as.vector)), p, g), as.numeric(nu),
                 nutype = nu.type, se_nu = se.nu, center = center, nMC = as.integer(nMC),
                 exact = (moments == "exact"), native1d = native1d, hnu = hnu,
                 nu_method = nu.method)
  nm  <- SE_names(p, g, out$nnu)
  vecpar <- function(m) c(if (g > 1) pii[-g] else NULL,
           unlist(lapply(1:g, function(k) c(m[[k]], Sigma[[k]][upper.tri(Sigma[[k]], diag = TRUE)], lambda[[k]]))),
           if (out$nnu == g) nu else if (out$nnu == 1) nu[1] else NULL)
  CovL <- out$Cov; dimnames(CovL) <- list(nm, nm)
  cen  <- Cov_loc2cen(p, g, location, Sigma, lambda, nu, CovL)
  Cov  <- cen$Cov
  # SE of pii_g = 1 - sum(pii_1..g-1)
  se_pii <- if (g > 1){ Vp <- Cov[1:(g - 1), 1:(g - 1), drop = FALSE]; c(sqrt(diag(Vp)), sqrt(sum(Vp))) } else 0
  list(SE.table = data.frame(Estimate = vecpar(mu), SE = sqrt(pmax(diag(Cov), 0)), row.names = nm),
       SE.table.location = data.frame(Estimate = vecpar(location), SE = as.vector(out$SE), row.names = nm),
       se.pii = se_pii, Cov = Cov, Cov.location = CovL, nu.in.Cov = cen$nu.included,
       loglik = out$loglik, score.sum = as.vector(out$score_sum),
       nbad = out$nbad, nu.nfallback = out$nu_nfallback, nu.maxdiff = out$nu_maxdiff,
       nu.EUmaxreldiff = out$nu_EUmaxreldiff)
}
