// =============================================================================
//  FM-MSTC: finite mixtures of multivariate skew-t distributions with censored
//  data -- ECME algorithm and empirical information matrix (C++ / RcppArmadillo)
//
//  Load from R with:   Rcpp::sourceCpp("AlgorithmFMST_MC.cpp")
//  (normally called through fit.FMMSTC() in FMST_utils.R)
//
//  INTERNAL PARAMETERIZATION
//  Inside the algorithm each component j is parameterized by its LOCATION
//  vector xi_j (non-centered):
//
//      Y | Z_j = 1  ~  ST_p(xi_j, Sigma_j, lambda_j, nu_j)
//      Y = xi_j + Delta_j * T0 + Gamma_j^{1/2} W / sqrt(U),
//      T0 | U ~ HN(0, 1/U),  U ~ Gamma(nu/2, nu/2)
//
//  The mean of component j is  mu_j = E[Y | Z_j=1] = xi_j - kappa_j * Delta_j,
//  kappa_j = -sqrt(nu_j/pi) * Gamma((nu_j-1)/2) / Gamma(nu_j/2)  (< 0).
//  Using the location inside the EM avoids that it changes when nu is updated.
//  FMST_utils.R maps the results to the CENTERED parameterization of the article
//  (mu_j = component mean), including the standard errors.
//
//  Main features
//   - Partially / fully censored observations (left, right or interval),
//     truncated moments via MomTrunc / relliptical; one censored coordinate is
//     handled natively (QUADPACK + closed forms).
//   - Penalized CM-step for (Delta_j, Gamma_j) (Azzalini & Arellano-Valle, 2013),
//     which keeps lambda bounded.
//   - nu_j updated by a Brent search on the observed log-likelihood.
//   - Relative Aitken stopping rule (McNicholas et al., 2010).
//   - Empirical information matrix (Meilijson's formula) at the final estimates,
//     including the score of nu_j.
//
//  Exported functions: EM_FMST(), FMST_loglik(), FMST_SE(), FMST_test1d(),
//  FMST_ElogU().
// =============================================================================
#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]
#include <Rmath.h>
#include <R_ext/Applic.h>
#include <vector>

using namespace Rcpp;
using namespace arma;

static double const PI_C = M_PI;
static double const LOG2 = std::log(2.0);
static double const LOGMIN = std::log(DBL_MIN);   // ~ -708

// -----------------------------------------------------------------------------
// Auxiliary
// -----------------------------------------------------------------------------
static arma::mat matrix_rcpp(const arma::vec& x, int p, int q){
  arma::mat zi(p, q, fill::zeros);
  for (int l=0; l<q; l++) zi.col(l) = x.rows((l*p),((l+1)*p-1));
  return zi;
}

static arma::mat sym(const arma::mat& A){ return 0.5*(A + A.t()); }

// Safe inverse of a symmetric matrix: inv_sympd -> inv -> pinv
static arma::mat inv_safe(const arma::mat& A){
  arma::mat As = sym(A), B;
  if (arma::inv_sympd(B, As)) return sym(B);
  if (arma::inv(B, As)) return sym(B);
  return sym(arma::pinv(As));
}

// Safe symmetric square root (negative eigenvalues set to 0)
static arma::mat sqrtm_safe(const arma::mat& A){
  arma::vec ev; arma::mat V;
  if (!arma::eig_sym(ev, V, sym(A))) Rcpp::stop("sqrtm_safe(): eigen decomposition failed");
  ev = arma::clamp(ev, 0.0, arma::datum::inf);
  return sym(V*arma::diagmat(arma::sqrt(ev))*V.t());
}

static double kappa_st(double nu){
  return -std::sqrt(nu/PI_C)*std::exp(R::lgammafn(0.5*(nu-1.0)) - R::lgammafn(0.5*nu));
}

static double logsumexp(const arma::rowvec& a){
  double m = a.max();
  if (!std::isfinite(m)) return m;
  return m + std::log(arma::accu(arma::exp(a - m)));
}

// Converts an R object (vector or matrix) into a k x k matrix
static arma::mat to_mat(SEXP x, int k){
  arma::vec v = as<arma::vec>(x);
  arma::mat M(v.memptr(), k, k);
  return M;
}

// -----------------------------------------------------------------------------
// R functions (MomTrunc / relliptical), looked up in their namespaces
// -----------------------------------------------------------------------------
static Function& f_pmvnormt(){
  static Function f = Environment::namespace_env("MomTrunc")["pmvnormt"];
  return f;
}
static Function& f_MCmeanvarTMD(){
  static Function f = Environment::namespace_env("MomTrunc")["MCmeanvarTMD"];
  return f;
}
static Function& f_mvtelliptical(){
  static Function f = Environment::namespace_env("relliptical")["mvtelliptical"];
  return f;
}

// -----------------------------------------------------------------------------
// Log-densities
// -----------------------------------------------------------------------------
// log t_p(y; mu, Sigma, nu), isigma = Sigma^{-1}
static double ldmvt(const arma::vec& y, const arma::vec& mu, const arma::mat& isigma, double nu){
  int p = isigma.n_rows;
  double ld, sg;
  arma::log_det(ld, sg, isigma);
  double d = as_scalar((y - mu).t()*isigma*(y - mu));
  return R::lgammafn(0.5*(nu+p)) - R::lgammafn(0.5*nu) - 0.5*p*std::log(PI_C*nu) + 0.5*ld
         - 0.5*(nu+p)*std::log1p(d/nu);
}

// log EST_p(y; mu, Sigma, lambda, tau, nu), isigma = Sigma^{-1}
static double ldmvEST(const arma::vec& y, const arma::vec& mu, const arma::mat& isigma,
                      const arma::vec& lambda, double tau, double nu){
  int p = isigma.n_rows;
  double delta = as_scalar((y - mu).t()*isigma*(y - mu));
  double d1 = ldmvt(y, mu, isigma, nu);
  double tau1 = tau/std::sqrt(1.0 + as_scalar(lambda.t()*lambda));
  double xi1 = R::pt(tau1, nu, 1, 1);
  arma::mat isigmaMedio = sqrtm_safe(isigma);
  double tau2 = std::sqrt((nu + p)/(nu + delta))*(tau + as_scalar(lambda.t()*isigmaMedio*(y - mu)));
  double Tt2 = R::pt(tau2, nu + p, 1, 1);
  return d1 + Tt2 - xi1;
}

static double ldmvST(const arma::vec& y, const arma::vec& mu, const arma::mat& isigma,
                     const arma::vec& lambda, double nu){
  return ldmvEST(y, mu, isigma, lambda, 0.0, nu);
}


// -----------------------------------------------------------------------------
// Native computations for ONE censored coordinate (no calls to R)
//   EST_1(m, s^2, lambda, tau, nu): probability and truncated moments by
//   adaptive quadrature (QUADPACK, the same routines used by R's integrate());
//   t_1: probability with pt() and truncated mean in closed form.
// -----------------------------------------------------------------------------
static bool g_native1d = true;
static int  g_nfallback = 0;      // MomTrunc analytic failed -> Monte Carlo
static int  g_nnativefail = 0;    // native 1-D failed -> MomTrunc

struct EST1par { double nu, lam, tau, logT0; int k; };

// integrand in z = (x - m)/s ; k = 0, 1, 2 -> f, z f, z^2 f
static void est1_fn(double *x, int n, void *ex){
  EST1par* P = static_cast<EST1par*>(ex);
  for (int i=0; i<n; i++){
    double z = x[i];
    double a = std::sqrt((P->nu + 1.0)/(P->nu + z*z))*(P->tau + P->lam*z);
    double f = std::exp(R::dt(z, P->nu, 1) + R::pt(a, P->nu + 1.0, 1, 1) - P->logT0);
    x[i] = (P->k == 0) ? f : ((P->k == 1) ? z*f : z*z*f);
  }
}

static bool quad1d(integr_fn f, void* ex, double a, double b, double& res){
  double abserr = 0.0, epsabs = 0.0, epsrel = 1e-9;
  int neval = 0, ier = 0, limit = 200, lenw = 4*limit, last = 0;
  std::vector<int> iwork(limit);
  std::vector<double> work(lenw);
  res = 0.0;
  if (std::isfinite(a) && std::isfinite(b)){
    Rdqags(f, ex, &a, &b, &epsabs, &epsrel, &res, &abserr, &neval, &ier, &limit, &lenw, &last,
           iwork.data(), work.data());
  } else {
    double bound; int inf;
    if (!std::isfinite(a) && !std::isfinite(b)){ bound = 0.0; inf = 2; }
    else if (!std::isfinite(a)){ bound = b; inf = -1; }
    else { bound = a; inf = 1; }
    Rdqagi(f, ex, &bound, &inf, &epsabs, &epsrel, &res, &abserr, &neval, &ier, &limit, &lenw, &last,
           iwork.data(), work.data());
  }
  if (!std::isfinite(res)) return false;
  if (ier == 0) return true;
  // roundoff / subdivision warnings: accept only if the error estimate is small
  return (ier <= 2) && (abserr <= 1e-6*std::fabs(res) + 1e-300);
}

// prob = P(L < X < U); if wantMom also E[X | L<X<U] and E[X^2 | L<X<U]
static bool est1_native(double L, double U, double m, double S2, double lam, double tau, double nu,
                        bool wantMom, double& prob, double& EX, double& EX2){
  if (!(S2 > 0.0) || !(nu > 0.0)) return false;
  double s = std::sqrt(S2);
  double zL = (L - m)/s, zU = (U - m)/s;
  EST1par P;
  P.nu = nu; P.lam = lam; P.tau = tau; P.k = 0;
  P.logT0 = R::pt(tau/std::sqrt(1.0 + lam*lam), nu, 1, 1);
  double p0;
  if (!quad1d(est1_fn, &P, zL, zU, p0)) return false;
  if (!(p0 > 1e-280)) return false;
  prob = std::min(p0, 1.0);
  if (wantMom){
    double m1, m2;
    P.k = 1; if (!quad1d(est1_fn, &P, zL, zU, m1)) return false;
    P.k = 2; if (!quad1d(est1_fn, &P, zL, zU, m2)) return false;
    double EZ = m1/p0, EZ2 = m2/p0;
    if (!std::isfinite(EZ) || !std::isfinite(EZ2) || EZ2 <= 0.0) return false;
    EX  = m + s*EZ;
    EX2 = m*m + 2.0*m*s*EZ + S2*EZ2;
  }
  return true;
}

// log P(zL < T < zU), T ~ t_nu standard
static bool t1_logprob(double zL, double zU, double nu, double& logp){
  if (!std::isfinite(zL) && !std::isfinite(zU)) { logp = 0.0; return true; }
  if (!std::isfinite(zL))      logp = R::pt(zU, nu, 1, 1);
  else if (!std::isfinite(zU)) logp = R::pt(zL, nu, 0, 1);
  else if (zL > 0.0)           logp = std::log(R::pt(zL, nu, 0, 0) - R::pt(zU, nu, 0, 0));
  else                         logp = std::log(R::pt(zU, nu, 1, 0) - R::pt(zL, nu, 1, 0));
  return std::isfinite(logp);
}

// E[X | L < X < U], X ~ t_1(m, S2, nu), closed form (nu > 1)
static bool t1_mean_native(double L, double U, double m, double S2, double nu, double& EX){
  if (!(S2 > 0.0) || !(nu > 1.0)) return false;
  double s = std::sqrt(S2);
  double zL = (L - m)/s, zU = (U - m)/s;
  double logp;
  if (!t1_logprob(zL, zU, nu, logp) || logp < std::log(1e-280)) return false;
  double C = std::exp(R::lgammafn(0.5*(nu + 1.0)) - R::lgammafn(0.5*nu))/std::sqrt(nu*PI_C)*nu/(nu - 1.0);
  double gL = std::isfinite(zL) ? std::pow(1.0 + zL*zL/nu, -0.5*(nu - 1.0)) : 0.0;
  double gU = std::isfinite(zU) ? std::pow(1.0 + zU*zU/nu, -0.5*(nu - 1.0)) : 0.0;
  double EZ = C*(gL - gU)/std::exp(logp);
  if (!std::isfinite(EZ)) return false;
  EX = m + s*EZ;
  return true;
}

// -----------------------------------------------------------------------------
// Probabilities (log2 scale when log2 = true, as in MomTrunc)
// -----------------------------------------------------------------------------
static double pmvnormt_rcpp(const arma::vec& Li, const arma::vec& Ls, const arma::vec& mean,
                            const arma::mat& sigma, double nu, bool uselog2){
  if (g_native1d && Li.n_elem == 1 && sigma(0,0) > 0.0){
    double s = std::sqrt(sigma(0,0)), logp;
    if (t1_logprob((Li(0) - mean(0))/s, (Ls(0) - mean(0))/s, nu, logp))
      return uselog2 ? std::min(logp/LOG2, 0.0) : std::min(std::exp(logp), 1.0);
    g_nnativefail++;
  }
  NumericVector prob = f_pmvnormt()(Li, Ls, mean, sigma, nu, uselog2);
  return prob[0];
}

static double pmvEST_rcpp(const arma::vec& lower, const arma::vec& upper, const arma::vec& mu,
                          const arma::mat& Sigma, const arma::vec& lambda, double tau,
                          double nu, bool log2){
  if (g_native1d && lower.n_elem == 1){
    double pr, e1, e2;
    if (est1_native(lower(0), upper(0), mu(0), Sigma(0,0), lambda(0), tau, nu, false, pr, e1, e2))
      return log2 ? std::min(std::log(pr)/LOG2, 0.0) : pr;
    g_nnativefail++;
  }
  double varrho3 = std::sqrt(1.0 + as_scalar(lambda.t()*lambda));
  double tautil = tau/varrho3;
  arma::vec Delta3 = sqrtm_safe(Sigma)*lambda/varrho3;
  double prob = 0.0;
  if (R::pt(tautil, nu, 1, 0) < R::pnorm(-37.0, 0.0, 1.0, 1, 0)){
    double omega_tau = (nu + tautil*tautil)/(nu + 1.0);
    prob = pmvnormt_rcpp(lower, upper, (mu - tautil*Delta3), omega_tau*sym(Sigma - Delta3*Delta3.t()), nu+1.0, log2);
  } else {
    arma::vec uns(1);
    uns(0) = -arma::datum::inf;
    arma::vec aaum = join_vert(lower - mu, uns);
    uns(0) = tautil;
    arma::vec baum = join_vert(upper - mu, uns);
    arma::mat Omega1 = join_horiz(Sigma, -Delta3);
    uns(0) = 1.0;
    arma::mat Omega2 = join_horiz(-Delta3.t(), uns);
    arma::mat Omega = join_vert(Omega1, Omega2);
    arma::vec mu3(aaum.size(), fill::zeros);
    if (log2){
      prob = std::min(pmvnormt_rcpp(aaum, baum, mu3, Omega, nu, true) - R::pt(tautil, nu, 1, 1)/LOG2, 0.0);
    } else {
      prob = std::min(pmvnormt_rcpp(aaum, baum, mu3, Omega, nu, false)/R::pt(tautil, nu, 1, 0), 1.0);
    }
  }
  return prob;
}

static double pmvST_rcpp(const arma::vec& lower, const arma::vec& upper, const arma::vec& mu,
                         const arma::mat& Sigma, const arma::vec& lambda, double nu, bool log2){
  double varrho3 = std::sqrt(1.0 + as_scalar(lambda.t()*lambda));
  arma::vec Delta3 = sqrtm_safe(Sigma)*lambda/varrho3;
  arma::vec uns(1);
  uns(0) = -arma::datum::inf;
  arma::vec aaum = join_vert(lower - mu, uns);
  uns(0) = 0.0;
  arma::vec baum = join_vert(upper - mu, uns);
  arma::mat Omega1 = join_horiz(Sigma, -Delta3);
  uns(0) = 1.0;
  arma::mat Omega2 = join_horiz(-Delta3.t(), uns);
  arma::mat Omega = join_vert(Omega1, Omega2);
  arma::vec mu3(aaum.size(), fill::zeros);
  if (log2) return std::min(pmvnormt_rcpp(aaum, baum, mu3, Omega, nu, true) + 1.0, 0.0);
  return std::min(2.0*pmvnormt_rcpp(aaum, baum, mu3, Omega, nu, false), 1.0);
}

// -----------------------------------------------------------------------------
// Truncated moments
// -----------------------------------------------------------------------------
// Moment method: false = Monte Carlo (as in AlgorithmSkew_MC.cpp),
//                true  = analytic MomTrunc::meanvarTMD / onlymeanTMD, with
//                        automatic fallback to Monte Carlo if it fails.
static bool g_exact = true;

static Function& f_meanvarTMD(){
  static Function f = Environment::namespace_env("MomTrunc")["meanvarTMD"];
  return f;
}
static Function& f_onlymeanTMD(){
  static Function f = Environment::namespace_env("MomTrunc")["onlymeanTMD"];
  return f;
}

// ST / EST truncated moments
static void meanvarTMD_ST(const arma::vec& Li, const arma::vec& Ls, const arma::vec& mean,
                          const arma::mat& sigma, const arma::vec& lambda, double tau,
                          double nu, const char* dist, int nMC, arma::vec& EY, arma::mat& EYY){
  int k = Li.n_elem;
  if (g_native1d && k == 1){
    double pr, e1, e2;
    if (est1_native(Li(0), Ls(0), mean(0), sigma(0,0), lambda(0), tau, nu, true, pr, e1, e2)){
      EY.set_size(1); EY(0) = e1;
      EYY.set_size(1,1); EYY(0,0) = e2;
      return;
    }
    g_nnativefail++;
  }
  if (g_exact){
    try {
      List mom = f_meanvarTMD()(Li, Ls, mean, sym(sigma), lambda, tau, R_NilValue, nu, dist);
      EY = as<arma::vec>(mom[0]);
      EYY = sym(to_mat(mom[1], k));
      if (EY.is_finite() && EYY.is_finite() && EY.n_elem == (arma::uword) k &&
          arma::all(EYY.diag() > 0.0)) return;
    } catch (...) { }
    g_nfallback++;
  }
  List mom = f_MCmeanvarTMD()(Li, Ls, mean, sym(sigma), lambda, tau, R_NilValue, nu, dist, nMC);
  EY = as<arma::vec>(mom[0]);
  EYY = sym(to_mat(mom[1], k));
}

// Truncated t first moment
static arma::vec mean_tt(const arma::vec& mu, const arma::mat& Sigma, const arma::vec& lower,
                         const arma::vec& upper, double nu, int nMC){
  if (g_native1d && mu.n_elem == 1){
    double e1;
    if (t1_mean_native(lower(0), upper(0), mu(0), Sigma(0,0), nu, e1)){
      arma::vec m(1); m(0) = e1; return m;
    }
    g_nnativefail++;
  }
  if (g_exact){
    try {
      arma::vec m = as<arma::vec>(f_onlymeanTMD()(lower, upper, mu, sym(Sigma), R_NilValue,
                                                  R_NilValue, R_NilValue, nu, "t"));
      if (m.is_finite() && m.n_elem == mu.n_elem) return m;
    } catch (...) { }
    g_nfallback++;
  }
  List mom = f_mvtelliptical()(lower, upper, mu, sym(Sigma), "t", nu, nMC, 0, 1);
  return as<arma::vec>(mom[0]);
}

// -----------------------------------------------------------------------------
// Component parameters (pre-computed quantities)
// -----------------------------------------------------------------------------
struct CompPar {
  arma::vec mu, lambda, Delta, varphi;
  arma::mat Sigma, iSigma, Gamma, iGamma, SS, iSS;
  double nu, varrho, logdetiSigma, logdetiGamma;
};

// Fast log ST density for complete observations, using pre-computed quantities.
// Density of ST_p(mu, Sigma/c, lambda, nuv): isigma = c*iSigma, isigma^{1/2} = sqrt(c)*iSS
static double ldST_fast(const arma::vec& y, const CompPar& P, double c, double nuv){
  int p = y.n_elem;
  arma::vec r = y - P.mu;
  double d = c*as_scalar(r.t()*P.iSigma*r);
  double ldt = R::lgammafn(0.5*(nuv+p)) - R::lgammafn(0.5*nuv) - 0.5*p*std::log(PI_C*nuv) +
               0.5*(P.logdetiSigma + p*std::log(c)) - 0.5*(nuv+p)*std::log1p(d/nuv);
  double A = std::sqrt(c)*as_scalar(P.lambda.t()*P.iSS*r);
  return LOG2 + ldt + R::pt(std::sqrt((nuv + p)/(nuv + d))*A, nuv + p, 1, 1);
}

// log t_p(y; mu, Gamma/c, nuv) with pre-computed quantities
static double ldT_fast(const arma::vec& y, const CompPar& P, double c, double nuv){
  int p = y.n_elem;
  arma::vec r = y - P.mu;
  double d = c*as_scalar(r.t()*P.iGamma*r);
  return R::lgammafn(0.5*(nuv+p)) - R::lgammafn(0.5*nuv) - 0.5*p*std::log(PI_C*nuv) +
         0.5*(P.logdetiGamma + p*std::log(c)) - 0.5*(nuv+p)*std::log1p(d/nuv);
}

static CompPar make_comp(const arma::vec& mu, const arma::mat& Sigma, const arma::vec& lambda, double nu){
  CompPar P;
  P.mu = mu; P.Sigma = sym(Sigma); P.lambda = lambda; P.nu = nu;
  P.iSigma = sym(inv_safe(P.Sigma));
  P.SS = sqrtm_safe(P.Sigma);
  P.iSS = inv_safe(P.SS);
  P.varrho = 1.0/std::sqrt(1.0 + as_scalar(lambda.t()*lambda));
  P.Delta = P.varrho*P.SS*lambda;
  P.Gamma = sym(P.Sigma - P.Delta*P.Delta.t());
  P.iGamma = sym(inv_safe(P.Gamma));
  P.varphi = P.iSS*lambda;
  double sg;
  arma::log_det(P.logdetiSigma, sg, P.iSigma);
  arma::log_det(P.logdetiGamma, sg, P.iGamma);
  return P;
}

// -----------------------------------------------------------------------------
// Log-density of ONE component for every observation (censored likelihood)
// -----------------------------------------------------------------------------
static double logdens_obs(const arma::vec& y1, const arma::vec& cc1, const arma::vec& LI1,
                          const arma::vec& LS1, const CompPar& P){
  int p = y1.n_elem;
  double nu = P.nu;
  double out;
  if (sum(cc1) == 0){
    out = ldST_fast(y1, P, 1.0, nu);
  } else if (sum(cc1) == p){
    out = LOG2*pmvST_rcpp(LI1, LS1, P.mu, P.Sigma, P.lambda, nu, true);
  } else {
    arma::uvec iobs = find(cc1 == 0);
    arma::uvec icens = find(cc1 == 1);
    arma::vec yo = y1(iobs);
    arma::vec mu1 = P.mu(iobs);
    arma::mat iSigma11 = inv_safe(sym(P.Sigma(iobs, iobs)));
    arma::mat Sigma12 = P.Sigma(iobs, icens);
    arma::vec varphi2 = P.varphi(icens);
    arma::mat Sigma221 = sym(P.Sigma(icens, icens) - Sigma12.t()*iSigma11*Sigma12);
    double c12 = 1.0/std::sqrt(1.0 + as_scalar(varphi2.t()*Sigma221*varphi2));
    arma::vec tvarphi1 = P.varphi(iobs) + iSigma11*Sigma12*varphi2;
    arma::vec lambda11 = c12*sqrtm_safe(sym(P.Sigma(iobs, iobs)))*tvarphi1;
    arma::vec mu21 = P.mu(icens) + Sigma12.t()*iSigma11*(yo - mu1);
    double p1 = iobs.n_elem;
    double nu2y1 = (nu + p1)/(nu + as_scalar((yo - mu1).t()*iSigma11*(yo - mu1)));
    arma::mat tSigma221 = sym(Sigma221/nu2y1);
    arma::vec lambda21 = sqrtm_safe(Sigma221)*varphi2;
    double tau21est = as_scalar(tvarphi1.t()*(yo - mu1))*std::sqrt(nu2y1);
    double ldo = ldmvST(yo, mu1, iSigma11, lambda11, nu);
    double pc = pmvEST_rcpp(LI1(icens), LS1(icens), mu21, tSigma221, lambda21, tau21est, nu + p1, true);
    out = ldo + LOG2*pc;
  }
  if (!std::isfinite(out) || out < LOGMIN) out = LOGMIN;
  return out;
}

static arma::vec logdens_comp(const arma::mat& y, const arma::mat& cc, const arma::mat& LI,
                              const arma::mat& LS, const CompPar& P){
  int n = y.n_rows;
  arma::vec ld(n);
  for (int i=0; i<n; i++){
    ld(i) = logdens_obs(y.row(i).t(), cc.row(i).t(), LI.row(i).t(), LS.row(i).t(), P);
  }
  return ld;
}

// -----------------------------------------------------------------------------
// E-step of ONE component for ONE observation (location parameterization,
// i.e. the expressions of EMCensST with kappa = 0)
// -----------------------------------------------------------------------------
struct EOut {
  double u, ut1, ut2;
  arma::vec uy, uty, yhat;
  arma::mat uyy;
  bool ok;
};

static EOut estep_obs(const arma::vec& y1, const arma::vec& cc1, const arma::vec& LI1,
                      const arma::vec& LS1, const CompPar& P, int nMC){
  int p = y1.n_elem;
  double nu = P.nu, varrho = P.varrho;
  const arma::vec& mu = P.mu;
  const arma::vec& Delta = P.Delta;
  double logc = std::log(2.0/std::sqrt(nu*PI_C)) + std::log(varrho) +
                R::lgammafn(0.5*(nu+1.0)) - R::lgammafn(0.5*nu);
  EOut E;
  arma::rowvec B = varrho*varrho*Delta.t()*P.iGamma;

  if (sum(cc1) == 0){
    // --------------------------- uncensored
    double b = as_scalar(B*(y1 - mu));
    double ld   = ldST_fast(y1, P, 1.0, nu);
    double ld2  = ldST_fast(y1, P, (nu+2.0)/nu, nu+2.0);
    double ldT1 = ldT_fast(y1, P, (nu+1.0)/nu, nu+1.0);
    double phitheta = std::exp(logc + ldT1 - ld);
    E.u   = std::exp(ld2 - ld);
    E.ut1 = b*E.u + varrho*phitheta;
    E.ut2 = varrho*varrho + b*b*E.u + varrho*b*phitheta;
    E.yhat = y1;
    E.uy  = E.u*y1;
    E.uyy = E.u*(y1*y1.t());
    E.uty = E.ut1*y1;

  } else if (sum(cc1) == p){
    // --------------------------- all coordinates censored
    arma::mat Gamma_nu1 = sym(nu/(nu+1.0)*P.Gamma);
    arma::mat Sigma_nu2 = sym(nu/(nu+2.0)*P.Sigma);
    double prob_ST  = pmvST_rcpp(LI1, LS1, mu, P.Sigma, P.lambda, nu, true);
    double prob_ST2 = pmvST_rcpp(LI1, LS1, mu, Sigma_nu2, P.lambda, nu+2.0, true);
    double prob_T1  = pmvnormt_rcpp(LI1, LS1, mu, Gamma_nu1, nu+1.0, true);
    double phitheta = std::exp(logc + LOG2*(prob_T1 - prob_ST));
    arma::vec w0_hat = mean_tt(mu, Gamma_nu1, LI1, LS1, nu+1.0, nMC);
    arma::vec y_hat; arma::mat yy_hat;
    meanvarTMD_ST(LI1, LS1, mu, Sigma_nu2, P.lambda, 0.0, nu+2.0, "ST", nMC, y_hat, yy_hat);
    E.u   = std::pow(2.0, prob_ST2 - prob_ST);
    E.uy  = E.u*y_hat;
    E.uyy = E.u*yy_hat;
    E.ut1 = as_scalar(B*(E.uy - E.u*mu)) + varrho*phitheta;
    E.ut2 = varrho*varrho + as_scalar(B*(varrho*phitheta*(w0_hat - mu) +
            (E.uyy - E.uy*mu.t() - mu*E.uy.t() + E.u*mu*mu.t())*B.t()));
    E.uty = (E.uyy - E.uy*mu.t())*B.t() + varrho*phitheta*w0_hat;
    E.yhat = y_hat;

  } else {
    // --------------------------- partially censored
    arma::uvec iobs = find(cc1 == 0);
    arma::uvec icens = find(cc1 == 1);
    arma::vec LIC = LI1(icens), LSC = LS1(icens);
    arma::vec yo = y1(iobs);
    arma::vec mu1 = mu(iobs);
    arma::mat Sigma12 = P.Sigma(iobs, icens);
    arma::vec varphi2 = P.varphi(icens);
    arma::mat iSigma11 = inv_safe(sym(P.Sigma(iobs, iobs)));
    arma::mat iGamma11 = inv_safe(sym(P.Gamma(iobs, iobs)));
    arma::mat Sigma221 = sym(P.Sigma(icens, icens) - Sigma12.t()*iSigma11*Sigma12);
    arma::mat Gamma221 = sym(P.Gamma(icens, icens) - P.Gamma(icens, iobs)*iGamma11*P.Gamma(iobs, icens));
    arma::vec tvarphi1 = P.varphi(iobs) + iSigma11*Sigma12*varphi2;
    arma::vec mu21 = mu(icens) + Sigma12.t()*iSigma11*(yo - mu1);
    double p1 = iobs.n_elem;
    double nu2y1 = (nu + p1)/(nu + as_scalar((yo - mu1).t()*iSigma11*(yo - mu1)));
    arma::mat tSigma221 = sym(Sigma221/nu2y1);
    double nu2y11 = (nu + p1)/(nu + as_scalar((yo - mu1).t()*iGamma11*(yo - mu1)));
    arma::mat tGamma221 = sym(Gamma221/nu2y11);
    double c12 = 1.0/std::sqrt(1.0 + as_scalar(varphi2.t()*Sigma221*varphi2));
    arma::vec lambda11 = c12*sqrtm_safe(sym(P.Sigma(iobs, iobs)))*tvarphi1;
    arma::vec lambda21 = sqrtm_safe(Sigma221)*varphi2;
    double tau21est = as_scalar(tvarphi1.t()*(yo - mu1))*std::sqrt(nu2y1);
    double nu21 = nu + p1;
    double nnu1 = nu21/(nu21 + 1.0);
    double nnu2 = nu21/(nu21 + 2.0);

    double ld_ST_Obs  = ldmvST(yo, mu1, iSigma11, lambda11, nu);
    double ld_ST2_Obs = ldmvST(yo, mu1, ((nu+2.0)/nu)*iSigma11, lambda11, nu+2.0);
    double prob_EST_Cens  = pmvEST_rcpp(LIC, LSC, mu21, tSigma221, lambda21, tau21est, nu21, true);
    double prob_EST2_Cens = pmvEST_rcpp(LIC, LSC, mu21, sym(nnu2*tSigma221), lambda21, tau21est/std::sqrt(nnu2), nu21+2.0, true);
    double ld_T1_Obs  = ldmvt(yo, mu1, ((nu+1.0)/nu)*iGamma11, nu+1.0);
    // Conditional location of the censored part under the t with scale Gamma:
    // it must use Gamma (not Sigma).  [Fix 2026-11-04: AlgorithmSkew_MC.cpp used mu21 here]
    arma::vec muG21 = mu(icens) + P.Gamma(icens, iobs)*iGamma11*(yo - mu1);
    double prob_T1_Cens = pmvnormt_rcpp(LIC, LSC, muG21, sym(nnu1*tGamma221), nu21+1.0, true);
    double phitheta = std::exp(logc + LOG2*(prob_T1_Cens - prob_EST_Cens) + ld_T1_Obs - ld_ST_Obs);

    arma::vec w0_hat = mean_tt(muG21, sym(nnu1*tGamma221), LIC, LSC, nu21+1.0, nMC);
    arma::vec w1; arma::mat w2;
    meanvarTMD_ST(LIC, LSC, mu21, nnu2*tSigma221, lambda21, tau21est/std::sqrt(nnu2), nu21+2.0, "EST", nMC, w1, w2);

    arma::vec y0_hat = y1;  y0_hat(icens) = w0_hat;
    arma::vec y_hat = y1;   y_hat(icens) = w1;
    arma::mat yy_hat = y_hat*y_hat.t();
    yy_hat(icens, icens) = w2;

    E.u   = std::exp(ld_ST2_Obs - ld_ST_Obs + LOG2*(prob_EST2_Cens - prob_EST_Cens));
    E.uy  = E.u*y_hat;
    E.uyy = E.u*yy_hat;
    E.ut1 = as_scalar(B*(E.uy - E.u*mu)) + varrho*phitheta;
    E.ut2 = varrho*varrho + as_scalar(B*(varrho*phitheta*(y0_hat - mu) +
            (E.uyy - E.uy*mu.t() - mu*E.uy.t() + E.u*mu*mu.t())*B.t()));
    E.uty = (E.uyy - E.uy*mu.t())*B.t() + varrho*phitheta*y0_hat;
    E.yhat = y_hat;   // NOTE: tilted (nu+2) mean; final imputation uses yest_obs()
  }
  E.ok = std::isfinite(E.u) && std::isfinite(E.ut1) && std::isfinite(E.ut2) &&
         E.uy.is_finite() && E.uyy.is_finite() && E.uty.is_finite();
  return E;
}

// -----------------------------------------------------------------------------
// Imputation E[Y_i | observed, censoring, component] (as yest_ST, kappa = 0)
// -----------------------------------------------------------------------------
static arma::vec yest_obs(const arma::vec& y1, const arma::vec& cc1, const arma::vec& LI1,
                          const arma::vec& LS1, const CompPar& P, int nMC){
  int p = y1.n_elem;
  double nu = P.nu;
  if (sum(cc1) == 0) return y1;
  arma::vec EY; arma::mat EYY;
  if (sum(cc1) == p){
    meanvarTMD_ST(LI1, LS1, P.mu, P.Sigma, P.lambda, 0.0, nu, "ST", nMC, EY, EYY);
    return EY;
  }
  arma::uvec iobs = find(cc1 == 0);
  arma::uvec icens = find(cc1 == 1);
  arma::vec yot = y1(iobs) - P.mu(iobs);
  arma::mat Sigma12 = P.Sigma(iobs, icens);
  arma::mat iSigma11 = inv_safe(sym(P.Sigma(iobs, iobs)));
  arma::vec mu21 = P.mu(icens) + Sigma12.t()*iSigma11*yot;
  arma::mat Sigma221 = sym(P.Sigma(icens, icens) - Sigma12.t()*iSigma11*Sigma12);
  double p1 = iobs.n_elem;
  double nu2y1 = (nu + p1)/(nu + as_scalar(yot.t()*iSigma11*yot));
  arma::mat tSigma221 = sym(Sigma221/nu2y1);
  arma::vec lambda21 = sqrtm_safe(Sigma221)*P.varphi(icens);
  arma::vec tvarphi1 = P.varphi(iobs) + iSigma11*Sigma12*P.varphi(icens);
  double tau21est = as_scalar(tvarphi1.t()*yot)*std::sqrt(nu2y1);
  meanvarTMD_ST(LI1(icens), LS1(icens), mu21, tSigma221, lambda21, tau21est, nu + p1, "EST", nMC, EY, EYY);
  arma::vec out = y1;
  out(icens) = EY;
  return out;
}

// -----------------------------------------------------------------------------
// Score of one component for one observation, theta_j = (mu, vech(Sigma), lambda)
// (adapted from InformationM of AlgorithmSkew_MC.cpp with X_i = I_p, beta = mu)
// -----------------------------------------------------------------------------
static arma::cube dsig12(const arma::mat& sigma12, int p){
  arma::cube derivadas(p, p, p*(p+1)/2);
  arma::mat Iden(p, p, fill::eye);
  arma::mat dSigaux = inv(kron(sigma12, Iden) + kron(Iden, sigma12));
  int count = 0;
  for (int j=0; j<p; j++){
    for (int k=0; k<=j; k++){
      arma::mat dsaux(p, p, fill::zeros);
      dsaux(j, k) = dsaux(k, j) = 1.0;
      arma::vec d1 = dSigaux*vectorise(dsaux, 0);
      derivadas.slice(count) = matrix_rcpp(d1, p, p);
      count++;
    }
  }
  return derivadas;
}

static arma::vec score_obs(const EOut& E, const CompPar& P, const arma::cube& derivadas){
  int p = P.mu.n_elem;
  const arma::vec& mu = P.mu;
  const arma::vec& Delta = P.Delta;
  const arma::vec& lambda = P.lambda;
  const arma::mat& sigma12 = P.SS;
  const arma::mat& isigma12 = P.iSS;
  const arma::mat& iGamma = P.iGamma;
  double rho = 1.0 + as_scalar(lambda.t()*lambda);
  arma::vec d3 = lambda/std::sqrt(rho);
  arma::rowvec uyr = E.uy.t(), utyr = E.uty.t();

  arma::mat Bi = E.uyy + E.u*mu*mu.t() - 2.0*mu*uyr;
  arma::rowvec Ci = 2.0*(utyr - E.ut1*mu.t())*isigma12;
  arma::mat Di = Bi + E.ut2*Delta*Delta.t() - 2.0*Delta*utyr + 2.0*E.ut1*Delta*mu.t();

  arma::vec dmu = iGamma*(E.uy - E.u*mu - E.ut1*Delta);
  arma::vec dlambda(p, fill::zeros);
  arma::vec dsigma(p*(p+1)/2, fill::zeros);
  int count = 0;
  for (int j=0; j<p; j++){
    arma::vec lamdaux(p, fill::zeros); lamdaux(j) = 1.0;
    arma::mat dll(p, p, fill::zeros);
    dll.row(j) = lambda.t();
    dll.col(j) = lambda;
    dll(j, j) = 2.0*lambda(j);
    arma::mat daux = -sigma12*(dll/rho - 2.0*lambda(j)*d3*d3.t()/rho)*sigma12;
    dlambda(j) = -0.50*trace(iGamma*daux) + 0.50*(trace(Bi*iGamma*daux*iGamma) - 2.0*E.ut2*lambda(j) +
                 as_scalar(Ci*(std::sqrt(rho)*lamdaux + (lambda(j)/std::sqrt(rho))*lambda)));
    for (int k=0; k<=j; k++){
      arma::mat dsaux(p, p, fill::zeros);
      dsaux(j, k) = dsaux(k, j) = 1.0;
      arma::mat d2aux = derivadas.slice(count);
      arma::mat d3aux = d2aux*d3*d3.t()*sigma12 + sigma12*d3*d3.t()*d2aux;
      dsigma(count) = -0.5*trace(iGamma*(dsaux - d3aux)) + 0.5*trace(Di*iGamma*(dsaux - d3aux)*iGamma -
                      (E.ut2*d3aux - 2.0*d2aux*d3*(utyr - E.ut1*mu.t()))*iGamma);
      count++;
    }
  }
  return join_vert(dmu, dsigma, dlambda);
}

// -----------------------------------------------------------------------------
// E[log U_i | V_i, C_i, component j] by numerical integration
//
// Given U = u, Y ~ SN_p(mu, Sigma/u, lambda). For the observed data (V_i, C_i)
// (observed part y_o of dimension p1, censored part in a box) the conditional
// density of U is
//     f(u | V_i, C_i) ∝ u^{(nu+p1)/2 - 1} exp{-u (nu + d1)/2} H(sqrt(u)),
// d1 = (y_o - mu_o)' Sigma_oo^{-1} (y_o - mu_o), and
//     H(s) = P( s*lo <= W <= s*up , V <= s*tau ),  (W, V) ~ N_{q+1}(0, R),
// a (q+1)-variate normal probability (q = number of censored coordinates;
// for an uncensored observation H(s) = Phi(s * lambda' Sigma^{-1/2}(y - mu))).
// With w = b*u = e^t,  b = (nu + d1)/2,  a = (nu + p1)/2:
//     E[log U] = int t e^{a t - e^t} H dt / int e^{a t - e^t} H dt - log b,
// computed with the trapezoidal rule on t (exponentially convergent for
// smooth integrands on the real line). Normal probabilities: Phi (q = 0),
// Genz (2004) bivariate algorithm (q = 1), and a 1-D adaptive integral of the
// bivariate one (q = 2). For q >= 3 the code falls back to the derivative of
// the observed log-density (identical quantity).
// -----------------------------------------------------------------------------
static inline double phid(double x){ return R::pnorm(x, 0.0, 1.0, 1, 0); }

// P(X > dh, Y > dk), corr(X, Y) = r   (Genz 2004, BVND)
static double bvnu(double dh, double dk, double r){
  const double inf = arma::datum::inf;
  if (dh == inf || dk == inf) return 0.0;
  if (dh == -inf) return (dk == -inf) ? 1.0 : phid(-dk);
  if (dk == -inf) return phid(-dh);
  if (r == 0.0) return phid(-dh)*phid(-dk);
  static const double W6[3]  = {0.1713244923791705, 0.3607615730481384, 0.4679139345726904};
  static const double X6[3]  = {0.9324695142031522, 0.6612093864662647, 0.2386191860831970};
  static const double W12[6] = {0.04717533638651177, 0.1069393259953183, 0.1600783285433464,
                                0.2031674267230659, 0.2334925365383547, 0.2491470458134029};
  static const double X12[6] = {0.9815606342467191, 0.9041172563704750, 0.7699026741943050,
                                0.5873179542866171, 0.3678314989981802, 0.1252334085114692};
  static const double W20[10] = {0.01761400713915212, 0.04060142980038694, 0.06267204833410906,
                                 0.08327674157670475, 0.1019301198172404, 0.1181945319615184,
                                 0.1316886384491766, 0.1420961093183821, 0.1491729864726037,
                                 0.1527533871307259};
  static const double X20[10] = {0.9931285991850949, 0.9639719272779138, 0.9122344282513259,
                                 0.8391169718222188, 0.7463319064601508, 0.6360536807265150,
                                 0.5108670019508271, 0.3737060887154196, 0.2277858511416451,
                                 0.07652652113349733};
  const double *W, *X; int lg;
  double ar = std::fabs(r);
  if (ar < 0.3){ W = W6; X = X6; lg = 3; }
  else if (ar < 0.75){ W = W12; X = X12; lg = 6; }
  else { W = W20; X = X20; lg = 10; }
  double tp = 2.0*PI_C, h = dh, k = dk, hk = h*k, bvn = 0.0;
  if (ar < 0.925){
    double hs = 0.5*(h*h + k*k), asr = 0.5*std::asin(r);
    for (int i=0; i<lg; i++){
      for (int is=-1; is<=1; is+=2){
        double sn = std::sin(asr*(is*X[i] + 1.0));
        bvn += W[i]*std::exp((sn*hk - hs)/(1.0 - sn*sn));
      }
    }
    bvn = bvn*asr/tp + phid(-h)*phid(-k);
  } else {
    if (r < 0.0){ k = -k; hk = -hk; }
    if (ar < 1.0){
      double as = (1.0 - r)*(1.0 + r), a = std::sqrt(as), bs = (h - k)*(h - k);
      double c = (4.0 - hk)/8.0, d = (12.0 - hk)/16.0;
      bvn = a*std::exp(-0.5*(bs/as + hk))*(1.0 - c*(bs - as)*(1.0 - d*bs/5.0)/3.0 + c*d*as*as/5.0);
      if (hk > -160.0){
        double b = std::sqrt(bs);
        bvn -= std::exp(-0.5*hk)*std::sqrt(tp)*phid(-b/a)*b*(1.0 - c*bs*(1.0 - d*bs/5.0)/3.0);
      }
      a *= 0.5;
      for (int i=0; i<lg; i++){
        for (int is=-1; is<=1; is+=2){
          double xs = a*(is*X[i] + 1.0); xs *= xs;
          double rs = std::sqrt(1.0 - xs);
          double asr = -0.5*(bs/xs + hk);
          if (asr > -100.0)
            bvn += a*W[i]*std::exp(asr)*(std::exp(-hk*xs/(2.0*(1.0 + rs)*(1.0 + rs)))/rs -
                                         (1.0 + c*xs*(1.0 + d*xs)));
        }
      }
      bvn = -bvn/tp;
    }
    if (r > 0.0) bvn += phid(-std::max(h, k));
    else {
      bvn = -bvn;
      if (k > h) bvn += (h < 0.0) ? phid(k) - phid(h) : phid(-h) - phid(-k);
    }
  }
  return std::max(0.0, std::min(1.0, bvn));
}
// P(X <= a, Y <= b)
static inline double bvnl(double a, double b, double r){ return bvnu(-a, -b, r); }

// P(X1 <= a1, X2 <= a2, X3 <= a3) = int_{-inf}^{a1} phi(x) P(X2 <= a2, X3 <= a3 | x) dx
struct TVNpar { double a2, a3, r12, r13, s2, s3, rho; };
static void tvn_fn(double *x, int n, void *ex){
  TVNpar* P = static_cast<TVNpar*>(ex);
  for (int i=0; i<n; i++){
    double z = x[i];
    x[i] = R::dnorm(z, 0.0, 1.0, 0)*bvnl((P->a2 - P->r12*z)/P->s2, (P->a3 - P->r13*z)/P->s3, P->rho);
  }
}
static double tvnl(const arma::vec& a0, const arma::mat& R0){
  // integrate over the coordinate least correlated with the other two
  int m = 0; double best = 2.0;
  for (int j=0; j<3; j++){
    double mx = 0.0;
    for (int l=0; l<3; l++) if (l != j) mx = std::max(mx, std::fabs(R0(j, l)));
    if (mx < best){ best = mx; m = j; }
  }
  int o1 = (m + 1) % 3, o2 = (m + 2) % 3;
  TVNpar P;
  P.r12 = R0(m, o1); P.r13 = R0(m, o2);
  P.a2 = a0(o1); P.a3 = a0(o2);
  P.s2 = std::sqrt(std::max(1.0 - P.r12*P.r12, 1e-300));
  P.s3 = std::sqrt(std::max(1.0 - P.r13*P.r13, 1e-300));
  P.rho = (R0(o1, o2) - P.r12*P.r13)/(P.s2*P.s3);
  P.rho = std::max(-1.0, std::min(1.0, P.rho));
  double res;
  if (!quad1d(tvn_fn, &P, -arma::datum::inf, a0(m), res)) return NA_REAL;
  return std::max(0.0, std::min(1.0, res));
}

// P(X <= a), X ~ N_m(0, R) (R correlation matrix); +Inf limits drop the coordinate
static double cdf_le(const arma::vec& a, const arma::mat& R){
  for (arma::uword i=0; i<a.n_elem; i++) if (a(i) == -arma::datum::inf) return 0.0;
  arma::uvec keep = arma::find(a < arma::datum::inf);
  int m = keep.n_elem;
  if (m == 0) return 1.0;
  arma::vec b = a(keep);
  arma::mat S = R(keep, keep);
  if (m == 1) return phid(b(0));
  if (m == 2) return bvnl(b(0), b(1), S(0, 1));
  if (m == 3) return tvnl(b, S);
  return NA_REAL;                       // q >= 3: not implemented -> fallback
}

struct LUpar {
  int q;              // number of censored coordinates
  double p1, d1, A;   // observed dimension, Mahalanobis distance, Phi argument (q = 0)
  arma::vec lo, up;   // standardized limits (up has q+1 entries: last one is tau0*c12)
  arma::mat R;        // (q+1) x (q+1) correlation matrix of (W, V)
};

static LUpar setup_logU(const arma::vec& y1, const arma::vec& cc1, const arma::vec& LI1,
                        const arma::vec& LS1, const CompPar& P){
  LUpar L;
  int p = y1.n_elem;
  if (arma::accu(cc1) == 0){
    arma::vec r = y1 - P.mu;
    L.q = 0; L.p1 = p;
    L.d1 = as_scalar(r.t()*P.iSigma*r);
    L.A  = as_scalar(P.varphi.t()*r);
    return L;
  }
  arma::uvec icens = find(cc1 == 1), iobs = find(cc1 == 0);
  int q = icens.n_elem;
  arma::mat S221; arma::vec v2, m;
  double tau0 = 0.0, d1 = 0.0;
  if (iobs.n_elem == 0){
    S221 = P.Sigma; v2 = P.varphi; m = P.mu;
  } else {
    arma::mat iSigma11 = inv_safe(sym(P.Sigma(iobs, iobs)));
    arma::mat Sigma12 = P.Sigma(iobs, icens);
    S221 = sym(P.Sigma(icens, icens) - Sigma12.t()*iSigma11*Sigma12);
    v2 = P.varphi(icens);
    arma::vec r1 = y1(iobs) - P.mu(iobs);
    arma::vec tv1 = P.varphi(iobs) + iSigma11*Sigma12*v2;
    m = P.mu(icens) + Sigma12.t()*iSigma11*r1;
    tau0 = as_scalar(tv1.t()*r1);
    d1 = as_scalar(r1.t()*iSigma11*r1);
  }
  L.q = q; L.p1 = iobs.n_elem; L.d1 = d1; L.A = 0.0;
  double c12 = 1.0/std::sqrt(1.0 + as_scalar(v2.t()*S221*v2));
  arma::vec sd = arma::sqrt(S221.diag());
  L.R.eye(q + 1, q + 1);
  L.R.submat(0, 0, q - 1, q - 1) = S221/(sd*sd.t());
  arma::vec cw = -(S221*v2)*c12/sd;
  for (int j=0; j<q; j++){ L.R(j, q) = cw(j); L.R(q, j) = cw(j); }
  L.R.diag().ones();
  L.lo.set_size(q); L.up.set_size(q + 1);
  for (int j=0; j<q; j++){
    L.lo(j) = (LI1(icens(j)) - m(j))/sd(j);
    L.up(j) = (LS1(icens(j)) - m(j))/sd(j);
  }
  L.up(q) = tau0*c12;
  return L;
}

// H(s): box probability (inclusion-exclusion over the finite lower limits)
static double Hfun(double s, const LUpar& L){
  if (L.q == 0) return phid(s*L.A);
  std::vector<int> fl;
  for (int j=0; j<L.q; j++) if (std::isfinite(L.lo(j))) fl.push_back(j);
  int nf = fl.size();
  double tot = 0.0;
  for (int mask=0; mask < (1 << nf); mask++){
    arma::vec c = s*L.up;
    int bits = 0;
    for (int j=0; j<nf; j++) if ((mask >> j) & 1){ c(fl[j]) = s*L.lo(fl[j]); bits++; }
    double v = cdf_le(c, L.R);
    if (!std::isfinite(v)) return NA_REAL;
    tot += (bits % 2) ? -v : v;
  }
  return std::max(tot, 0.0);
}

// E[log U | data] and E[U | data] for one observation and one component
static bool ElogU_obs(const LUpar& L, double nu, double& ElogU, double& EU){
  double a = 0.5*(nu + L.p1), b = 0.5*(nu + L.d1);
  if (!(a > 0.0) || !(b > 0.0)) return false;
  const double TOL = 36.0;           // e^{-36} ~ 2e-16 relative to the largest node
  const int NMAX = 50000;
  double ts = std::log(a), kmax = a*ts - a;
  double h = 0.1/std::sqrt(std::max(a, 1.0));
  double S0 = 0.0, S1 = 0.0, S2 = 0.0, wmax = 0.0;
  bool ok = true;
  auto node = [&](double t)->double{          // returns k(t) (log-kernel - max)
    double et = std::exp(t);
    double k = a*t - et - kmax;
    double Hv = Hfun(std::sqrt(et/b), L);
    if (!std::isfinite(Hv)){ ok = false; return k; }
    double w = std::exp(k)*Hv;
    S0 += w; S1 += w*t; S2 += w*et;
    if (w > wmax) wmax = w;
    return k;
  };
  node(ts);
  for (int j=1; j<=NMAX; j++){                 // right of the mode: k decreasing, H <= 1
    double k = node(ts + j*h);
    if (!ok) return false;
    if ((wmax > 0.0) ? (k < std::log(wmax) - TOL) : (k < -745.0)) break;
    if (j == NMAX) return false;
  }
  for (int j=1; j<=NMAX; j++){                 // left of the mode
    double k = node(ts - j*h);
    if (!ok) return false;
    if ((wmax > 0.0) ? (k < std::log(wmax) - TOL) : (k < -745.0)) break;
    if (j == NMAX) return false;
  }
  if (!(S0 > 0.0) || !std::isfinite(S0)) return false;
  ElogU = S1/S0 - std::log(b);
  EU = (S2/S0)/b;
  return std::isfinite(ElogU) && std::isfinite(EU);
}

// -----------------------------------------------------------------------------
// Empirical information matrix at theta-hat
//   theta = (pi_1..pi_{g-1}, [mu_k, vech(Sigma_k), lambda_k]_{k=1..g}, nu)
//   nu block: g entries (nutype "individual"), 1 entry ("common"),
//             none ("fixed" or se_nu = false)
//   score of nu_k for observation i:  Z_ik * d log f_k(y_i)/d nu_k
//   (central difference, step h = hnu*nu_k)
// -----------------------------------------------------------------------------
static List info_matrix(const arma::mat& y, const arma::mat& cc, const arma::mat& LI,
                        const arma::mat& LS, const std::vector<CompPar>& P, const arma::vec& pk,
                        std::string nutype, bool se_nu, bool center, int nMC, double zmin,
                        double hnu, std::string nu_method = "quad"){
  int n = y.n_rows, p = y.n_cols, g = pk.n_elem;
  int npar_comp = 2*p + p*(p+1)/2;
  int nnu = 0;
  if (se_nu){
    if (nutype == "individual") nnu = g;
    else if (nutype == "common") nnu = 1;
  }
  int nt = (g - 1) + g*npar_comp + nnu;

  // posterior probabilities at theta-hat
  arma::mat LD(n, g), Z(n, g);
  for (int k=0; k<g; k++) LD.col(k) = logdens_comp(y, cc, LI, LS, P[k]);
  arma::rowvec lp = log(pk).t();
  for (int i=0; i<n; i++){
    arma::rowvec a = LD.row(i) + lp;
    Z.row(i) = arma::exp(a - logsumexp(a));
  }

  // R RNG state (restored at the end: the finite differences use set.seed)
  Environment genv = Environment::global_env();
  bool had_seed = genv.exists(".Random.seed");
  SEXP old_seed = R_NilValue;
  if (had_seed) old_seed = Rf_duplicate(genv.get(".Random.seed"));
  PROTECT(old_seed);
  Function setseed("set.seed");

  std::vector<arma::cube> der(g);
  for (int k=0; k<g; k++) der[k] = dsig12(P[k].SS, p);
  arma::mat InfM(nt, nt, fill::zeros);
  arma::vec Ssum(nt, fill::zeros);
  int nbad = 0;
  int nu_nfb = 0;                 // "quad": observations where the fallback (derivative) was used
  double nu_maxdiff = 0.0;        // max_i,k Z_ik |score_quad - score_fd|
  double nu_EUdiff = 0.0;         // max_i,k |E[U]_quad - E[U]_Estep| / E[U]_Estep
  for (int i=0; i<n; i++){
    arma::vec yi = y.row(i).t(), cci = cc.row(i).t(), LIi = LI.row(i).t(), LSi = LS.row(i).t();
    arma::vec s(nt, fill::zeros);
    for (int k=0; k<g-1; k++) s(k) = Z(i, k)/pk(k) - Z(i, g-1)/pk(g-1);
    for (int k=0; k<g; k++){
      if (Z(i, k) <= zmin) continue;
      EOut E = estep_obs(yi, cci, LIi, LSi, P[k], nMC);
      if (!E.ok){ nbad++; continue; }
      int pos = (g - 1) + k*npar_comp;
      s.subvec(pos, pos + npar_comp - 1) = Z(i, k)*score_obs(E, P[k], der[k]);
      if (nnu > 0){
        double h = hnu*P[k].nu;
        CompPar Pp = P[k], Pm = P[k];
        Pp.nu += h; Pm.nu -= h;
        bool rnd = arma::accu(cci) > 0;          // probability may use mvtnorm (random)
        if (rnd) setseed(20261111);
        double lplus = logdens_obs(yi, cci, LIi, LSi, Pp);
        if (rnd) setseed(20261111);
        double lminus = logdens_obs(yi, cci, LIi, LSi, Pm);
        int posnu = (g - 1) + g*npar_comp + (nnu == g ? k : 0);
        double sfd = (lplus - lminus)/(2.0*h);     // d log f_k(y_i) / d nu_k
        double snu = sfd;
        if (nu_method == "quad"){
          // score of nu as written in the article,
          //  (1/2){ log(nu/2) + 1 - psi(nu/2) + E[log U | .] - E[U | .] },
          // E[log U | .] by numerical integration, E[U | .] from the E-step
          LUpar L = setup_logU(yi, cci, LIi, LSi, P[k]);
          double ElogU, EUq, nuk = P[k].nu;
          if (ElogU_obs(L, nuk, ElogU, EUq)){
            // E6 = E[Z U | .]: the numerical-integration value is used (it equals
            // E.u of the E-step; for fully censored observations E.u relies on
            // Monte Carlo / QMC probabilities and is less accurate)
            snu = 0.5*(std::log(0.5*nuk) + 1.0 - R::digamma(0.5*nuk) + ElogU - EUq);
            if (arma::accu(cci) < p){   // check only where log f is computed deterministically
              nu_maxdiff = std::max(nu_maxdiff, Z(i, k)*std::fabs(snu - sfd));
              nu_EUdiff  = std::max(nu_EUdiff, std::fabs(EUq - E.u)/E.u);
            }
          } else nu_nfb++;
        }
        s(posnu) += Z(i, k)*snu;
      }
    }
    InfM += s*s.t();
    Ssum += s;
  }
  if (center) InfM -= Ssum*Ssum.t()/((double) n);
  InfM = sym(InfM);

  // restore the R RNG state
  if (had_seed) genv.assign(".Random.seed", old_seed);
  UNPROTECT(1);

  arma::mat Cov;
  bool okinv = arma::inv_sympd(Cov, InfM);
  if (!okinv){
    okinv = arma::pinv(Cov, InfM);
    Rcpp::warning("Information matrix is singular; a pseudo-inverse was used.");
  }
  arma::vec SE = sqrt(abs(Cov.diag()));
  return List::create(Named("InfMat") = InfM, Named("Cov") = Cov, Named("SE") = SE,
                      Named("score_sum") = Ssum, Named("nbad") = nbad, Named("nnu") = nnu,
                      Named("Z") = Z, Named("nu_method") = nu_method, Named("nu_nfallback") = nu_nfb,
                      Named("nu_maxdiff") = nu_maxdiff, Named("nu_EUmaxreldiff") = nu_EUdiff);
}

// -----------------------------------------------------------------------------
// Brent maximization (same algorithm as optimlogLike, generic objective)
// -----------------------------------------------------------------------------
template <typename F>
static double brent_max(F fun, double a, double b, double t, double& fmax){
  double eps = std::sqrt(2.220446049250313E-016);
  double p, q, r, u, fu;
  double sa = a, sb = b;
  double c = 0.5*(3.0 - std::sqrt(5.0));
  double xo = sa + c*(sb - sa);
  double w = xo, v = w, e = 0.0, d = 0.0;
  double fx = -fun(xo);
  double fw = fx, fv = fw;
  double m = 0.5*(sa + sb);
  double tol = eps*std::fabs(xo) + t;
  double t2 = 2.0*tol;
  while (std::fabs(xo - m) > (t2 - 0.50*(sb - sa))){
    r = 0.0; q = r; p = q;
    if (std::fabs(e) > tol){
      r = (xo - w)*(fx - fv);
      q = (xo - v)*(fx - fw);
      p = (xo - v)*q - (xo - w)*r;
      q = 2.0*(q - r);
      if (q > 0.0) p = -p; else q = -q;
      r = e; e = d;
    }
    if ((std::fabs(p) < std::fabs(0.5*q*r)) && (p > q*(sa - xo)) && (p < q*(sb - xo))){
      d = p/q; u = xo + d;
      if (((u - sa) < t2) || ((sb - u) < t2)){ d = (xo < m) ? tol : -tol; }
    } else {
      e = (xo < m) ? (sb - xo) : (sa - xo);
      d = c*e;
    }
    if (tol <= std::fabs(d)) u = xo + d; else u = (d > 0.0) ? xo + tol : xo - tol;
    fu = -fun(u);
    if (fu <= fx){
      if (u < xo) sb = xo; else sa = xo;
      v = w; fv = fw; w = xo; fw = fx; xo = u; fx = fu;
    } else {
      if (u < xo) sa = u; else sb = u;
      if ((fu <= fw) || (w == xo)){ v = w; fv = fw; w = u; fw = fu; }
      else if ((fu <= fv) || (v == xo) || (v == w)){ v = u; fv = fu; }
    }
    m = 0.5*(sa + sb);
    tol = eps*std::fabs(xo) + t;
    t2 = 2.0*tol;
  }
  fmax = -fx;
  return xo;
}

// Mixture log-likelihood from the n x g matrix of component log-densities
static double mix_loglik(const arma::mat& LD, const arma::vec& pk){
  arma::rowvec lp = log(pk).t();
  double lk = 0.0;
  for (arma::uword i=0; i<LD.n_rows; i++) lk += logsumexp(LD.row(i) + lp);
  return lk;
}

// =============================================================================
// Exported: log-likelihood of a FM-MST model (location parameterization)
// =============================================================================
// [[Rcpp::export]]
List FMST_loglik(arma::mat y, arma::mat cc, arma::mat LI, arma::mat LS, arma::vec pii,
                 arma::mat mu, arma::cube Sigma, arma::mat lambda, arma::vec nu){
  int n = y.n_rows, g = pii.n_elem;
  arma::mat LD(n, g);
  for (int k=0; k<g; k++){
    CompPar P = make_comp(mu.col(k), Sigma.slice(k), lambda.col(k), nu(k));
    LD.col(k) = logdens_comp(y, cc, LI, LS, P);
  }
  return List::create(Named("loglik") = mix_loglik(LD, pii), Named("logdens") = LD);
}

// =============================================================================
// Exported: ECME algorithm for FM-MST with censored data
//   pii0 : g vector, mu0 : p x g (LOCATION), Sigma0 : p x p x g,
//   lambda0 : p x g, nu0 : g vector
//   nutype : "individual" (nu_j per component), "common" (nu_1=...=nu_g),
//            "fixed" (nu0 not updated)
// =============================================================================
// [[Rcpp::export]]
List EM_FMST(arma::mat y, arma::mat cc, arma::mat LI, arma::mat LS,
             arma::vec pii0, arma::mat mu0, arma::cube Sigma0, arma::mat lambda0, arma::vec nu0,
             std::string nutype = "individual", bool uniGamma = false,
             int maxiter = 350, double error = 1e-5, int miniter = 5, int nMC = 10000,
             double nu_lower = 2.0, double nu_upper = 100.0, bool calcSE = true,
             bool verbose = true, double zmin = 1e-8, bool exact = true, double nu_tol = 0.05,
             bool native1d = true, std::string stoprule = "aitken_rel", int nconsec = 3,
             bool penalize = true, double pen_c1 = 0.875913, double pen_c2 = 0.856250,
             double nu_window = 3.0, bool se_nu = true, bool se_center = true, double hnu = 1e-3,
             std::string nu_method = "quad"){
  g_exact = exact;
  g_native1d = native1d;
  g_nfallback = 0;
  g_nnativefail = 0;
  int ngammafix = 0;
  Rcpp::Function systime("proc.time");
  double tprev = as<NumericVector>(systime())[2];

  int n = y.n_rows, p = y.n_cols, g = pii0.n_elem;
  arma::vec pk = pii0;
  arma::mat mu = mu0, lambda = lambda0;
  arma::cube Sigma = Sigma0;
  arma::vec nu = nu0;
  std::vector<CompPar> P(g);
  for (int k=0; k<g; k++) P[k] = make_comp(mu.col(k), Sigma.slice(k), lambda.col(k), nu(k));

  arma::vec loglikv(maxiter, fill::zeros);
  arma::mat LD(n, g), Z(n, g);
  bool haveLD = false;
  double lk = 0.0, lkold = 0.0, criterio = 1.0, lkpen = 0.0;
  int iter = 0;
  int nok = 0;               // consecutive iterations satisfying the stopping rule
  bool converged = false;
  if (nconsec < 1) nconsec = 1;
  // penalty of Azzalini & Arellano-Valle (2013) for one component: c1*log(1 + c2*lambda'lambda)
  auto penal = [&](const CompPar& Pk){
    return penalize ? pen_c1*std::log1p(pen_c2*as_scalar(Pk.lambda.t()*Pk.lambda)) : 0.0;
  };
  arma::vec nlo(g), nup(g);
  nlo.fill(nu_lower); nup.fill(nu_upper);
  int nbad = 0;
  std::vector< std::vector<EOut> > Eall(g, std::vector<EOut>(n));

  while (true){
    iter++;
    Rcpp::checkUserInterrupt();

    // ---------------- E-step: densities, posterior probabilities
    if (!haveLD){
      for (int k=0; k<g; k++) LD.col(k) = logdens_comp(y, cc, LI, LS, P[k]);
    }
    arma::rowvec lp = log(pk).t();
    lk = 0.0;
    for (int i=0; i<n; i++){
      arma::rowvec a = LD.row(i) + lp;
      double ls = logsumexp(a);
      lk += ls;
      Z.row(i) = exp(a - ls);
    }
    lkpen = lk;
    for (int k=0; k<g; k++) lkpen -= penal(P[k]);
    loglikv(iter-1) = lkpen;          // the ECM increases the PENALIZED log-likelihood
    if (iter >= 3){
      double d1 = lkpen - loglikv(iter-2), d0 = loglikv(iter-2) - loglikv(iter-3);
      double a = (d0 != 0.0) ? d1/d0 : 0.0;
      if (stoprule == "aitken_rel" || stoprule == "aitken"){
        // McNicholas et al. (2010): |l_inf - l_(k-1)| = |d1/(1-a)|  (>= |d1|)
        double scale = (stoprule == "aitken_rel") ? std::max(std::fabs(lkpen), 1.0) : 1.0;
        if (a > 0.0 && a < 1.0){
          criterio = std::fabs(d1/(1.0 - a))/scale;
          nok = (criterio < error) ? nok + 1 : 0;
        } else {
          criterio = std::fabs(d1)/scale;                     // non-monotone step (e.g. after nu update)
          nok = (criterio < 0.01*error) ? nok + 1 : 0;        // counts only if negligible
        }
      } else if (stoprule == "aitken_old"){
        criterio = (a > 0.0 && a < 1.0) ? std::fabs(loglikv(iter-2) + d1/(1.0 - a) - lkpen) : std::fabs(d1);
        nok = (criterio < error) ? nok + 1 : 0;
      } else {   // "relative"
        criterio = std::fabs(lkpen/loglikv(iter-2) - 1.0);
        nok = (criterio < error) ? nok + 1 : 0;
      }
    }
    if (verbose){
      double tnow = as<NumericVector>(systime())[2];
      Rcpp::Rcout << "iter " << iter << "  loglik = " << lk << "  pen.loglik = " << lkpen
                  << "  crit = " << criterio
                  << "  (" << std::round(10.0*(tnow - tprev))/10.0 << " s)";
      Rcpp::Rcout << "  nu = " << nu.t();
      tprev = tnow;
    }
    if (iter > 2 && iter >= miniter && nok >= nconsec){ converged = true; break; }
    if (iter >= maxiter) break;
    lkold = lk;

    // ---------------- E-step: conditional expectations (only where z_ij > zmin)
    for (int k=0; k<g; k++){
      for (int i=0; i<n; i++){
        if (Z(i, k) > zmin){
          Eall[k][i] = estep_obs(y.row(i).t(), cc.row(i).t(), LI.row(i).t(), LS.row(i).t(), P[k], nMC);
        } else {
          Eall[k][i].ok = false;
        }
      }
    }

    // ---------------- CM-steps
    arma::cube Gam(p, p, g);
    arma::mat Del(p, g);
    arma::vec nk(g);
    for (int k=0; k<g; k++){
      double s_u = 0.0, s_t2 = 0.0, s_z = 0.0;
      arma::vec s_mu(p, fill::zeros), s_d(p, fill::zeros);
      const arma::vec& Dk = P[k].Delta;
      // mu_k
      for (int i=0; i<n; i++){
        const EOut& E = Eall[k][i];
        if (!E.ok) { if (Z(i,k) > zmin) nbad++; continue; }
        double z = Z(i, k);
        s_z  += z;
        s_u  += z*E.u;
        s_mu += z*(E.uy - E.ut1*Dk);
      }
      nk(k) = arma::accu(Z.col(k));
      if (s_z < p + 1.0) Rcpp::stop("Component %d has (almost) no observations (sum z = %f). Try other initial values or fewer components.", k+1, s_z);
      arma::vec muk = s_mu/s_u;
      // (Delta_k, Gamma_k) given new mu_k.
      //   b = sum z (uty - ut1 mu),  t2 = sum z ut2,
      //   S(Delta) = A - b Delta' - Delta b' + t2 Delta Delta',  A = sum z (u(y-mu)(y-mu)')
      //   unpenalized: Delta = b/t2, Gamma = S(Delta)/n_k
      //   penalized (Azzalini & Arellano-Valle, 2013), joint maximizer:
      //     w = 2 c1 c2/(1 + c2 s), Delta = b/(t2 + w), Gamma = (S(Delta) + w Delta Delta')/n_k,
      //     s = Delta'Gamma^{-1}Delta  -> scalar fixed point in w
      arma::mat s_A(p, p, fill::zeros);
      for (int i=0; i<n; i++){
        const EOut& E = Eall[k][i];
        if (!E.ok) continue;
        double z = Z(i, k);
        s_d  += z*(E.uty - E.ut1*muk);
        s_t2 += z*E.ut2;
        s_A  += z*(E.uyy - E.uy*muk.t() - muk*E.uy.t() + E.u*muk*muk.t());
      }
      arma::vec Dn;
      arma::mat Gk;
      double w = 0.0;
      for (int it=0; it<50; it++){
        Dn = s_d/(s_t2 + w);
        arma::mat Sd = s_A - s_d*Dn.t() - Dn*s_d.t() + s_t2*Dn*Dn.t();
        Gk = sym((Sd + w*Dn*Dn.t())/s_z);
        if (!penalize) break;
        arma::vec GiD;
        bool okD = arma::solve(GiD, Gk, Dn, arma::solve_opts::no_approx);
        if (!okD) break;
        double sq = std::max(as_scalar(Dn.t()*GiD), 0.0);
        double wn = 2.0*pen_c1*pen_c2/(1.0 + pen_c2*sq);
        if (std::fabs(wn - w) < 1e-10*(1.0 + w)){ w = wn; break; }
        w = wn;
      }
      {  // keep Gamma_k positive definite
        arma::vec ev; arma::mat V;
        if (arma::eig_sym(ev, V, Gk)){
          double floor_ = 1e-6*std::max(ev.max(), 1e-10);
          if (ev.min() < floor_){
            ev = arma::clamp(ev, floor_, arma::datum::inf);
            Gk = sym(V*arma::diagmat(ev)*V.t());
            ngammafix++;
          }
        }
      }
      Gam.slice(k) = Gk;
      Del.col(k) = Dn;
      mu.col(k) = muk;
      pk(k) = nk(k)/n;
    }
    pk = pk/arma::accu(pk);
    if (uniGamma){
      arma::mat Gu(p, p, fill::zeros);
      for (int k=0; k<g; k++) Gu += nk(k)*Gam.slice(k);
      Gu = sym(Gu/arma::accu(nk));
      for (int k=0; k<g; k++) Gam.slice(k) = Gu;
    }
    // recover Sigma_k and lambda_k
    for (int k=0; k<g; k++){
      arma::mat Sk = sym(Gam.slice(k) + Del.col(k)*Del.col(k).t());
      arma::mat iSk = inv_safe(Sk);
      arma::mat SSk = sqrtm_safe(Sk);
      arma::vec Dk = Del.col(k);
      arma::vec lk_ = solve(SSk, Dk)/std::sqrt(1.0 - as_scalar(Dk.t()*iSk*Dk));
      Sigma.slice(k) = Sk;
      lambda.col(k) = lk_;
      P[k] = make_comp(mu.col(k), Sk, lk_, nu(k));
    }

    // ---------------- CML-step for nu (maximizes the observed mixture log-likelihood)
    if (nutype == "individual"){
      for (int k=0; k<g; k++) LD.col(k) = logdens_comp(y, cc, LI, LS, P[k]);
      arma::rowvec lpn = log(pk).t();
      for (int k=0; k<g; k++){
        auto fobj = [&](double v){
          CompPar Pk = P[k]; Pk.nu = v;
          arma::vec ldk = logdens_comp(y, cc, LI, LS, Pk);
          double s = 0.0;
          for (int i=0; i<n; i++){
            arma::rowvec a = LD.row(i) + lpn;
            a(k) = ldk(i) + lpn(k);
            s += logsumexp(a);
          }
          return s;
        };
        double fbest;
        double nub = brent_max(fobj, nlo(k), nup(k), nu_tol, fbest);
        nu(k) = nub;
        P[k].nu = nub;
        LD.col(k) = logdens_comp(y, cc, LI, LS, P[k]);
        nlo(k) = std::max(nu_lower, nub - nu_window);
        nup(k) = std::min(nu_upper, nub + nu_window);
      }
      haveLD = true;
    } else if (nutype == "common"){
      arma::rowvec lpn = log(pk).t();
      auto fobj = [&](double v){
        arma::mat LDv(n, g);
        for (int k=0; k<g; k++){ CompPar Pk = P[k]; Pk.nu = v; LDv.col(k) = logdens_comp(y, cc, LI, LS, Pk); }
        return mix_loglik(LDv, pk);
      };
      double fbest;
      double nub = brent_max(fobj, nlo(0), nup(0), nu_tol, fbest);
      nu.fill(nub);
      for (int k=0; k<g; k++){ P[k].nu = nub; LD.col(k) = logdens_comp(y, cc, LI, LS, P[k]); }
      nlo.fill(std::max(nu_lower, nub - nu_window));
      nup.fill(std::min(nu_upper, nub + nu_window));
      haveLD = true;
    } else {
      haveLD = false;
    }
  } // end while

  if (nbad > 0) Rcpp::warning("%d conditional expectations were not finite and were skipped.", nbad);
  if (verbose && (g_nfallback > 0 || g_nnativefail > 0 || ngammafix > 0))
    Rcpp::Rcout << "Note: native 1-D failed " << g_nnativefail << " times (MomTrunc used); "
                << "MomTrunc analytic failed " << g_nfallback << " times (Monte Carlo used); "
                << "Gamma corrected " << ngammafix << " times.\n";

  // ---------------- order components by decreasing pii (CensMFM convention)
  arma::uvec ord = sort_index(pk, "descend");
  pk = pk(ord); nu = nu(ord);
  mu = mu.cols(ord); lambda = lambda.cols(ord);
  Z = Z.cols(ord); LD = LD.cols(ord);
  arma::cube Sg(p, p, g);
  std::vector<CompPar> Po(g);
  for (int k=0; k<g; k++){ Sg.slice(k) = Sigma.slice(ord(k)); Po[k] = P[ord(k)]; }
  Sigma = Sg; P = Po;

  // ---------------- Means (centered parameterization): mean_k = mu_k - kappa_k*Delta_k
  arma::mat Delta(p, g), meanmat(p, g);
  arma::cube Gamma(p, p, g);
  arma::vec kappa(g);
  for (int k=0; k<g; k++){
    Delta.col(k) = P[k].Delta;
    Gamma.slice(k) = P[k].Gamma;
    kappa(k) = kappa_st(nu(k));
    meanmat.col(k) = P[k].mu - kappa(k)*P[k].Delta;
  }

  // ---------------- Imputed responses: yest_i = sum_k z_ik E_k[Y_i | data_i]
  arma::mat yest(n, p, fill::zeros);
  for (int i=0; i<n; i++){
    arma::vec cc1 = cc.row(i).t();
    if (sum(cc1) == 0){ yest.row(i) = y.row(i); continue; }
    arma::vec yi(p, fill::zeros);
    double sz = 0.0;
    for (int k=0; k<g; k++){
      if (Z(i, k) > zmin){
        yi += Z(i, k)*yest_obs(y.row(i).t(), cc1, LI.row(i).t(), LS.row(i).t(), P[k], nMC);
        sz += Z(i, k);
      }
    }
    yest.row(i) = (yi/sz).t();
  }

  // ---------------- Model selection criteria
  int npar_comp = 2*p + p*(p+1)/2;
  int npar = (g - 1) + (uniGamma ? (g*2*p + p*(p+1)/2) : g*npar_comp);
  if (nutype == "individual") npar += g;
  if (nutype == "common") npar += 1;
  double AIC = -2.0*lk + 2.0*npar;
  double BIC = -2.0*lk + std::log((double) n)*npar;
  double EDC = -2.0*lk + 0.2*std::sqrt((double) n)*npar;

  // ---------------- Empirical information matrix (includes nu if se_nu)
  arma::mat InfM, Cov;
  arma::vec SE, Ssum;
  int nnu_se = 0;
  if (calcSE){
    List IM = info_matrix(y, cc, LI, LS, P, pk, nutype, se_nu, se_center, nMC, zmin, hnu, nu_method);
    InfM = as<arma::mat>(IM["InfMat"]);
    Cov  = as<arma::mat>(IM["Cov"]);
    SE   = as<arma::vec>(IM["SE"]);
    Ssum = as<arma::vec>(IM["score_sum"]);
    nnu_se = as<int>(IM["nnu"]);
  }

  // (List::create accepts at most 20 elements in older Rcpp versions)
  List res;
  res["mu"]      = mu;          // p x g LOCATION
  res["mean"]    = meanmat;     // p x g MEAN  ( = mu - kappa*Delta )
  res["Sigma"]   = Sigma;
  res["lambda"]  = lambda;
  res["nu"]      = nu;
  res["pii"]     = pk;
  res["Delta"]   = Delta;
  res["Gamma"]   = Gamma;
  res["kappa"]   = kappa;
  res["Z"]       = Z;
  res["logdens"] = LD;
  res["yest"]    = yest;
  res["loglik"]  = lk;          // observed (unpenalized) log-likelihood
  res["loglik_pen"] = lkpen;    // penalized log-likelihood (monitored by the stopping rule)
  res["converged"]  = converged;
  arma::vec lktrace = loglikv.head(iter);
  res["loglik_trace"] = lktrace;
  res["AIC"]     = AIC;
  res["BIC"]     = BIC;
  res["EDC"]     = EDC;
  res["npar"]    = npar;
  res["iter"]    = iter;
  res["InfMat"]  = InfM;
  res["Cov"]     = Cov;
  res["SE"]      = SE;
  res["SE_nnu"]  = nnu_se;      // number of nu entries at the end of SE / Cov
  res["score_sum"] = Ssum;
  res["n_fallback"]   = g_nfallback;
  res["n_nativefail"] = g_nnativefail;
  res["n_gammafix"]   = ngammafix;
  return res;
}

// =============================================================================
// Exported: empirical information matrix and standard errors at
// GIVEN parameter values (location parameterization). Used to recompute the
// standard errors of saved simulation replicas without re-running the EM.
// =============================================================================
// [[Rcpp::export]]
List FMST_SE(arma::mat y, arma::mat cc, arma::mat LI, arma::mat LS, arma::vec pii,
             arma::mat mu, arma::cube Sigma, arma::mat lambda, arma::vec nu,
             std::string nutype = "individual", bool se_nu = true, bool center = true,
             int nMC = 10000, double zmin = 1e-8, bool exact = true, bool native1d = true,
             double hnu = 1e-3, std::string nu_method = "quad"){
  g_exact = exact;
  g_native1d = native1d;
  int g = pii.n_elem;
  std::vector<CompPar> P(g);
  for (int k=0; k<g; k++) P[k] = make_comp(mu.col(k), Sigma.slice(k), lambda.col(k), nu(k));
  List IM = info_matrix(y, cc, LI, LS, P, pii, nutype, se_nu, center, nMC, zmin, hnu, nu_method);
  arma::mat LD(y.n_rows, g);
  for (int k=0; k<g; k++) LD.col(k) = logdens_comp(y, cc, LI, LS, P[k]);
  IM["loglik"] = mix_loglik(LD, pii);
  return IM;
}

// =============================================================================
// Exported (for checking): native 1-D results for EST_1(m, S2, lambda, tau, nu)
// truncated to (L, U), and the truncated mean of t_1(m, S2, nu)
// =============================================================================
// [[Rcpp::export]]
NumericVector FMST_test1d(double L, double U, double m, double S2, double lambda, double tau, double nu){
  double pr = NA_REAL, e1 = NA_REAL, e2 = NA_REAL, tm = NA_REAL;
  if (!est1_native(L, U, m, S2, lambda, tau, nu, true, pr, e1, e2)){ pr = NA_REAL; e1 = NA_REAL; e2 = NA_REAL; }
  if (!t1_mean_native(L, U, m, S2, nu, tm)) tm = NA_REAL;
  return NumericVector::create(Named("prob_EST") = pr, Named("EX") = e1, Named("EX2") = e2,
                               Named("tmean") = tm);
}

// =============================================================================
// Exported (for checking): for ONE observation and ONE component,
// E[log U | data] and E[U | data] by numerical integration, the score of nu
// written as in the article, and the derivative d log f / d nu (central
// difference). By Louis' identity the last two must coincide.
// =============================================================================
// [[Rcpp::export]]
NumericVector FMST_ElogU(arma::vec y1, arma::vec cc1, arma::vec LI1, arma::vec LS1,
                         arma::vec mu, arma::mat Sigma, arma::vec lambda, double nu,
                         double hnu = 1e-3, bool exact = true, bool native1d = true){
  g_exact = exact;
  g_native1d = native1d;
  CompPar P = make_comp(mu, Sigma, lambda, nu);
  LUpar L = setup_logU(y1, cc1, LI1, LS1, P);
  double ElogU = NA_REAL, EUq = NA_REAL;
  if (!ElogU_obs(L, nu, ElogU, EUq)){ ElogU = NA_REAL; EUq = NA_REAL; }
  EOut E = estep_obs(y1, cc1, LI1, LS1, P, 10000);
  double sq = 0.5*(std::log(0.5*nu) + 1.0 - R::digamma(0.5*nu) + ElogU - EUq);
  double h = hnu*nu;
  CompPar Pp = P, Pm = P; Pp.nu += h; Pm.nu -= h;
  double sfd = (logdens_obs(y1, cc1, LI1, LS1, Pp) - logdens_obs(y1, cc1, LI1, LS1, Pm))/(2.0*h);
  return NumericVector::create(Named("ElogU") = ElogU, Named("EU_quad") = EUq,
                               Named("EU_Estep") = E.u, Named("score_quad") = sq,
                               Named("score_deriv") = sfd);
}
