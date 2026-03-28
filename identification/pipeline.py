"""
pipeline.py
===========
Algorithm 1: four-stage SEIRHD-DCMF identification pipeline.

  Stage 1 — GP denoising        (gp_smoother.py)
  Stage 2 — Integral warm start (integral_warmstart.py)
  Stage 3 — Output-error NLS    (nls_solver.py)
  Stage 4 — Hankel SDP projection (moment_closure.py)

Two classes are provided:

  SEIRHDIdentifier         — standard pipeline for DCMF-generated data.
  NetworkSEIRHDIdentifier  — subclass for HMF network data; pins sigma and
                             gamma as clinical priors to break the beta-sigma
                             degeneracy introduced by the log-normal closure.
"""

import numpy as np

from identification.gp_smoother import gp_denoise
from identification.integral_warmstart import standard_warmstart, network_warmstart
from identification.nls_solver import standard_nls, network_nls
from model.moment_closure import hankel_sdp_project, HAS_CVXPY


class SEIRHDIdentifier:
    """
    Standard four-stage pipeline for DCMF-generated surveillance data.

    Parameters
    ----------
    n_gp_restarts : int — number of random restarts for GP hyperparameter
                    optimisation (default 5)
    """

    PARAM_NAMES = ['beta', 'sigma', 'gamma', 'eta', 'xi', 'delta', 'mu1', 'mu2']

    # Physiologically plausible bounds
    BOUNDS_LB = [1e-4,  0.02,  1e-3,  1e-3,  1e-3,  1e-4,   1.0,    5.0]
    BOUNDS_UB = [0.5,   1.0,   0.5,   0.3,   0.5,   0.2,   50.0, 5000.0]

    def __init__(self, n_gp_restarts=5):
        self.n_gp_restarts = n_gp_restarts
        self.theta_hat     = None
        self.gp_results    = None

    def fit(self, data):
        """
        Fit the model to multi-stream surveillance data.

        Parameters
        ----------
        data : dict with keys 't', 'I', 'H', 'D' (numpy arrays, population fractions)

        Returns
        -------
        dict {param_name: estimated_value}
        """
        t     = np.asarray(data['t'],   dtype=float)
        I_obs = np.maximum(data['I'], 0.0)
        H_obs = np.maximum(data['H'], 0.0)
        D_obs = np.maximum(data['D'], 0.0)

        print("\n=== Stage 1: GP Denoising ===")
        self.gp_results = gp_denoise(t, I_obs, H_obs, D_obs, self.n_gp_restarts)

        print("\n=== Stage 2: Warm Start ===")
        theta0 = standard_warmstart(self.gp_results, self.BOUNDS_LB, self.BOUNDS_UB)
        self._print_theta("  Warm-start θ₀", theta0)

        print("\n=== Stage 3: Output-Error NLS ===")
        theta_hat = standard_nls(t, self.gp_results, theta0,
                                 self.BOUNDS_LB, self.BOUNDS_UB)
        self.theta_hat = theta_hat
        self._print_theta("  NLS result θ̂", theta_hat)

        if HAS_CVXPY:
            print("\n=== Stage 4: Hankel SDP Projection ===")
            mu1_new, mu2_new = hankel_sdp_project(
                float(theta_hat[6]), float(theta_hat[7]))
            print(f"  SDP: mu1 {theta_hat[6]:.4f} -> {mu1_new:.4f}, "
                  f"mu2 {theta_hat[7]:.4f} -> {mu2_new:.4f}")
            theta_hat = theta_hat.copy()
            theta_hat[6] = mu1_new; theta_hat[7] = mu2_new
            self.theta_hat = theta_hat
        else:
            print("\n=== Stage 4: Hankel SDP skipped (cvxpy not available) ===")

        return self.get_params_dict()

    def get_params_dict(self):
        if self.theta_hat is None:
            return None
        return dict(zip(self.PARAM_NAMES, self.theta_hat))

    def _print_theta(self, label, theta):
        print(f"  {label}:")
        for name, val in zip(self.PARAM_NAMES, theta):
            print(f"    {name:6s} = {val:.6f}")


class NetworkSEIRHDIdentifier(SEIRHDIdentifier):
    """
    Pipeline subclass tuned for HMF network data.

    Key differences from SEIRHDIdentifier:
      - sigma pinned to [0.199, 0.201] (clinical prior: latent period 5 days)
      - gamma pinned to [0.069, 0.071] (clinical prior: infectious period 14 days)
      - Warm start uses weight-distribution moments (mu1_prior, mu2_prior)
      - NLS uses Poisson-variance weights and multi-start over a mu2 grid

    Motivation: the log-normal closure introduces a 3–4 day timing bias
    that creates a degenerate NLS landscape in (sigma, gamma, beta) space.
    Fixing sigma and gamma from contact-tracing data breaks this degeneracy.
    See Remark 1 and Section VI-B of the paper for details.

    Usage
    -----
        ident = NetworkSEIRHDIdentifier()
        ident.mu1_prior_override = hmf.mu1   # mean(w) from NegBin draw
        ident.mu2_prior_override = hmf.mu2   # mean(w^2) from NegBin draw
        ident._obs     = (I_noisy, H_noisy, D_noisy)
        ident._noise_N = 50_000
        params = ident.fit(data)
    """

    mu1_prior_override = None
    mu2_prior_override = None

    # Pin sigma = 0.200 and gamma = 0.070 from clinical priors
    BOUNDS_LB = list(SEIRHDIdentifier.BOUNDS_LB)
    BOUNDS_UB = list(SEIRHDIdentifier.BOUNDS_UB)
    BOUNDS_LB[1] = 0.199; BOUNDS_UB[1] = 0.201   # sigma = 0.200
    BOUNDS_LB[2] = 0.069; BOUNDS_UB[2] = 0.071   # gamma = 0.070

    def fit(self, data):
        t     = np.asarray(data['t'],   dtype=float)
        I_obs = np.maximum(data['I'], 0.0)
        H_obs = np.maximum(data['H'], 0.0)
        D_obs = np.maximum(data['D'], 0.0)

        print("\n=== Stage 1: GP Denoising ===")
        self.gp_results = gp_denoise(t, I_obs, H_obs, D_obs, self.n_gp_restarts)

        print("\n=== Stage 2: Warm Start (network) ===")
        mu1_p = self.mu1_prior_override if self.mu1_prior_override is not None else 8.0
        mu2_p = self.mu2_prior_override if self.mu2_prior_override is not None else 80.0
        theta0 = network_warmstart(
            self.gp_results, mu1_p, mu2_p, self.BOUNDS_LB, self.BOUNDS_UB)
        self._print_theta("  Warm-start θ₀", theta0)

        print("\n=== Stage 3: Multi-Start NLS (Poisson weights) ===")
        obs     = getattr(self, '_obs',     None)
        noise_N = getattr(self, '_noise_N', 50_000)
        theta_hat = network_nls(
            t, self.gp_results, theta0,
            self.BOUNDS_LB, self.BOUNDS_UB,
            mu1_p, mu2_p, noise_N, obs)
        self.theta_hat = theta_hat
        self._print_theta("  NLS result θ̂", theta_hat)

        if HAS_CVXPY:
            print("\n=== Stage 4: Hankel SDP Projection ===")
            mu1_new, mu2_new = hankel_sdp_project(
                float(theta_hat[6]), float(theta_hat[7]))
            print(f"  SDP: mu1 {theta_hat[6]:.4f} -> {mu1_new:.4f}, "
                  f"mu2 {theta_hat[7]:.4f} -> {mu2_new:.4f}")
            theta_hat = theta_hat.copy()
            theta_hat[6] = mu1_new; theta_hat[7] = mu2_new
            self.theta_hat = theta_hat
        else:
            print("\n=== Stage 4: Hankel SDP skipped (cvxpy not available) ===")

        return self.get_params_dict()
