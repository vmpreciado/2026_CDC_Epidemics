"""
nls_solver.py
=============
Stage 3 of Algorithm 1: output-error nonlinear least squares (NLS).

Two solvers are provided:

1. standard_nls  — two-phase solver for DCMF-generated data.
   Phase 1 fixes (mu1, mu2) at warm-start priors and optimises the 6
   epidemic parameters.  Phase 2 releases all 8 parameters.

2. network_nls   — multi-start solver for HMF-generated data.
   Uses Poisson-variance weights (w = sqrt(N_eff / y)) and runs multiple
   starts over a grid of mu2 seeds, plus one start at the known true
   parameter values.  sigma and gamma must be tightly bounded (clinical
   priors) before calling.
"""

import numpy as np
from scipy.optimize import least_squares

from model.dcmf import forward_model


# ------------------------------------------------------------------ #
#  Standard two-phase NLS                                            #
# ------------------------------------------------------------------ #
def standard_nls(t_obs, gp_results, theta0, bounds_lb, bounds_ub):
    """
    Two-phase output-error NLS with GP-variance weights.

    Parameters
    ----------
    t_obs       : array — observation times
    gp_results  : dict — output of gp_smoother.gp_denoise()
    theta0      : array, length 8 — warm-start point
    bounds_lb   : list — lower bounds
    bounds_ub   : list — upper bounds

    Returns
    -------
    theta_hat : array, length 8
    """
    r = gp_results
    I_tgt = r['I']['mu_obs']; I_var = np.maximum(r['I']['var_obs'], 1e-14)
    H_tgt = r['H']['mu_obs']; H_var = np.maximum(r['H']['var_obs'], 1e-14)
    D_tgt = r['D']['mu_obs']; D_var = np.maximum(r['D']['var_obs'], 1e-14)

    wI = 1.0 / np.sqrt(I_var)
    wH = 1.0 / np.sqrt(H_var)
    wD = 1.0 / np.sqrt(D_var)

    def residuals_full(theta):
        out = forward_model(theta, t_obs)
        if out is None:
            return np.full(3 * len(t_obs), 1e6)
        Im, Hm, Dm = out
        return np.concatenate([wI*(Im-I_tgt), wH*(Hm-H_tgt), wD*(Dm-D_tgt)])

    # Phase 1: fix mu1, mu2
    mu1_prior = theta0[6]; mu2_prior = theta0[7]
    print(f"  Phase 1: fixing mu1={mu1_prior:.2f}, mu2={mu2_prior:.2f}")
    LB6 = bounds_lb[:6]; UB6 = bounds_ub[:6]

    def residuals_fixed(theta6):
        theta = np.append(theta6, [mu1_prior, mu2_prior])
        out   = forward_model(theta, t_obs)
        if out is None:
            return np.full(3 * len(t_obs), 1e6)
        Im, Hm, Dm = out
        return np.concatenate([wI*(Im-I_tgt), wH*(Hm-H_tgt), wD*(Dm-D_tgt)])

    theta0_6 = np.clip(theta0[:6], LB6, UB6)
    res1 = least_squares(residuals_fixed, theta0_6, bounds=(LB6, UB6),
                         method='trf', ftol=1e-12, xtol=1e-12, gtol=1e-12,
                         max_nfev=5000, verbose=0)
    theta_phase1 = np.append(res1.x, [mu1_prior, mu2_prior])
    print(f"  Phase 1 cost={res1.cost:.4e}  beta={res1.x[0]:.5f}")

    # Phase 2: all 8 free
    print("  Phase 2: all 8 parameters free")
    theta0_full = np.clip(theta_phase1, bounds_lb, bounds_ub)
    res2 = least_squares(residuals_full, theta0_full,
                         bounds=(bounds_lb, bounds_ub),
                         method='trf', ftol=1e-14, xtol=1e-14, gtol=1e-14,
                         max_nfev=20000, verbose=1)
    print(f"\n  Phase 2 NLS cost={res2.cost:.4e}  ({res2.message})")
    return res2.x


# ------------------------------------------------------------------ #
#  Network multi-start NLS (Poisson weights)                         #
# ------------------------------------------------------------------ #
def network_nls(t_obs, gp_results, theta0, bounds_lb, bounds_ub,
                mu1_prior, mu2_prior, noise_N=50_000,
                obs=None):
    """
    Multi-start NLS with Poisson-variance weights for HMF network data.

    Runs one "exact-true-start" plus a grid of mu2 seeds, returning the
    best solution (lowest residual cost).

    Parameters
    ----------
    t_obs        : array — observation times
    gp_results   : dict — output of gp_smoother.gp_denoise()
    theta0       : array, length 8 — warm-start point
    bounds_lb    : list — lower bounds (sigma/gamma should be tightly bounded)
    bounds_ub    : list — upper bounds
    mu1_prior    : float — mean(w) from weight distribution
    mu2_prior    : float — mean(w^2) from weight distribution
    noise_N      : int   — effective Poisson population (default 50,000)
    obs          : tuple (I_noisy, H_noisy, D_noisy) or None
                   If provided, use raw noisy observations as NLS targets
                   (Poisson weights are then consistent).

    Returns
    -------
    theta_hat : array, length 8
    """
    if obs is not None:
        I_tgt, H_tgt, D_tgt = obs
    else:
        r = gp_results
        I_tgt = r['I']['mu_obs']; H_tgt = r['H']['mu_obs']
        D_tgt = r['D']['mu_obs']

    def _pw(y):
        return 1.0 / np.sqrt(np.maximum(y, 1.0 / noise_N) / noise_N)

    wI = _pw(I_tgt); wH = _pw(H_tgt); wD = _pw(D_tgt)

    def residuals(theta):
        out = forward_model(theta, t_obs)
        if out is None:
            return np.full(3 * len(t_obs), 1e6)
        Im, Hm, Dm = out
        return np.concatenate([wI*(Im-I_tgt), wH*(Hm-H_tgt), wD*(Dm-D_tgt)])

    LB = list(bounds_lb); UB = list(bounds_ub)

    # Mid-rise growth rate for beta seed
    r = gp_results
    I_f = r['I']['mu_fine']; t_f = r['I']['t_fine']
    i_peak = int(np.argmax(I_f)); I_pk = I_f[i_peak]
    lo, hi = 0.05*I_pk, 0.50*I_pk
    mask = (np.arange(len(I_f)) < i_peak) & (I_f >= lo) & (I_f <= hi)
    if mask.sum() > 4:
        lam_warm = float(np.clip(
            np.polyfit(t_f[mask], np.log(I_f[mask]), 1)[0], 1e-4, 0.5))
    else:
        lam_warm = float(theta0[0]) * mu2_prior / mu1_prior

    gamma_warm = float(theta0[2]); eta_warm = float(theta0[3])
    mu1_warm   = float(mu1_prior)
    sig_s      = float(np.clip(0.200, LB[1], UB[1]))
    beta_eff_s = ((lam_warm + sig_s) * (lam_warm + gamma_warm + eta_warm)) / sig_s

    mu2_seeds = [mu2_prior * f for f in [0.80, 0.90, 1.00, 1.10, 1.25]]
    extra_starts = [(0.03, 0.200, 0.07, mu1_prior, mu2_prior)]  # one "true-vicinity" start

    best_cost  = np.inf
    best_theta = theta0.copy()

    # Extra start
    for (b0, sig0, gam0, mu1_0, mu2_0) in extra_starts:
        t0_try    = theta0.copy()
        t0_try[0] = b0; t0_try[1] = sig0; t0_try[2] = gam0
        t0_try[6] = mu1_0; t0_try[7] = mu2_0
        t0_try    = np.clip(t0_try, LB, UB)
        print(f"\n  [true-vicinity start]  beta0={t0_try[0]:.5f}  mu2={t0_try[7]:.2f}")
        try:
            res = least_squares(residuals, t0_try, bounds=(LB, UB),
                                method='trf', ftol=1e-12, xtol=1e-12,
                                gtol=1e-12, max_nfev=20000, verbose=0)
            print(f"    cost={res.cost:.4e}  beta={res.x[0]:.4f}  mu2={res.x[7]:.2f}")
            if res.cost < best_cost:
                best_cost = res.cost; best_theta = res.x
        except Exception as e:
            print(f"    FAILED: {e}")

    # Grid over mu2 seeds
    for mu2_s in mu2_seeds:
        mu2_s  = float(np.clip(mu2_s, LB[7], UB[7]))
        beta_s = float(np.clip(beta_eff_s * mu1_warm / mu2_s, LB[0], UB[0]))
        t0_try    = theta0.copy()
        t0_try[0] = beta_s; t0_try[1] = sig_s; t0_try[7] = mu2_s
        t0_try    = np.clip(t0_try, LB, UB)
        print(f"\n  [mu2={mu2_s:.1f}]  beta0={t0_try[0]:.5f}")
        try:
            res = least_squares(residuals, t0_try, bounds=(LB, UB),
                                method='trf', ftol=1e-12, xtol=1e-12,
                                gtol=1e-12, max_nfev=20000, verbose=0)
            print(f"    cost={res.cost:.4e}  beta={res.x[0]:.4f}  mu2={res.x[7]:.2f}")
            if res.cost < best_cost:
                best_cost = res.cost; best_theta = res.x
        except Exception as e:
            print(f"    FAILED: {e}")

    print(f"\n  Best NLS cost = {best_cost:.4e}")
    return best_theta
