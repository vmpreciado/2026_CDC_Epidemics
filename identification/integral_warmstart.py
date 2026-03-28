"""
integral_warmstart.py
=====================
Stage 2 of Algorithm 1: integral-based warm start for the NLS optimizer.

Two warm-start strategies are provided:

1. standard_warmstart  — for DCMF-generated data (circular validation).
   Uses the GP posterior to estimate (delta, eta, xi) from cascade ODE
   structure, then infers beta_eff from the exponential growth rate.
   mu1 and mu2 are initialised at nominal priors (8, 80).

2. network_warmstart   — for HMF-generated data (network validation).
   Same cascade estimation, but uses the known weight-distribution moments
   (mu1_prior, mu2_prior) as warm-start values for the network moments, and
   estimates lambda from the mid-rise of log I(t) to avoid the influence of
   the early plateau.
"""

import numpy as np


def _estimate_cascade(I_fine, H_fine, dH_fine, dD_fine, delta_clip=(1e-4, 0.15)):
    """
    Estimate (delta, eta, xi) from the cascade ODE structure:
        dD/dt = delta * H
        dH/dt = eta * I - (xi + delta) * H

    Parameters
    ----------
    I_fine, H_fine  : GP posterior mean on fine grid
    dH_fine, dD_fine: finite-difference derivatives on fine grid
    delta_clip      : (lb, ub) clip range for delta

    Returns
    -------
    delta_est, eta_est, xi_est : floats
    """
    # Step 1: delta from dD/dt = delta * H
    mH = H_fine > 1e-8
    if mH.sum() > 5:
        delta_est = float(np.clip(
            np.dot(dD_fine[mH], H_fine[mH]) / np.dot(H_fine[mH], H_fine[mH]),
            *delta_clip,
        ))
    else:
        delta_est = 0.01
    print(f"  Step 1: delta = {delta_est:.5f}")

    # Step 2: eta, xi from dH/dt = eta*I - (xi+delta)*H  (linear LS)
    mIH = (I_fine > 1e-8) & (H_fine > 1e-8)
    if mIH.sum() > 10:
        A = np.column_stack([I_fine[mIH], -H_fine[mIH]])
        x, *_ = np.linalg.lstsq(A, dH_fine[mIH], rcond=None)
        eta_est = float(np.clip(x[0], 1e-4, 0.2))
        xi_est  = float(np.clip(x[1] - delta_est, 1e-4, 0.4))
    else:
        eta_est, xi_est = 0.03, 0.08
    print(f"  Step 2: eta = {eta_est:.5f},  xi = {xi_est:.5f}")

    return delta_est, eta_est, xi_est


def _growth_rate_early(I_fine, t_fine, frac=1/3):
    """Estimate exponential growth rate from the early rising limb of log I(t)."""
    i_peak  = int(np.argmax(I_fine))
    n_early = max(i_peak // 3, 10)
    I_e = I_fine[:n_early]; t_e = t_fine[:n_early]
    mE  = I_e > 1e-9
    if mE.sum() > 5:
        return float(np.clip(
            np.polyfit(t_e[mE], np.log(I_e[mE]), 1)[0], 1e-4, 0.5))
    return 0.05


def _growth_rate_midrise(I_fine, t_fine):
    """
    Estimate exponential growth rate from the mid-rise of log I(t)
    (5% to 50% of peak), which is more robust to early-plateau effects
    in the HMF dynamics.
    """
    i_peak = int(np.argmax(I_fine)); I_pk = I_fine[i_peak]
    lo, hi = 0.05 * I_pk, 0.50 * I_pk
    mask   = (np.arange(len(I_fine)) < i_peak) & (I_fine >= lo) & (I_fine <= hi)
    if mask.sum() > 4:
        return float(np.clip(
            np.polyfit(t_fine[mask], np.log(I_fine[mask]), 1)[0], 1e-4, 0.5))
    return _growth_rate_early(I_fine, t_fine)


def standard_warmstart(gp_results, bounds_lb, bounds_ub):
    """
    Warm start for DCMF-generated data.

    Parameters
    ----------
    gp_results : dict — output of gp_smoother.gp_denoise()
    bounds_lb  : list — lower bounds for theta (length 8)
    bounds_ub  : list — upper bounds for theta (length 8)

    Returns
    -------
    theta0 : ndarray, length 8 — [beta, sigma, gamma, eta, xi, delta, mu1, mu2]
    """
    r    = gp_results
    I_f  = r['I']['mu_fine']; H_f  = r['H']['mu_fine']
    dH_f = r['H']['dmu_fine']; dD_f = r['D']['dmu_fine']
    t_f  = r['I']['t_fine']

    delta_est, eta_est, xi_est = _estimate_cascade(I_f, H_f, dH_f, dD_f)

    # Step 3: growth rate from early log I
    lam = _growth_rate_early(I_f, t_f)
    print(f"  Step 3: lambda_plus = {lam:.5f}")

    # Step 4: characteristic equation  (lam+sigma)(lam+gamma+eta) = sigma*beta_eff
    sigma_est = 0.20; gamma_est = 0.07
    beta_eff  = ((lam + sigma_est) * (lam + gamma_est + eta_est)) / sigma_est
    print(f"  Step 4: beta_eff = beta*mu2/mu1 = {beta_eff:.5f}")

    # Step 5: prior on mu1, mu2; derive beta
    mu1_est  = 8.0; mu2_est = 80.0
    beta_est = float(np.clip(beta_eff * mu1_est / mu2_est, 1e-4, 0.3))
    print(f"  Step 5: beta = {beta_est:.5f},  mu1 = {mu1_est},  mu2 = {mu2_est}")

    theta0 = np.array([beta_est, sigma_est, gamma_est, eta_est,
                       xi_est, delta_est, mu1_est, mu2_est])
    return np.clip(theta0, bounds_lb, bounds_ub)


def network_warmstart(gp_results, mu1_prior, mu2_prior, bounds_lb, bounds_ub):
    """
    Warm start for HMF-generated data (network validation).

    Uses the mid-rise growth rate and weight-distribution moments as priors.

    Parameters
    ----------
    gp_results         : dict — output of gp_smoother.gp_denoise()
    mu1_prior, mu2_prior: float — first/second moments from weight distribution
    bounds_lb, bounds_ub: list — parameter bounds (length 8)

    Returns
    -------
    theta0 : ndarray, length 8
    """
    r    = gp_results
    I_f  = r['I']['mu_fine']; H_f  = r['H']['mu_fine']
    dH_f = r['H']['dmu_fine']; dD_f = r['D']['dmu_fine']
    t_f  = r['I']['t_fine']

    delta_est, eta_est, xi_est = _estimate_cascade(I_f, H_f, dH_f, dD_f)

    # Step 3: mid-rise growth rate (robust to HMF plateau)
    lam = _growth_rate_midrise(I_f, t_f)
    print(f"  Step 3: lambda = {lam:.5f}  [mid-rise]")

    # Step 4: characteristic equation
    sigma_est = 0.20; gamma_est = 0.07
    beta_eff  = ((lam + sigma_est) * (lam + gamma_est + eta_est)) / sigma_est
    print(f"  Step 4: beta_eff = {beta_eff:.5f}")

    # Step 5: use weight-distribution moments as mu1/mu2 priors
    mu1_est  = float(mu1_prior)
    mu2_est  = float(mu2_prior)
    beta_est = float(np.clip(beta_eff * mu1_est / mu2_est, 1e-4, 0.3))
    print(f"  Step 5: beta = {beta_est:.5f},  mu1 = {mu1_est:.4f},  mu2 = {mu2_est:.2f}")

    theta0 = np.array([beta_est, sigma_est, gamma_est, eta_est,
                       xi_est, delta_est, mu1_est, mu2_est])
    return np.clip(theta0, bounds_lb, bounds_ub)
