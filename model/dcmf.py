"""
dcmf.py
=======
Degree-Based Mean-Field (DCMF) SEIRHD ODE, truncated at order M = 2.

State vector z (9-dimensional):
    z = [s0, e0, i0, h0, d0, s1, e1, i1, h1]

where the subscript r denotes the r-th moment of the susceptible/exposed/
infectious/hospitalised distributions over the degree classes.

Log-normal closure:
    s2(t) = (mu2 / mu1) * s1(t)

Observables:
    I(t) = i0(t),   H(t) = h0(t),   D(t) = d0(t)

Initial conditions (homogeneous seed):
    s0(0) = 1 - eps_I - eps_H,   s1(0) = (1 - eps_I - eps_H) * mu1
    i0(0) = eps_I,                i1(0) = eps_I * mu1
    h0(0) = eps_H,                h1(0) = eps_H * mu1
    all others = 0
"""

import numpy as np
from scipy.integrate import solve_ivp

# Default initial-condition seeds (overridden in network validation)
EPS_I = 0.005
EPS_H = 0.001


def rhs(t, z, beta, sigma, gamma, eta, xi, delta, mu1, mu2):
    """
    DCMF SEIRHD M = 2 right-hand side.

    Parameters
    ----------
    t                : float — current time (not used explicitly; autonomous ODE)
    z                : array-like, length 9
    beta, sigma, ... : epidemic parameters
    mu1, mu2         : first and second moments of the expected-degree distribution

    Returns
    -------
    list of length 9 — dz/dt
    """
    s0, e0, i0, h0, d0, s1, e1, i1, h1 = z
    s2 = (mu2 / mu1) * s1        # log-normal closure
    Th = i1 / mu1                # effective infection pressure

    ds0 = -beta * Th * s1
    de0 =  beta * Th * s1 - sigma * e0
    di0 =  sigma * e0 - (gamma + eta) * i0
    dh0 =  eta * i0 - (xi + delta) * h0
    dd0 =  delta * h0

    ds1 = -beta * Th * s2
    de1 =  beta * Th * s2 - sigma * e1
    di1 =  sigma * e1 - (gamma + eta) * i1
    dh1 =  eta * i1 - (xi + delta) * h1

    return [ds0, de0, di0, dh0, dd0, ds1, de1, di1, dh1]


def forward_model(theta, t_eval, eps_I=None, eps_H=None):
    """
    Integrate the DCMF SEIRHD ODE and return the three observable streams.

    Parameters
    ----------
    theta  : array-like, length 8
             [beta, sigma, gamma, eta, xi, delta, mu1, mu2]
    t_eval : array — time points at which to return the solution
    eps_I  : float or None — initial infectious fraction (default: module EPS_I)
    eps_H  : float or None — initial hospitalised fraction (default: module EPS_H)

    Returns
    -------
    (I, H, D) : tuple of arrays aligned to t_eval, or None on failure.
    """
    if eps_I is None:
        eps_I = EPS_I
    if eps_H is None:
        eps_H = EPS_H

    beta, sigma, gamma, eta, xi, delta, mu1, mu2 = theta
    if mu1 <= 0 or mu2 < mu1 or beta <= 0 or sigma <= 0:
        return None

    z0 = [
        (1 - eps_I - eps_H),
        0.0,
        eps_I,
        eps_H,
        0.0,
        (1 - eps_I - eps_H) * mu1,
        0.0,
        eps_I * mu1,
        eps_H * mu1,
    ]
    try:
        sol = solve_ivp(
            rhs, (t_eval[0], t_eval[-1]), z0,
            args=(beta, sigma, gamma, eta, xi, delta, mu1, mu2),
            t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10,
        )
        if not sol.success:
            return None
        s0, e0, i0, h0, d0, s1, e1, i1, h1 = sol.y
        return i0, h0, d0
    except Exception:
        return None
