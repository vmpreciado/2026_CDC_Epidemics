"""
moment_closure.py
=================
Moment-closure utilities for the DCMF SEIRHD pipeline.

Log-normal closure (used in forward model):
    s2(t) = (mu2 / mu1) * s1(t)

Hankel matrix construction and SDP projection (Stage 4):
    Project (mu1, mu2) onto the feasible set {H2(mu) >> 0} where
        H2 = [[1,   mu1, mu2 ],
              [mu1, mu2, mu3 ],
              [mu2, mu3, mu4 ]]
    with mu3 and mu4 approximated by the log-normal closure:
        mu3 = mu2^2 / mu1
        mu4 = mu2^3 / mu1^2
"""

import numpy as np

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False


def lognormal_closure_s2(s1, mu1, mu2):
    """Return s2(t) = (mu2 / mu1) * s1(t)."""
    return (mu2 / mu1) * s1


def lognormal_higher_moments(mu1, mu2):
    """
    Approximate mu3 and mu4 from mu1 and mu2 via the log-normal closure.

        mu3 = mu2^2 / mu1
        mu4 = mu2^3 / mu1^2

    Parameters
    ----------
    mu1, mu2 : float — first and second moments

    Returns
    -------
    mu3, mu4 : float
    """
    mu3 = mu2 ** 2 / mu1
    mu4 = mu2 ** 3 / mu1 ** 2
    return mu3, mu4


def hankel_sdp_project(mu1, mu2):
    """
    Project (mu1, mu2) onto {H2(mu) >> 0} by solving a small SDP.

    The Hankel matrix is:
        H2 = [[1,   m1,  m2 ],
              [m1,  m2,  mu3],
              [m2,  mu3, mu4]]
    where mu3 = mu2^2 / mu1 and mu4 = mu2^3 / mu1^2 are fixed (log-normal).

    Parameters
    ----------
    mu1, mu2 : float — current moment estimates

    Returns
    -------
    (mu1_new, mu2_new) : float — projected values (or original if SDP fails)
    """
    if not HAS_CVXPY:
        return mu1, mu2

    mu3 = mu2 ** 2 / mu1
    mu4 = mu2 ** 3 / mu1 ** 2

    A0 = np.array([[1.0, 0.0, 0.0],
                   [0.0, 0.0, mu3],
                   [0.0, mu3, mu4]])
    A1 = np.array([[0.0, 1.0, 0.0],
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, 0.0]])
    A2 = np.array([[0.0, 0.0, 1.0],
                   [0.0, 1.0, 0.0],
                   [1.0, 0.0, 0.0]])

    try:
        m = cp.Variable(2)
        H2 = A0 + m[0] * A1 + m[1] * A2
        prob = cp.Problem(
            cp.Minimize(cp.sum_squares(m - np.array([mu1, mu2]))),
            [H2 >> 0, m[0] >= 1.0, m[1] >= m[0]],
        )
        prob.solve(solver=cp.SCS, verbose=False)
        if prob.status in ('optimal', 'optimal_inaccurate') and m.value is not None:
            return float(m.value[0]), float(m.value[1])
    except Exception:
        pass
    return mu1, mu2
