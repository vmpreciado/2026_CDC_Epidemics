"""
generate_synthetic_data.py
==========================
Heterogeneous Mean-Field (HMF) SEIRHD simulator for the Chung-Lu network
validation (Section VI of the paper).

The HMF model groups nodes by unique integer weight value and integrates a
5K-dimensional ODE (K = number of unique weights).  Population-mean streams
I(t), H(t), D(t) are returned and optionally corrupted by Poisson noise.

This is the ground-truth simulator; the DCMF M = 2 pipeline approximates it.

Usage
-----
    python generate_synthetic_data.py

Outputs (saved to data/):
    hmf_simulation.npz   — arrays t, I_true, H_true, D_true,
                            I_noisy, H_noisy, D_noisy, w, mu1_true, mu2_true
"""

import numpy as np
from scipy.integrate import solve_ivp
from pathlib import Path
import time

# ------------------------------------------------------------------ #
#  Default configuration (matches Section VI of the paper)           #
# ------------------------------------------------------------------ #
TRUE_PHI = dict(beta=0.03, sigma=0.20, gamma=0.07,
                eta=0.03, xi=0.08, delta=0.01)

NEGBIN_MU  = 11.43
NEGBIN_R   = 20.0
N_NODES    = 10_000
T_MAX      = 180
DT_OBS     = 7
EPS_I_NET  = 3e-4
NOISE_N    = 50_000   # effective Poisson population

GRAPH_SEED = 42
NOISE_SEED = 99

OUT_DIR = Path(__file__).parent


# ------------------------------------------------------------------ #
#  Weight vector                                                      #
# ------------------------------------------------------------------ #
def negbin_weights(N, mu, r, seed=42):
    """
    Draw N expected-degree weights from NegBin(r, mu), clipped to [1, sqrt(W)].
    See model/chung_lu.py for full documentation.
    """
    rng = np.random.default_rng(seed)
    p   = r / (r + mu)
    w   = rng.negative_binomial(n=int(r), p=p, size=N).astype(float)
    w   = np.maximum(w, 1.0)
    for _ in range(50):
        W     = w.sum()
        w_new = np.clip(w, 1.0, np.sqrt(W))
        if np.allclose(w_new, w, atol=1e-10):
            break
        w = w_new
    return w


# ------------------------------------------------------------------ #
#  HMF simulator                                                      #
# ------------------------------------------------------------------ #
class HMF_SEIRHD:
    """
    Degree-stratified SEIRHD model on a Chung-Lu graph.

    State per degree class k: (S_k, E_k, I_k, H_k, D_k) in population fractions.
    Infection pressure: Theta(t) = sum_k f_k * w_k * I_k(t) / mu1

    This is the exact model that the DCMF M = 2 approximates via the
    log-normal closure s2(t) = (mu2/mu1) * s1(t).
    """

    def __init__(self, w_vector, phi):
        """
        Parameters
        ----------
        w_vector : 1-D array — expected-degree weights for N nodes
        phi      : dict with keys beta, sigma, gamma, eta, xi, delta
        """
        self.phi   = phi
        w_int      = np.round(w_vector).astype(int)
        unique_w, counts = np.unique(w_int, return_counts=True)
        self.w_vals = unique_w.astype(float)
        self.f_vals = counts / len(w_vector)
        self.K      = len(unique_w)
        self.mu1    = float(np.dot(self.f_vals, self.w_vals))
        self.mu2    = float(np.dot(self.f_vals, self.w_vals ** 2))

        self.beta  = phi['beta'];  self.sigma = phi['sigma']
        self.gamma = phi['gamma']; self.eta   = phi['eta']
        self.xi    = phi['xi'];    self.delta = phi['delta']

        print(f"  HMF groups K={self.K}  "
              f"mu1={self.mu1:.4f}  mu2={self.mu2:.4f}  "
              f"mu2/mu1={self.mu2/self.mu1:.3f}")

    def _rhs(self, t, y):
        K = self.K
        S = y[0*K:1*K]; E = y[1*K:2*K]
        I = y[2*K:3*K]; H = y[3*K:4*K]; D = y[4*K:5*K]
        Theta  = np.dot(self.f_vals * self.w_vals, I) / self.mu1
        force  = self.beta * self.w_vals * S * Theta
        dS = -force
        dE =  force - self.sigma * E
        dI =  self.sigma * E - (self.gamma + self.eta) * I
        dH =  self.eta * I - (self.xi + self.delta) * H
        dD =  self.delta * H
        return np.concatenate([dS, dE, dI, dH, dD])

    def simulate(self, T=180, epsilon_I=3e-4, dt_obs=7):
        """
        Run the HMF ODE and return population-mean output streams.

        Parameters
        ----------
        T         : float — final time (days)
        epsilon_I : float — initial infectious fraction (all classes uniform)
        dt_obs    : float — observation interval (days)

        Returns
        -------
        t_obs, I_pop, H_pop, D_pop : arrays of length ceil(T/dt_obs) + 1
        """
        K  = self.K
        y0 = np.concatenate([
            np.full(K, 1.0 - epsilon_I),
            np.zeros(K),
            np.full(K, epsilon_I),
            np.zeros(K),
            np.zeros(K),
        ])
        t_obs = np.arange(0, T + 1, dt_obs, dtype=float)
        print(f"  Integrating {5*K}-dim HMF ODE (K={K}) for T={T} days ...")
        t0  = time.time()
        sol = solve_ivp(self._rhs, (0.0, float(T)), y0,
                        t_eval=t_obs, method='RK45',
                        rtol=1e-8, atol=1e-10, dense_output=False)
        print(f"  HMF done in {time.time()-t0:.2f}s  ({sol.message})")
        y = sol.y
        f = self.f_vals[:, np.newaxis]
        I_pop = (f * y[2*K:3*K, :]).sum(axis=0)
        H_pop = (f * y[3*K:4*K, :]).sum(axis=0)
        D_pop = (f * y[4*K:5*K, :]).sum(axis=0)
        return sol.t, I_pop, H_pop, D_pop

    @staticmethod
    def add_poisson_noise(pop_size, *arrays, seed=42):
        """Corrupt each array with Poisson noise at effective population pop_size."""
        rng = np.random.default_rng(seed)
        return tuple(
            rng.poisson(np.maximum(a * pop_size, 0)) / pop_size
            for a in arrays
        )


# ------------------------------------------------------------------ #
#  Main                                                               #
# ------------------------------------------------------------------ #
def generate(save=True):
    """
    Generate the HMF simulation data used in Section VI.

    Returns
    -------
    dict with keys: t, I_true, H_true, D_true, I_noisy, H_noisy, D_noisy,
                    w, mu1_true, mu2_true, R0_true
    """
    print("Generating NegBin weight vector ...")
    w        = negbin_weights(N_NODES, NEGBIN_MU, NEGBIN_R, seed=GRAPH_SEED)
    hmf      = HMF_SEIRHD(w, TRUE_PHI)
    mu1_true = hmf.mu1
    mu2_true = hmf.mu2
    R0_true  = (TRUE_PHI['beta'] / (TRUE_PHI['gamma'] + TRUE_PHI['eta'])
                * mu2_true / mu1_true)
    print(f"  R0_true = {R0_true:.4f}")

    print("\nRunning HMF simulation ...")
    t_obs, I_true, H_true, D_true = hmf.simulate(
        T=T_MAX, epsilon_I=EPS_I_NET, dt_obs=DT_OBS)

    print(f"\nAdding Poisson noise (N_eff={NOISE_N:,}) ...")
    I_noisy, H_noisy, D_noisy = HMF_SEIRHD.add_poisson_noise(
        NOISE_N, I_true, H_true, D_true, seed=NOISE_SEED)
    I_noisy = np.maximum(I_noisy, 0.)
    H_noisy = np.maximum(H_noisy, 0.)
    D_noisy = np.maximum(D_noisy, 0.)

    data = dict(
        t=t_obs, I_true=I_true, H_true=H_true, D_true=D_true,
        I_noisy=I_noisy, H_noisy=H_noisy, D_noisy=D_noisy,
        w=w, mu1_true=mu1_true, mu2_true=mu2_true, R0_true=R0_true,
    )

    if save:
        out = OUT_DIR / 'hmf_simulation.npz'
        np.savez(out, **data)
        print(f"Saved {out}")

    return data


if __name__ == '__main__':
    generate(save=True)
