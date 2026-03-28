"""
gp_smoother.py
==============
Stage 1 of Algorithm 1: Gaussian Process denoising of the three
surveillance streams I(t), H(t), D(t).

Each stream is fitted independently with a Matern(nu=2.5) kernel
plus a WhiteKernel (observation noise).  The GP posterior mean and
variance are returned on both a fine grid (for warm-start and figures)
and at the observation times (as NLS targets and weights).
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel


def gp_denoise(t_obs, I_obs, H_obs, D_obs, n_restarts=5):
    """
    Fit a GP to each of the three surveillance streams.

    Parameters
    ----------
    t_obs      : array, shape (T,) — observation times (days)
    I_obs      : array, shape (T,) — infectious fraction (clipped >= 0)
    H_obs      : array, shape (T,) — hospitalised fraction
    D_obs      : array, shape (T,) — deceased fraction
    n_restarts : int — number of random restarts for hyperparameter optimisation

    Returns
    -------
    results : dict with keys 'I', 'H', 'D', each containing:
        t_fine   : array, shape (500,) — fine time grid
        mu_fine  : array, shape (500,) — GP posterior mean on fine grid
        var_fine : array, shape (500,) — GP posterior variance on fine grid
        dmu_fine : array, shape (500,) — finite-difference derivative of mu_fine
        mu_obs   : array, shape (T,)  — GP posterior mean at observation times
        var_obs  : array, shape (T,)  — GP posterior variance at observation times
        gp       : fitted GaussianProcessRegressor object
    """
    t_fine = np.linspace(t_obs[0], t_obs[-1], 500)
    results = {}

    for name, y in [('I', I_obs), ('H', H_obs), ('D', D_obs)]:
        print(f"  Fitting GP for stream {name}...")
        kernel = (ConstantKernel(1.0, (1e-4, 1e4))
                  * Matern(length_scale=20.0, nu=2.5)
                  + WhiteKernel(noise_level=1e-6))
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=0.0, normalize_y=True,
            n_restarts_optimizer=n_restarts,
        )
        gp.fit(t_obs[:, None], np.maximum(y, 0.0))

        mu_f, std_f = gp.predict(t_fine[:, None], return_std=True)
        mu_f = np.maximum(mu_f, 0.0)

        mu_o, std_o = gp.predict(t_obs[:, None], return_std=True)
        mu_o = np.maximum(mu_o, 0.0)

        dmu_f = np.gradient(mu_f, t_fine)

        results[name] = dict(
            t_fine=t_fine,
            mu_fine=mu_f,  var_fine=std_f ** 2,  dmu_fine=dmu_f,
            mu_obs=mu_o,   var_obs=std_o ** 2,
            gp=gp,
        )
        print(f"    Kernel: {gp.kernel_}")

    return results
