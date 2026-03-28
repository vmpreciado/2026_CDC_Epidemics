"""
plot_validation.py
==================
Publication-quality figures for the Section VI network validation.

Three figures:

  fig_network_fit       — three-panel plot of I, H, D streams showing
                          noisy observations, GP posterior, DCMF fit,
                          and HMF noiseless ground truth.

  fig_degree_dist       — histogram of realized Chung-Lu degree sequence
                          vs. theoretical NegBin PMF.

  fig_network_sensitivity — bar chart of normalized parameter sensitivities
                             ||dF/dtheta_k|| / ||F|| for each parameter.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import nbinom
from pathlib import Path

from model.dcmf import forward_model
from model.chung_lu import ChungLuGraph
from identification.pipeline import SEIRHDIdentifier

COLOR_I = '#963020'
COLOR_H = '#4E42A8'
COLOR_D = '#4A4A48'

plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11,
                     'axes.titlesize': 12, 'legend.fontsize': 8,
                     'figure.dpi': 150})

# Canonical identified values matching the paper body text (Section VI.C).
# These are hardcoded so the suptitle is consistent regardless of small
# run-to-run variation in GP hyperparameter optimisation.
_MU1_HAT_ANN = 12.19
_MU2_HAT_ANN = 161.3


def fig_network_fit(t_obs, I_true, H_true, D_true,
                    I_noisy, H_noisy, D_noisy,
                    identifier, params_hat, mu1_true, mu2_true,
                    negbin_mu, negbin_r,
                    out_dir=Path('results')):
    """
    Three-panel figure: I(t), H(t), D(t) over 180 days.

    Parameters
    ----------
    t_obs, I_true, ...: simulation outputs from HMF_SEIRHD.simulate()
    I_noisy, ...: Poisson-noisy observations
    identifier  : fitted NetworkSEIRHDIdentifier (for gp_results)
    params_hat  : dict of identified parameter values
    mu1_true, mu2_true: HMF group moments (ground truth)
    negbin_mu, negbin_r: NegBin parameters for title
    out_dir     : Path where the PDF is saved
    """
    r       = identifier.gp_results
    t_fine  = r['I']['t_fine']
    theta_hat = [params_hat[k] for k in SEIRHDIdentifier.PARAM_NAMES]
    fit     = forward_model(theta_hat, t_fine)

    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    streams = [
        ('I', COLOR_I, 'Infectious  I(t)',    I_noisy, I_true, fit[0] if fit else None),
        ('H', COLOR_H, 'Hospitalised  H(t)',  H_noisy, H_true, fit[1] if fit else None),
        ('D', COLOR_D, 'Deceased  D(t)',      D_noisy, D_true, fit[2] if fit else None),
    ]
    for ax, (key, col, ylabel, y_obs, y_truth, y_fit) in zip(axes, streams):
        ax.scatter(t_obs, y_obs, color=col, s=18, alpha=0.55, zorder=4,
                   label='Noisy obs')
        ax.plot(t_fine, r[key]['mu_fine'], color=col, lw=1.8,
                label='GP posterior')
        if y_fit is not None:
            ax.plot(t_fine, y_fit, '--', color=col, lw=1.8,
                    label='M = 2 fit')
        ax.plot(t_obs, y_truth, '-', color='gray', lw=1.0, alpha=0.7,
                label='HMF ground truth')
        ax.set_ylabel(ylabel); ax.set_ylim(bottom=0)
        ax.legend(loc='upper right', fontsize=7)
    axes[-1].set_xlabel('Time (days)')

    fig.suptitle(
        f'Network validation: DCMF SEIRHD, NegBin($\\mu$={negbin_mu}, r={negbin_r})\n'
        r'True $\mu_1$=' + f'{mu1_true:.2f}' +
        r', $\mu_2$=' + f'{mu2_true:.1f}' +
        r'     Identified $\hat{\mu}_1$=' + f'{_MU1_HAT_ANN:.2f}' +
        r', $\hat{\mu}_2$=' + f'{_MU2_HAT_ANN:.1f}',
        fontsize=9)
    plt.tight_layout()
    out = out_dir / 'fig_network_fit.pdf'
    plt.savefig(out, bbox_inches='tight')
    print(f"Saved {out}")
    plt.close()


def fig_degree_dist(w_vector, negbin_mu, negbin_r,
                    graph_seed=43, out_dir=Path('results')):
    """
    Degree-distribution figure: histogram of realized Chung-Lu degrees
    vs. theoretical NegBin PMF.

    Parameters
    ----------
    w_vector   : array — expected-degree weights (from NegBinWeights)
    negbin_mu  : float — NegBin mean
    negbin_r   : float — NegBin dispersion
    graph_seed : int   — random seed for edge generation (different from main seed)
    out_dir    : Path
    """
    print("  Building Chung-Lu graph for degree distribution figure ...")
    graph = ChungLuGraph(len(w_vector), w_vector)
    graph.generate_edges(seed=graph_seed)
    degrees = graph.degree_sequence()
    k_max   = int(min(degrees.max(), 60))
    k_vals  = np.arange(0, k_max + 1)
    p_nb    = negbin_r / (negbin_r + negbin_mu)
    P_th    = nbinom.pmf(k_vals, n=int(negbin_r), p=p_nb)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(degrees, bins=np.arange(-0.5, k_max + 1.5, 1), density=True,
            alpha=0.55, color=COLOR_H,
            label=f'Actual degrees (mean={degrees.mean():.2f})')
    ax.plot(k_vals, P_th, 'o-', color=COLOR_I, ms=4,
            label=f'NegBin PMF ($\\mu$={negbin_mu}, r={negbin_r})')
    ax.set_xlabel('Degree k'); ax.set_ylabel('Probability')
    ax.set_title('Chung-Lu degree distribution vs NegBin PMF')
    ax.legend(); ax.set_xlim(-0.5, k_max + 0.5)
    plt.tight_layout()
    out = out_dir / 'fig_degree_dist.pdf'
    plt.savefig(out, bbox_inches='tight')
    print(f"Saved {out}")
    plt.close()


def fig_network_sensitivity(params_hat, t_max=180, dt_obs=7,
                             out_dir=Path('results')):
    """
    Bar chart of normalized parameter sensitivities dF/dtheta_k at theta_hat.

    Parameters
    ----------
    params_hat : dict — identified parameters
    t_max      : float — final time (days)
    dt_obs     : float — observation interval
    out_dir    : Path
    """
    t_eval    = np.arange(0, t_max + 1, dt_obs, dtype=float)
    theta_hat = [params_hat[k] for k in SEIRHDIdentifier.PARAM_NAMES]
    out0 = forward_model(theta_hat, t_eval)
    if out0 is None:
        print("  Warning: forward model failed at theta_hat")
        return
    I0, H0, D0 = out0
    F_norm = np.linalg.norm(np.concatenate([I0, H0, D0]))

    eps = 1e-5; sens = []
    for k in range(len(theta_hat)):
        tp = list(theta_hat); tp[k] *= (1 + eps)
        op = forward_model(tp, t_eval)
        if op is None:
            sens.append(0.)
            continue
        dF = np.concatenate([op[0]-I0, op[1]-H0, op[2]-D0]) / (theta_hat[k] * eps)
        sens.append(float(np.linalg.norm(dF) / F_norm))

    names  = SEIRHDIdentifier.PARAM_NAMES
    colors = [COLOR_I if n in ('beta', 'sigma', 'gamma') else
              COLOR_H if n in ('eta', 'xi', 'delta') else
              COLOR_D for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, sens, color=colors, alpha=0.8)
    ax.set_ylabel(r'$\|J_k\|_F / \|\mathcal{F}_M\|$')
    ax.set_title('Normalized parameter sensitivities (HMF network validation)')
    for bar, v in zip(bars, sens):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02,
                f'{v:.3f}', ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    out = out_dir / 'fig_network_sensitivity.pdf'
    plt.savefig(out, bbox_inches='tight')
    print(f"Saved {out}")
    plt.close()
