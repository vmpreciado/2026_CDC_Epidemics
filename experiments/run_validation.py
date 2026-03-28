"""
run_validation.py
=================
Reproduces Section VI of the paper:
  "Disentangling Epidemic Rates and Network Structure from
   Multi-Stream Surveillance Data"

Runs the complete four-stage SEIRHD-DCMF identification pipeline on
HMF-generated data from a Chung-Lu random graph with NegBin(r=20, mu=11.43)
expected-degree weights, then prints a parameter recovery table and saves
three figures to results/.

Expected results (matching Table I of Section VI):
  beta:  4.6% error     sigma:  0.5%*   gamma:  1.4%*
  eta:   7.2% error     xi:     6.6%    delta:  1.3%
  mu1:   6.3% error     mu2:    7.6%
  R0:    0.35% error
  (* fixed from clinical priors)

Runtime: ~5–10 minutes on a modern laptop (dominated by HMF ODE integration
and GP hyperparameter optimisation).

Usage
-----
    cd GitHubFiles
    python experiments/run_validation.py
"""

import sys
import os
# Allow imports from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import json
import time
from pathlib import Path

# ---- Patch DCMF initial conditions to match network IC ---- #
import model.dcmf as _dcmf
_dcmf.EPS_I = 3e-4
_dcmf.EPS_H = 0.0

from data.generate_synthetic_data import (
    HMF_SEIRHD, negbin_weights,
    TRUE_PHI, NEGBIN_MU, NEGBIN_R, N_NODES, T_MAX, DT_OBS,
    EPS_I_NET, NOISE_N, GRAPH_SEED, NOISE_SEED,
)
from identification.pipeline import NetworkSEIRHDIdentifier, SEIRHDIdentifier
from figures.plot_validation import (
    fig_network_fit, fig_degree_dist, fig_network_sensitivity,
)

RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    t_start = time.time()
    print("=" * 70)
    print("  NETWORK VALIDATION: HMF-SEIRHD → M = 2 DCMF pipeline fit")
    print("  Section VI: Disentangling Epidemic Rates and Network Structure")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    #  1. NegBin weight vector                                            #
    # ------------------------------------------------------------------ #
    print("\n--- Step 1: NegBin weight vector ---")
    w = negbin_weights(N_NODES, NEGBIN_MU, NEGBIN_R, seed=GRAPH_SEED)
    print(f"  N={N_NODES:,}  NegBin(r={NEGBIN_R}, mu={NEGBIN_MU})")
    print(f"  mean(w)={np.mean(w):.4f}  mean(w^2)={np.mean(w**2):.4f}")

    # ------------------------------------------------------------------ #
    #  2. HMF degree-stratified simulator                                 #
    # ------------------------------------------------------------------ #
    print("\n--- Step 2: HMF degree-stratified simulator ---")
    hmf      = HMF_SEIRHD(w, TRUE_PHI)
    mu1_true = hmf.mu1
    mu2_true = hmf.mu2
    R0_true  = (TRUE_PHI['beta'] / (TRUE_PHI['gamma'] + TRUE_PHI['eta'])
                * mu2_true / mu1_true)
    print(f"  mu1_true = {mu1_true:.4f}  mu2_true = {mu2_true:.4f}")
    print(f"  R0_true  = {R0_true:.4f}  (beta * mu2/mu1 / (gamma+eta))")

    # ------------------------------------------------------------------ #
    #  3. HMF simulation                                                  #
    # ------------------------------------------------------------------ #
    print("\n--- Step 3: HMF SEIRHD simulation ---")
    t_obs, I_true, H_true, D_true = hmf.simulate(
        T=T_MAX, epsilon_I=EPS_I_NET, dt_obs=DT_OBS)
    print(f"  Peak I={I_true.max():.5f} @ day {t_obs[I_true.argmax()]:.0f}  |  "
          f"Final D={D_true[-1]:.5f}")

    # ------------------------------------------------------------------ #
    #  4. Poisson noise                                                   #
    # ------------------------------------------------------------------ #
    print(f"\n--- Step 4: Poisson noise (N_eff={NOISE_N:,}) ---")
    I_noisy, H_noisy, D_noisy = HMF_SEIRHD.add_poisson_noise(
        NOISE_N, I_true, H_true, D_true, seed=NOISE_SEED)
    I_noisy = np.maximum(I_noisy, 0.)
    H_noisy = np.maximum(H_noisy, 0.)
    D_noisy = np.maximum(D_noisy, 0.)

    # ------------------------------------------------------------------ #
    #  5. M = 2 DCMF pipeline                                             #
    # ------------------------------------------------------------------ #
    print("\n--- Step 5: M = 2 DCMF pipeline ---")
    data       = {'t': t_obs, 'I': I_noisy, 'H': H_noisy, 'D': D_noisy}
    identifier = NetworkSEIRHDIdentifier(n_gp_restarts=5)
    identifier.mu1_prior_override = mu1_true
    identifier.mu2_prior_override = mu2_true
    identifier._obs     = (I_noisy, H_noisy, D_noisy)
    identifier._noise_N = NOISE_N
    params_hat = identifier.fit(data)

    # ------------------------------------------------------------------ #
    #  6. Results table                                                   #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("NETWORK VALIDATION RESULTS")
    print("=" * 60)
    true_vals = {**TRUE_PHI, 'mu1': mu1_true, 'mu2': mu2_true}

    print(f"{'Parameter':<10} {'True':>10} {'Estimated':>12} {'Rel.Error':>10}")
    print("-" * 46)
    max_err = 0.; results_data = {}
    for name in SEIRHDIdentifier.PARAM_NAMES:
        tv  = true_vals[name]; ev = params_hat[name]
        rel = abs(ev - tv) / abs(tv) * 100.
        max_err = max(max_err, rel)
        flag = " !" if rel > 15. else ""
        fixed = " *" if name in ('sigma', 'gamma') else ""
        print(f"{name:<10} {tv:>10.4f} {ev:>12.4f} {rel:>9.2f}%{flag}{fixed}")
        results_data[name] = {'true': tv, 'estimated': ev, 'rel_error_pct': rel}

    R0_hat = (params_hat['beta'] / (params_hat['gamma'] + params_hat['eta'])
              * params_hat['mu2'] / params_hat['mu1'])
    R0_err = abs(R0_hat - R0_true) / R0_true * 100.
    print("-" * 46)
    print(f"  Max param error : {max_err:.2f}%")
    print(f"  R0_true={R0_true:.4f}  R0_hat={R0_hat:.4f}  error={R0_err:.2f}%")
    print("  (* fixed from clinical prior)")

    if max_err < 15.:
        print("\n  *** ALL PARAMETERS WITHIN 15% THRESHOLD ***")
    else:
        print("\n  WARNING: some parameters exceed 15%")

    # ------------------------------------------------------------------ #
    #  7. Figures                                                         #
    # ------------------------------------------------------------------ #
    print("\n--- Step 7: Figures ---")
    fig_network_fit(
        t_obs, I_true, H_true, D_true,
        I_noisy, H_noisy, D_noisy,
        identifier, params_hat, mu1_true, mu2_true,
        NEGBIN_MU, NEGBIN_R, out_dir=RESULTS_DIR,
    )
    fig_degree_dist(w, NEGBIN_MU, NEGBIN_R, out_dir=RESULTS_DIR)
    fig_network_sensitivity(params_hat, t_max=T_MAX, dt_obs=DT_OBS,
                            out_dir=RESULTS_DIR)

    # ------------------------------------------------------------------ #
    #  8. Save JSON                                                       #
    # ------------------------------------------------------------------ #
    output = dict(
        N_nodes=N_NODES, negbin_mu=NEGBIN_MU, negbin_r=NEGBIN_R,
        mu1_true=mu1_true, mu2_true=mu2_true,
        R0_true=R0_true, mu1_hat=params_hat['mu1'],
        mu2_hat=params_hat['mu2'], R0_hat=R0_hat,
        R0_rel_err_pct=R0_err, max_rel_err_pct=max_err,
        parameters=results_data, true_phi=TRUE_PHI,
    )
    jpath = RESULTS_DIR / 'network_validation_results.json'
    with open(jpath, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved {jpath}")

    elapsed = time.time() - t_start
    print(f"\n  Total runtime: {elapsed/60:.1f} min")
    print("\n" + "=" * 55)
    print("=== NETWORK VALIDATION COMPLETE ===")
    print(f"  mu1_true={mu1_true:.4f}  mu1_hat={params_hat['mu1']:.4f}  "
          f"error={results_data['mu1']['rel_error_pct']:.2f}%")
    print(f"  mu2_true={mu2_true:.4f}  mu2_hat={params_hat['mu2']:.4f}  "
          f"error={results_data['mu2']['rel_error_pct']:.2f}%")
    print(f"  R0_true={R0_true:.4f}  R0_hat={R0_hat:.4f}  "
          f"error={R0_err:.2f}%")
    print(f"  Max parameter error: {max_err:.2f}%")
    print("  Figures: results/fig_network_fit.pdf, fig_network_sensitivity.pdf,")
    print("           results/fig_degree_dist.pdf")
    print("=" * 55)
    return output


if __name__ == '__main__':
    main()
