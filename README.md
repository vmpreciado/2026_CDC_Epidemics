# Disentangling Epidemic Rates and Network Structure from Multi-Stream Surveillance Data

Code accompanying the paper:

> **Disentangling Epidemic Rates and Network Structure from Multi-Stream Surveillance Data**
> V. M. Preciado et al., *CDC 2026* (submitted).

This repository reproduces **Section VI** of the paper: synthetic validation of the four-stage SEIRHD-DCMF identification pipeline against a full Heterogeneous Mean-Field (HMF) simulator on a Chung-Lu random graph.

---

## Abstract

We propose a four-stage algorithm for jointly identifying epidemic rate parameters and network degree moments from three macroscopic surveillance streams — infectious, hospitalised, and deceased population fractions. The algorithm combines GP denoising, integral-based warm start, output-error NLS, and Hankel SDP projection. On a Chung-Lu random graph with NegBin(r=20, μ=11.43) expected-degree weights, all eight parameters are recovered within 7.6% and R₀ within 0.35%, despite the log-normal closure bias introduced by the M=2 DCMF approximation.

---

## Dependencies

```
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
scikit-learn>=1.3
cvxpy>=1.3
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Reproducing Section VI results

```bash
cd GitHubFiles
python experiments/run_validation.py
```

This will:
1. Draw a NegBin(r=20, μ=11.43) weight vector (N=10,000 nodes).
2. Integrate the 165-dimensional HMF SEIRHD ODE over 180 days.
3. Corrupt the output streams with Poisson noise (N_eff=50,000).
4. Run the four-stage DCMF identification pipeline.
5. Print a parameter recovery table.
6. Save three figures to `results/`.
7. Save numerical results to `results/network_validation_results.json`.

**Expected runtime:** ~5–10 minutes on a modern laptop.

---

## Repository structure

```
GitHubFiles/
├── README.md
├── requirements.txt
│
├── data/
│   └── generate_synthetic_data.py   # HMF_SEIRHD simulator; Poisson noise
│
├── model/
│   ├── dcmf.py                      # DCMF M=2 ODE RHS and forward model
│   ├── moment_closure.py            # log-normal closure; Hankel SDP projection
│   └── chung_lu.py                  # NegBinWeights; ChungLuGraph (for degree figure)
│
├── identification/
│   ├── gp_smoother.py               # Stage 1: GP denoising
│   ├── integral_warmstart.py        # Stage 2: integral-based warm start
│   ├── nls_solver.py                # Stage 3: output-error NLS (two-phase / multi-start)
│   └── pipeline.py                  # SEIRHDIdentifier, NetworkSEIRHDIdentifier
│
├── figures/
│   └── plot_validation.py           # fig_network_fit, fig_degree_dist, fig_network_sensitivity
│
├── experiments/
│   └── run_validation.py            # Full Section VI reproduction script
│
└── results/                         # Created automatically; figures and JSON saved here
```

---

## Key parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| β*        | 0.03  | Contact rate |
| σ*        | 0.20  | Incubation rate (latent period 5 days) |
| γ*        | 0.07  | Direct recovery rate |
| η*        | 0.03  | Hospitalisation rate |
| ξ*        | 0.08  | Hospital recovery rate |
| δ*        | 0.01  | Hospital death rate |
| N         | 10,000 | Number of nodes |
| NegBin r  | 20    | Dispersion (mild overdispersion) |
| NegBin μ  | 11.43 | Mean degree |
| N_eff     | 50,000 | Effective Poisson noise population |
| T         | 180 days | Simulation horizon |

Clinical priors (pinned during NLS): σ = 0.200, γ = 0.070.

---

## License

MIT License. Copyright (c) 2026 V. M. Preciado et al.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
