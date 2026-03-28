"""
chung_lu.py
===========
Chung-Lu random graph utilities for the SEIRHD network validation.

Provides:
  - NegBinWeights: draw N expected-degree weights from NegBin(r, mu),
    clipped to satisfy the Chung-Lu edge-probability constraint w_i*w_j/W <= 1.
  - ChungLuGraph: generate a sparse Chung-Lu random graph adjacency matrix
    (used for the degree-distribution figure only; the HMF ODE does not
    require an explicit edge list).

Reference: Chung & Lu, 2002 (PNAS); Mossong et al., 2008 (POLYMOD).
"""

import numpy as np
import scipy.sparse as sp


def NegBinWeights(N, mu, r, seed=42):
    """
    Draw N expected-degree weights from NegBin(r, mu), clipped to [1, sqrt(W)].

    Parameters
    ----------
    N    : int    — number of nodes
    mu   : float  — NegBin mean (target mean degree)
    r    : float  — NegBin dispersion parameter (r -> inf recovers Poisson)
    seed : int    — random seed

    Returns
    -------
    w : ndarray, shape (N,), dtype float
        Weight vector satisfying w_i * w_j / W <= 1 for all i, j.
    """
    rng = np.random.default_rng(seed)
    p   = r / (r + mu)
    w   = rng.negative_binomial(n=int(r), p=p, size=N).astype(float)
    w   = np.maximum(w, 1.0)
    # Iterative clipping to enforce Chung-Lu constraint
    for _ in range(50):
        W     = w.sum()
        w_new = np.clip(w, 1.0, np.sqrt(W))
        if np.allclose(w_new, w, atol=1e-10):
            break
        w = w_new
    return w


class ChungLuGraph:
    """
    Sparse Chung-Lu random graph on N nodes with expected-degree vector w.

    Each undirected edge (i, j) is included independently with probability
        p_{ij} = min(w_i * w_j / W, 1),   W = sum_i w_i.

    Used only for the degree-distribution figure; the HMF dynamics use only
    the frequency vector f_k = |{i : w_i = k}| / N.
    """

    def __init__(self, N, w):
        self.N = N
        self.w = np.asarray(w, dtype=float)
        self.W = self.w.sum()
        self.A = None

    def generate_edges(self, seed=42):
        """
        Generate the adjacency matrix (CSR format) via chunk-wise Bernoulli sampling.

        Returns
        -------
        A : scipy.sparse.csr_matrix, shape (N, N), symmetric, zero diagonal
        """
        rng = np.random.default_rng(seed)
        N, w, W = self.N, self.w, self.W
        all_rows, all_cols = [], []
        chunk = 200
        for i_start in range(0, N, chunk):
            i_end  = min(i_start + chunk, N)
            batch  = np.arange(i_start, i_end)
            j_vals = np.arange(i_start + 1, N)
            if not len(j_vals):
                continue
            probs = np.minimum(
                np.outer(w[batch], w[j_vals]) / W
                * (j_vals[np.newaxis, :] > batch[:, np.newaxis]),
                1.0,
            )
            ki, mi = np.where(rng.random(probs.shape) < probs)
            if len(ki):
                all_rows.append(batch[ki].astype(np.int32))
                all_cols.append(j_vals[mi].astype(np.int32))
        rows = np.concatenate(all_rows) if all_rows else np.array([], np.int32)
        cols = np.concatenate(all_cols) if all_cols else np.array([], np.int32)
        r_all = np.concatenate([rows, cols])
        c_all = np.concatenate([cols, rows])
        self.A = sp.csr_matrix(
            (np.ones(len(r_all)), (r_all, c_all)), shape=(N, N)
        )
        return self.A

    def degree_sequence(self):
        """Return the degree of each node (requires generate_edges to be called first)."""
        return np.asarray(self.A.sum(axis=1)).flatten()
