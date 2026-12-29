"""Toy illustration on synthetic data: the noise-lag trade-off of an EMA score
anchor in a soft binary routing tree.

Inspired by Fu et al., BRANCH-MoE: Balance-Aware Tree Routing for Large
Embedding Models (arXiv:2610.06725).

Every design choice here is the toy's own: a frozen depth-4 tree of random
linear node maps, Gaussian inputs whose mean is fixed or drifts on a circle,
soft routing masses (no top-k), one shared EMA decay alpha per run, and a sweep
over alpha. It does not reproduce any experiment or number from the paper.

Run from the repo root:  python3 src/run_demo.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 0
DIM = 8                      # input dimension
DEPTH = 4
N_INT = 2 ** DEPTH - 1       # internal nodes, heap order (root is 0)
N_LEAF = 2 ** DEPTH          # leaves are heap nodes N_INT .. 2*N_INT
TAU = 0.5                    # sigmoid temperature
BATCH = 64
STEPS = 6000
BURN = 1500                  # steps discarded before measuring
PERIOD = 500                 # steps per full turn of the drifting mean
AMP = 3.0                    # radius of the drifting input mean
N_REF = 4000                 # reference sample for expected leaf masses
REF_EVERY = 5                # how often leaf masses are measured
ALPHAS = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])


def sigmoid(z):
    """Numerically stable logistic function."""
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def cascade(scores, nu):
    """Soft mask cascade down the tree.

    scores: (n, N_INT) node scores for n inputs.
    nu: (K, N_INT) anchors, one row per alpha value.
    Returns arrival masses of shape (K, n, 2*N_INT+1) for every heap node.
    The root gets mass 1. Node j sends mass p to its right child and 1-p to
    its left child, with p = sigmoid((score - anchor) / TAU).
    """
    k, n = nu.shape[0], scores.shape[0]
    m = np.empty((k, n, 2 * N_INT + 1))
    m[:, :, 0] = 1.0
    for j in range(N_INT):
        p = sigmoid((scores[None, :, j] - nu[:, j, None]) / TAU)
        m[:, :, 2 * j + 2] = m[:, :, j] * p
        m[:, :, 2 * j + 1] = m[:, :, j] - m[:, :, 2 * j + 2]
    return m


def weighted_means(m, scores):
    """Arrival-weighted mean score at each internal node, shape (K, N_INT)."""
    w = m[:, :, :N_INT]
    return np.einsum("knj,nj->kj", w, scores) / np.maximum(w.sum(axis=1), 1e-12)


def mean_at(t, drift):
    """Input mean at step t. Fixed at AMP*e1, or rotating in the first two dims."""
    mu = np.zeros(DIM)
    ang = 2.0 * np.pi * t / PERIOD if drift else 0.0
    mu[0], mu[1] = AMP * np.cos(ang), AMP * np.sin(ang)
    return mu


def simulate(drift, w_mat, ref_noise_scores, seed):
    """Run all alpha values on one shared batch stream.

    Returns the root anchor RMS tracking error and the time-averaged minimum
    leaf mass times N_LEAF (1 means perfectly uniform), one value per alpha.
    """
    rng = np.random.default_rng(seed)
    k = len(ALPHAS)
    a = ALPHAS[:, None]
    # Anchors start at the exact arrival-weighted means at t = 0, set top down
    # so each node sees its ancestors' anchors. The no-anchor row stays at 0.
    ref_scores = mean_at(0, drift) @ w_mat + ref_noise_scores
    nu = np.zeros((k, N_INT))
    for j in range(N_INT):
        nu[:, j] = weighted_means(cascade(ref_scores, nu), ref_scores)[:, j]
    nu[ALPHAS == 0] = 0.0

    root_sq, n_root = np.zeros(k), 0
    min_leaf, n_leaf = np.zeros(k), 0
    for t in range(STEPS):
        mu = mean_at(t, drift)
        s = (mu + rng.standard_normal((BATCH, DIM))) @ w_mat
        if t >= BURN and t % REF_EVERY == 0:
            # Expected leaf masses under the current input distribution.
            ref_scores = mu @ w_mat + ref_noise_scores
            leaf = cascade(ref_scores, nu)[:, :, N_INT:].mean(axis=1)
            min_leaf += leaf.min(axis=1) * N_LEAF
            n_leaf += 1
        # EMA update with the mask-weighted batch mean (masks use old anchors).
        nu = (1.0 - a) * nu + a * weighted_means(cascade(s, nu), s)
        if t >= BURN:
            # At the root every input has mass 1, so the true mean is exact.
            root_sq += (nu[:, 0] - mu @ w_mat[:, 0]) ** 2
            n_root += 1
    return np.sqrt(root_sq / n_root), min_leaf / n_leaf


def root_theory(alpha, w0, drift):
    """Closed-form steady-state RMS error of the root anchor.

    Noise part: an EMA of i.i.d. batch means with variance sigma^2 has
    variance alpha*sigma^2/(2-alpha). Lag part: for a sinusoidal mean with
    amplitude A and frequency w, the EMA has gain H = alpha/(1-(1-alpha)e^{-iw}),
    so the mean squared lag is A^2 |1-H|^2 / 2.
    """
    noise = alpha * np.sum(w0 ** 2) / BATCH / (2.0 - alpha)
    if not drift:
        return np.sqrt(noise)
    amp = AMP * np.hypot(w0[0], w0[1])
    h = alpha / (1.0 - (1.0 - alpha) * np.exp(-2j * np.pi / PERIOD))
    return np.sqrt(noise + amp ** 2 * abs(1.0 - h) ** 2 / 2.0)


def main():
    rng = np.random.default_rng(SEED)
    w_mat = rng.standard_normal((DIM, N_INT)) / np.sqrt(DIM)
    z_ref = rng.standard_normal((N_REF, DIM))
    z_ref -= z_ref.mean(axis=0)
    ref_noise_scores = z_ref @ w_mat
    w0 = w_mat[:, 0]

    rmse_d, leaf_d = simulate(True, w_mat, ref_noise_scores, SEED + 1)
    rmse_s, leaf_s = simulate(False, w_mat, ref_noise_scores, SEED + 1)
    pos = ALPHAS > 0
    al = ALPHAS[pos]
    th_d = np.array([root_theory(x, w0, True) for x in al])
    th_s = np.array([root_theory(x, w0, False) for x in al])
    gap = max(np.max(np.abs(rmse_d[pos] / th_d - 1)),
              np.max(np.abs(rmse_s[pos] / th_s - 1)))
    ib = int(np.argmin(rmse_d[pos]))
    i0 = int(np.where(ALPHAS == 0)[0][0])
    leaf_d_pos, leaf_s_pos = leaf_d[pos], leaf_s[pos]

    results = {
        "alpha_best_drift": float(al[ib]),
        "root_rmse_best_drift": round(float(rmse_d[pos][ib]), 4),
        "root_theory_best_drift": round(float(th_d[ib]), 4),
        "max_rel_gap_sim_vs_theory": round(float(gap), 3),
        "root_rmse_alpha_min_drift": round(float(rmse_d[pos][0]), 4),
        "root_rmse_alpha_1_drift": round(float(rmse_d[pos][-1]), 4),
        "min_leaf_best_drift": round(float(leaf_d_pos[ib]), 3),
        "min_leaf_alpha_min_drift": round(float(leaf_d_pos[0]), 3),
        "min_leaf_no_anchor_drift": round(float(leaf_d[i0]), 3),
        "min_leaf_no_anchor_fixed": round(float(leaf_s[i0]), 3),
        "steps": STEPS,
        "batch": BATCH,
    }
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Toy EMA anchor sweep (synthetic data, depth-4 soft tree)")
    print("alpha   rootRMSE drift (theory)   rootRMSE fixed (theory)   minleaf drift  minleaf fixed")
    for i, x in enumerate(al):
        print(f"{x:5.3f}   {rmse_d[pos][i]:.4f} ({th_d[i]:.4f})        "
              f"{rmse_s[pos][i]:.4f} ({th_s[i]:.4f})        "
              f"{leaf_d_pos[i]:.3f}          {leaf_s_pos[i]:.3f}")
    print(f"no anchor: min leaf drift {leaf_d[i0]:.3f}, fixed {leaf_s[i0]:.3f}")
    print(f"best alpha under drift (root error): {al[ib]}")
    print(f"max relative gap, simulation vs closed form: {gap:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.5))
    ax1.loglog(al, th_d, "k-", label="closed form, drift")
    ax1.loglog(al, rmse_d[pos], "ko", label="simulated, drift")
    ax1.loglog(al, th_s, "k--", label="closed form, fixed mean")
    ax1.loglog(al, rmse_s[pos], "s", mfc="none", mec="0.4", label="simulated, fixed mean")
    ax1.set_xlabel("EMA decay alpha")
    ax1.set_ylabel("root anchor RMS tracking error")
    ax1.set_title("Noise vs lag at the root", fontsize=10)
    ax1.legend(fontsize=7)
    ax2.semilogx(al, leaf_d_pos, "ko-", label="EMA anchor, drift")
    ax2.semilogx(al, leaf_s_pos, "s--", color="0.4", mfc="none", label="EMA anchor, fixed mean")
    ax2.axhline(leaf_d[i0], color="k", ls=":", label="no anchor, drift")
    ax2.axhline(leaf_s[i0], color="0.5", ls="-.", label="no anchor, fixed mean")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("EMA decay alpha")
    ax2.set_ylabel("time-avg min leaf mass x 16 (1 = uniform)")
    ax2.set_title("Least-used leaf", fontsize=10)
    ax2.legend(fontsize=7)
    fig.suptitle("Toy EMA anchor sweep in a soft routing tree (synthetic data)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join("results", "figure.png"), dpi=120)
    print("wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
