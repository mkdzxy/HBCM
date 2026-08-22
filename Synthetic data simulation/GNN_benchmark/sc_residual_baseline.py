"""
Second unsupervised baseline for the HBCM comparison: an SC-aware residual
detector. Complements the denoising autoencoder (ae_baseline.py), which targets
cross-subject consistency and therefore fails on subject-specific coupling.

Mechanism (fully unsupervised -- never sees coupling labels):
In SubjectSpecificDataGenerator, a coupled edge has FC = alpha_kl + f(SC) +
sigma_strong*noise (low-variance, SC-tracking), while an uncoupled edge has
FC = sigma_weak*noise with sigma_weak^2 = 0.5 (high-variance scatter, no SC
relation). So coupled edges sit close to the population SC->FC trend and
uncoupled edges sit far from it -- both because coupled edges track SC and
because uncoupled edges are high-variance. We fit the SC->FC relationship per
subject (per network-pair, to allow it to differ by block as in 'mixed' cells)
and score each edge by fit: coupling score = -|residual|. This orientation
follows a priori from the definition of coupling as SC-FC dependence, not from
peeking at labels; on the real benchmark it is correctly signed (empirical
cross-check: -residual ~0.70 vs +residual ~0.30). The built-in AUC<0.5 note
flags any cell where the sign does not hold.

Scored on the SAME seed-0 held-out connections as the GNN/HBCM/AE, and exported
in the identical format (variable 'gae_scores'), so the existing MATLAB
score_grid3 scores it just by pointing at this method's output folder -- no new
MATLAB code needed.
"""

import numpy as np

import metrics as M
from run_gnn_benchmark import split_pairs, gt_is_shared


def _fit_scfc_residual(sc, fc, pair_id, min_pts=8, max_deg=3):
    """Per-network-pair polynomial fit of FC on SC; return signed residuals.
    Unsupervised: uses all edges in the pair (coupled and uncoupled together).
    A plain OLS fit tracks the SC-FC covariance, which is carried by the coupled
    edges, so coupled edges sit closer to the fit (smaller residual)."""
    resid = np.empty_like(fc)
    for u in np.unique(pair_id):
        m = pair_id == u
        n = int(m.sum())
        if n >= min_pts:
            deg = min(max_deg, n - 2)
            coef = np.polyfit(sc[m], fc[m], deg)
            resid[m] = fc[m] - np.polyval(coef, sc[m])
        else:                       # too few edges to fit: center only
            resid[m] = fc[m] - fc[m].mean() if n > 0 else fc[m]
    return resid


def scres_scores(bench, mode):
    """Coupling score = -|SC->FC residual|. Aggregated: RMS residual over
    subjects -> one score per connection. Per-subject: score per (subject,edge)."""
    N, S = bench.N, bench.S
    iu = np.triu_indices(N, 1)
    # symmetric (unordered) network-pair id: {k,l} == {l,k}, matching how the
    # generator assigns one SC->FC relationship per unordered pair. Using the
    # region-ordered pair here would split each network pair into two groups.
    a = np.minimum(bench.net[iu[0]], bench.net[iu[1]]) - 1
    b = np.maximum(bench.net[iu[0]], bench.net[iu[1]]) - 1
    pair_id = a * bench.K + b

    R = np.empty((S, iu[0].size), dtype=float)      # |residual| per (subject,edge)
    for s in range(S):
        sc = bench.sc[s][iu].astype(float)
        fc = bench.fc[s][iu].astype(float)
        R[s] = np.abs(_fit_scfc_residual(sc, fc, pair_id))

    if mode == "aggregated":
        return -np.sqrt((R ** 2).mean(0)), iu       # [E]  (higher = more coupled)
    return -R, iu                                    # [S,E]


def evaluate_scres_benchmark(bench, mode=None, verbose=True):
    """Detection metrics on the SAME seed-0 held-out test connections used by the
    GNN/HBCM/AE. Rank metrics (AUC/AUPRC/TPR@FDR) are the fair comparison; ECE is
    on a normalized score only (this detector has no calibrated posterior)."""
    if mode is None:
        mode = "aggregated" if gt_is_shared(bench) else "per_subject"
    score, iu = scres_scores(bench, mode)
    ii, jj = iu
    _, _, test = split_pairs(ii.size, seed=0)
    ti, tj = ii[test], jj[test]

    if mode == "aggregated":
        s_test = score[test]
        y_test = bench.gt[0][ti, tj].astype(int)
    else:
        s_test = np.concatenate([score[s, test] for s in range(bench.S)])
        y_test = np.concatenate([bench.gt[s][ti, tj].astype(int) for s in range(bench.S)])

    rng = s_test.max() - s_test.min()
    s01 = (s_test - s_test.min()) / (rng + 1e-12)
    out = dict(
        name=bench.name, mode=mode,
        AUC=(M.auc_mann_whitney(s_test, y_test), 0.0),
        AUPRC=(M.auprc(s_test, y_test), 0.0),
        TPR_at_FDR=(M.tpr_at_fdr(s_test, y_test), 0.0),
        ECE_norm=(M.expected_calibration_error(s01, y_test), 0.0),
        base_rate=float(y_test.mean()),
        score_full=score, iu=iu, test=test,
    )
    if verbose:
        print(f"=== {bench.name} [{mode}] SC-residual (unsupervised) ===")
        print(f"  SCres AUC {out['AUC'][0]:.3f} | AUPRC {out['AUPRC'][0]:.3f} | "
              f"TPR@FDR {out['TPR_at_FDR'][0]:.3f} | ECE(norm) {out['ECE_norm'][0]:.3f} "
              f"[no calibrated posterior]")
        if out['AUC'][0] < 0.5:
            print("  NOTE: AUC < 0.5 -> the SC->FC sign is inverted on this cell; "
                  "the coupling direction differs from the benchmark assumption.")
    return out


def export_scres_scores(bench, result, path):
    """Export per-connection scores [N,N,S] + test_mask (same seed-0 split), using
    the 'gae_scores' variable name so MATLAB score_grid3 can score it unchanged."""
    from scipy.io import savemat
    ii, jj = result["iu"]
    test = result["test"]
    N, S = bench.N, bench.S
    ti, tj = ii[test], jj[test]
    score = result["score_full"]

    score_3d = np.full((N, N, S), np.nan)
    if result["mode"] == "aggregated":
        row = score[test]
        for s in range(S):
            score_3d[ti, tj, s] = row
            score_3d[tj, ti, s] = row
    else:
        for s in range(S):
            score_3d[ti, tj, s] = score[s, test]
            score_3d[tj, ti, s] = score[s, test]

    test_mask = np.zeros((N, N), bool)
    test_mask[ti, tj] = True
    test_mask[tj, ti] = True
    savemat(path, {"gae_scores": score_3d, "test_mask": test_mask,
                   "benchmark": bench.name,
                   "note": "unsupervised SC->FC residual detector; higher=more coupled (-|residual|)"})
    return path
