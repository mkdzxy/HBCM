"""
Head-to-head comparison and export for the R1.2 rebuttal.

Given a benchmark and the GNN summary from run_gnn_benchmark.evaluate_benchmark,
plus (optionally) HBCM's posterior coupling probabilities on the same data,
this produces:

  * a head-to-head table (AUC / AUPRC / TPR@FDR / ECE / Brier) scored on the
    SAME held-out test connections, so the comparison is apples-to-apples;
  * a reliability-curve figure (the calibration story that answers R1.2's
    "interpretability not quantified");
  * a .mat export of the GNN's per-connection scores + the test-connection
    mask, so the author can re-score with CompetingMethods.evaluateThresholdFree
    in MATLAB (identical code to every other method row) and drop HBCM's own
    numbers onto the same connections.

HBCM's probabilities are its posterior mean coupling P(w=1), i.e.
results.w_indicators_mean averaged over subjects and reduced to the upper
triangle. Pass them via hbcm_prob_full (an [N,N] or [N,N,S] array).
"""

import numpy as np
import metrics as M


def _upper(idx, arr):
    ii, jj = idx
    return arr[ii, jj]


def hbcm_probs_on_test(hbcm_prob_full, iu, test_pairs):
    """Reduce HBCM w_indicators_mean to one per-connection prob on the test
    pairs (averaged over subjects). Kept for the aggregated/shared-GT case."""
    p = np.asarray(hbcm_prob_full)
    if p.ndim == 3:                       # [N,N,S] or [S,N,N] -> average subjects
        if p.shape[0] != p.shape[1]:
            p = np.transpose(p, (1, 2, 0))
        p = p.mean(2)
    return _upper(iu, p)[test_pairs]


def hbcm_probs_aligned(hbcm_prob_full, iu, test_pairs, n_labels):
    """HBCM probabilities aligned to the GNN's test-label vector.

    Aggregated cells (shared GT): the GNN labels are one-per-connection, so we
    average HBCM over subjects -> [n_test].

    Per-subject cells: the GNN labels are stacked subject-major over the test
    connections ([n_test * S]), and each subject has its OWN coupling label.
    We therefore return HBCM's per-subject posterior at the test connections,
    stacked in the same subject-major order -> [n_test * S]. This mirrors what
    score_grid.m / evaluateThresholdFree do (each subject scored against its own
    w_true), rather than collapsing HBCM to a single per-connection value.
    """
    p = np.asarray(hbcm_prob_full)
    if p.ndim == 2:
        p = p[:, :, None]
    if p.shape[0] != p.shape[1]:          # [S,N,N] -> [N,N,S]
        p = np.transpose(p, (1, 2, 0))
    ii, jj = iu
    ti, tj = ii[test_pairs], jj[test_pairs]
    n_test = test_pairs.size
    S = p.shape[2]
    n_sub = max(1, n_labels // n_test)

    if n_sub == 1:                        # aggregated: one value per connection
        return p.mean(2)[ti, tj]
    if n_sub != S:
        # ordering can't be guaranteed; fall back to subject-mean tiled
        pc = p.mean(2)[ti, tj]
        return np.tile(pc, n_sub)
    out = np.empty(n_test * S)            # per-subject, subject-major
    for s in range(S):
        out[s * n_test:(s + 1) * n_test] = p[ti, tj, s]
    return out


def head_to_head(gnn_summary, hbcm_prob_full=None):
    """Build the comparison table. Uses the first seed's test split as the
    reference split; HBCM (label-free) is scored on those same test pairs."""
    ref = gnn_summary["runs"][0]
    iu = ref["iu"]
    test = ref["test"]
    labels = ref["test_labels"]

    rows = {}
    # GNN: mean over seeds already computed in the summary
    rows["GNN (supervised)"] = {
        "AUC": gnn_summary["AUC"], "AUPRC": gnn_summary["AUPRC"],
        "TPR@FDR": gnn_summary["TPR_at_FDR"],
        "ECE": gnn_summary["ECE_ts"], "Brier": gnn_summary["Brier_ts"],
        "labels": "required",
    }
    if hbcm_prob_full is not None:
        hp = hbcm_probs_aligned(hbcm_prob_full, iu, test, labels.size)
        rows["HBCM (unsupervised)"] = {
            "AUC": (M.auc_mann_whitney(hp, labels), 0.0),
            "AUPRC": (M.auprc(hp, labels), 0.0),
            "TPR@FDR": (M.tpr_at_fdr(hp, labels), 0.0),
            "ECE": (M.expected_calibration_error(hp, labels), 0.0),
            "Brier": (M.brier_score(hp, labels), 0.0),
            "labels": "none",
        }
    return rows, iu, test, labels


def print_table(rows):
    cols = ["AUC", "AUPRC", "TPR@FDR", "ECE", "Brier"]
    w = max(len(k) for k in rows) + 2
    hdr = " " * w + "".join(f"{c:>12}" for c in cols) + "   labels"
    print(hdr); print("-" * len(hdr))
    for name, r in rows.items():
        line = f"{name:<{w}}"
        for c in cols:
            m, s = r[c]
            line += f"{m:>7.3f}±{s:<4.3f}"
        line += f"   {r['labels']}"
        print(line)


def reliability_figure(gnn_summary, hbcm_prob_full=None, path="reliability.png", n_bins=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = gnn_summary["runs"][0]
    labels = ref["test_labels"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))

    # left: reliability curves
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for probs, lab, style in [
        (ref["test_prob"], f"GNN raw (ECE {M.expected_calibration_error(ref['test_prob'], labels):.3f})", "o-"),
        (ref["test_prob_ts"], f"GNN temp-scaled (ECE {M.expected_calibration_error(ref['test_prob_ts'], labels):.3f})", "s-"),
    ]:
        conf, acc, cnt = M.reliability_curve(probs, labels, n_bins)
        ok = cnt > 0
        ax[0].plot(conf[ok], acc[ok], style, label=lab, alpha=0.85)
    if hbcm_prob_full is not None:
        hp = hbcm_probs_aligned(hbcm_prob_full, ref["iu"], ref["test"], labels.size)
        conf, acc, cnt = M.reliability_curve(hp, labels, n_bins)
        ok = cnt > 0
        ax[0].plot(conf[ok], acc[ok], "^-",
                   label=f"HBCM posterior (ECE {M.expected_calibration_error(hp, labels):.3f})", alpha=0.85)
    ax[0].set_xlabel("predicted coupling probability")
    ax[0].set_ylabel("empirical coupling frequency")
    ax[0].set_title(f"Reliability — {gnn_summary['name']}")
    ax[0].legend(fontsize=8, loc="upper left")

    # right: label-budget curve
    fr = [b[0] for b in gnn_summary["budget"]]
    au = [b[2] for b in gnn_summary["budget"]]
    sd = [b[3] for b in gnn_summary["budget"]]
    ax[1].errorbar([f * 100 for f in fr], au, yerr=sd, marker="o", label="GNN (needs labels)")
    if hbcm_prob_full is not None:
        hp = hbcm_probs_aligned(hbcm_prob_full, ref["iu"], ref["test"], labels.size)
        h_auc = M.auc_mann_whitney(hp, labels)
        ax[1].axhline(h_auc, color="C3", ls="--", label=f"HBCM (0 labels, AUC {h_auc:.3f})")
    ax[1].set_xlabel("% of training connections labeled")
    ax[1].set_ylabel("test AUC")
    ax[1].set_title("Label efficiency")
    ax[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def export_gnn_scores(bench, gnn_summary, path):
    """Save per-connection GNN scores [N,N,S] + test mask for MATLAB re-scoring
    with CompetingMethods.evaluateThresholdFree. Handles both regimes:
    aggregated (one score per connection, broadcast over subjects) and
    per-subject (a score per (subject, connection))."""
    from scipy.io import savemat
    ref = gnn_summary["runs"][0]
    ii, jj = ref["iu"]
    N, S = bench.N, bench.S
    test = ref["test"]
    n_test = test.size
    probs = ref["test_prob"]
    n_sub = probs.size // n_test                 # 1 (aggregated) or S (per-subject)
    probs = probs.reshape(n_sub, n_test)         # subject-major (predict_pairs order)

    test_ii, test_jj = ii[test], jj[test]
    score_3d = np.full((N, N, S), np.nan)
    for s in range(S):
        row = probs[0] if n_sub == 1 else probs[s]
        score_3d[test_ii, test_jj, s] = row
        score_3d[test_jj, test_ii, s] = row

    test_mask = np.zeros((N, N), bool)
    test_mask[test_ii, test_jj] = True
    test_mask[test_jj, test_ii] = True

    savemat(path, {
        "gnn_scores": score_3d,          # [N,N,S] (NaN off test)
        "test_mask": test_mask,          # [N,N] logical
        "benchmark": bench.name,
        "note": "score with CompetingMethods.evaluateThresholdFree on test_mask connections",
    })
    return path