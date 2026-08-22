"""
Metrics for the GNN-vs-HBCM comparison.

Two families:

1. Ranking metrics that mirror CompetingMethods.evaluateThresholdFree
   (AUC via Mann-Whitney U, AUPRC via average precision, TPR at a target
   FDR). The MATLAB method is verified against sklearn to 1e-16, so these
   Python versions are validated against sklearn here; matching sklearn
   therefore means matching the paper's official scorer. For the final
   table the author re-scores the exported GNN scores with the MATLAB
   method so every row uses identical code.

2. Calibration metrics (ECE, Brier, reliability curve) -- the axis on
   which the Bayesian posterior is expected to beat a softmax classifier,
   and the quantitative answer to R1.2's "interpretability not quantified".
   These are NOT in evaluateThresholdFree; they are new for this rebuttal.
"""

import numpy as np


# --------------------------------------------------------------------------
# ranking metrics (mirror evaluateThresholdFree)
# --------------------------------------------------------------------------
def auc_mann_whitney(scores, labels):
    """AUC via the Mann-Whitney U statistic with average ranks for ties.
    Identical construction to evaluateThresholdFree."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(int)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = _tied_ranks(scores)
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auprc(scores, labels):
    """Average-precision estimator of area under precision-recall."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(int)
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(labels.sum()), 1)
    # average precision = sum over threshold points of (R_k - R_{k-1}) * P_k
    rprev = 0.0
    ap = 0.0
    for k in range(len(y)):
        ap += (recall[k] - rprev) * precision[k]
        rprev = recall[k]
    return ap


def tpr_at_fdr(scores, labels, target_fdr=0.10):
    """Recall at the most permissive threshold whose FDR <= target_fdr."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(int)
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    fdr = fp / np.maximum(tp + fp, 1)
    npos = max(int(labels.sum()), 1)
    ok = np.where(fdr <= target_fdr)[0]
    if ok.size == 0:
        return 0.0
    return tp[ok.max()] / npos


def _tied_ranks(x):
    """Average ranks (1-based), ties share the mean rank. Matches MATLAB."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0  # 1-based average rank
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def ranking_report(scores, labels, target_fdr=0.10):
    labels = np.asarray(labels).astype(int)
    return {
        "AUC": auc_mann_whitney(scores, labels),
        "AUPRC": auprc(scores, labels),
        "TPR_at_FDR": tpr_at_fdr(scores, labels, target_fdr),
        "target_fdr": target_fdr,
        "n_pos": int(labels.sum()),
        "n_neg": int((labels == 0).sum()),
        "base_rate": float(labels.mean()),
    }


# --------------------------------------------------------------------------
# calibration metrics (new; the interpretability axis)
# --------------------------------------------------------------------------
def expected_calibration_error(probs, labels, n_bins=10):
    """ECE with equal-width bins. Lower is better; 0 = perfectly calibrated."""
    probs = np.asarray(probs, float)
    labels = np.asarray(labels).astype(int)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        sel = (probs > lo) & (probs <= hi) if b > 0 else (probs >= lo) & (probs <= hi)
        if sel.sum() == 0:
            continue
        conf = probs[sel].mean()
        acc = labels[sel].mean()
        ece += (sel.sum() / n) * abs(acc - conf)
    return ece


def brier_score(probs, labels):
    probs = np.asarray(probs, float)
    labels = np.asarray(labels).astype(float)
    return float(np.mean((probs - labels) ** 2))


def reliability_curve(probs, labels, n_bins=10):
    """Return (bin_confidence, bin_accuracy, bin_count) for a reliability plot."""
    probs = np.asarray(probs, float)
    labels = np.asarray(labels).astype(int)
    edges = np.linspace(0, 1, n_bins + 1)
    conf, acc, cnt = [], [], []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        sel = (probs > lo) & (probs <= hi) if b > 0 else (probs >= lo) & (probs <= hi)
        if sel.sum() == 0:
            conf.append(np.nan); acc.append(np.nan); cnt.append(0); continue
        conf.append(probs[sel].mean())
        acc.append(labels[sel].mean())
        cnt.append(int(sel.sum()))
    return np.array(conf), np.array(acc), np.array(cnt)


def calibration_report(probs, labels, n_bins=10):
    return {
        "ECE": expected_calibration_error(probs, labels, n_bins),
        "Brier": brier_score(probs, labels),
    }
