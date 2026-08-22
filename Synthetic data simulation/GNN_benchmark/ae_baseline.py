"""
Unsupervised deep baseline for the HBCM comparison (answers "why not compare
against unsupervised deep learning?").

Design rationale (validated empirically): in this benchmark, whether an edge is
coupled is INDEPENDENT of graph structure (within- and between-network edges are
coupled at the same rate). A structural graph autoencoder that predicts edges
from node/network embeddings therefore has no signal to exploit (~0.54 AUC). The
signal is CROSS-SUBJECT CONSISTENCY: coupled edges carry a reproducible FC signal
across subjects, uncoupled edges are per-subject noise. A denoising autoencoder
with a bottleneck captures exactly this -- it reconstructs the shared low-rank
structure and shrinks per-subject noise -- so the reconstructed (denoised) FC
magnitude is the coupling score. This is a recognized unsupervised architecture
and, unlike the structural GAE, its inductive bias matches the task.

Crucially UNSUPERVISED: the model never sees coupling labels. It trains only on
observed FC. For a fair, comparable evaluation it is scored on the SAME held-out
test connections as the supervised GNN and HBCM (via the same seed-0 split), and
its per-connection scores are exported for scoring by the identical MATLAB
evaluateThresholdFree.
"""

import numpy as np
import torch
import torch.nn as nn

from benchmarks import Benchmark
import metrics as M
from run_gnn_benchmark import split_pairs, gt_is_shared


class DenoisingAE(nn.Module):
    """Bottleneck autoencoder over per-subject edge-FC vectors."""
    def __init__(self, E, k=8, hid=128, dropout=0.0):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(E, hid), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hid, k))
        self.dec = nn.Sequential(nn.Linear(k, hid), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hid, E))

    def forward(self, x):
        return self.dec(self.enc(x))


def _edge_fc_matrix(bench):
    iu = np.triu_indices(bench.N, 1)
    Mfc = np.stack([bench.fc[s][iu] for s in range(bench.S)]).astype(np.float32)  # [S,E]
    return Mfc, iu


def train_denoise(Mfc, seed=0, k=8, hid=128, epochs=800, lr=1e-3, wd=1e-5):
    """Train the AE to reconstruct the (standardized) edge-FC matrix. No labels."""
    torch.manual_seed(seed)
    S, E = Mfc.shape
    mu, sd = Mfc.mean(0), Mfc.std(0) + 1e-6
    Xn = torch.tensor((Mfc - mu) / sd)
    m = DenoisingAE(E, k=k, hid=hid)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    lossfn = nn.MSELoss()
    for _ in range(epochs):
        m.train(); opt.zero_grad()
        loss = lossfn(m(Xn), Xn)
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        recon = m(Xn).numpy() * sd + mu           # [S,E] denoised FC in original units
    return recon


def ae_scores(bench, mode, seeds=(0, 1, 2)):
    """Per-connection (aggregated) or per-(subject,connection) coupling scores,
    averaged over seeds. Score = |denoised FC| (RMS over subjects when aggregated)."""
    Mfc, iu = _edge_fc_matrix(bench)
    S, E = Mfc.shape
    agg_runs, ps_runs = [], []
    for sd in seeds:
        recon = train_denoise(Mfc, seed=sd)
        agg_runs.append(np.sqrt((recon ** 2).mean(0)))   # [E] per-connection
        ps_runs.append(np.abs(recon))                    # [S,E] per (subject,conn)
    if mode == "aggregated":
        return np.mean(agg_runs, axis=0), iu             # [E]
    return np.mean(ps_runs, axis=0), iu                  # [S,E]


def evaluate_ae_benchmark(bench, seeds=(0, 1, 2), mode=None, verbose=True):
    """AE detection metrics on the SAME seed-0 held-out test connections used by
    the GNN/HBCM. Returns AUC/AUPRC/TPR@FDR (rank metrics -- the fair comparison)
    plus a normalized-score ECE (the AE has no calibrated posterior; reported
    only for completeness and flagged as such)."""
    if mode is None:
        mode = "aggregated" if gt_is_shared(bench) else "per_subject"
    score, iu = ae_scores(bench, mode, seeds=seeds)
    ii, jj = iu
    P = ii.size
    _, _, test = split_pairs(P, seed=0)                  # identical split to the GNN
    ti, tj = ii[test], jj[test]

    if mode == "aggregated":
        s_test = score[test]
        y_test = bench.gt[0][ti, tj].astype(int)
    else:
        s_test = np.concatenate([score[s, test] for s in range(bench.S)])
        y_test = np.concatenate([bench.gt[s][ti, tj].astype(int) for s in range(bench.S)])

    # normalized score in [0,1] for a nominal ECE (NOT a calibrated posterior)
    rng = s_test.max() - s_test.min()
    s01 = (s_test - s_test.min()) / (rng + 1e-12)
    out = dict(
        name=bench.name, mode=mode, seeds=list(seeds),
        AUC=(M.auc_mann_whitney(s_test, y_test), 0.0),
        AUPRC=(M.auprc(s_test, y_test), 0.0),
        TPR_at_FDR=(M.tpr_at_fdr(s_test, y_test), 0.0),
        ECE_norm=(M.expected_calibration_error(s01, y_test), 0.0),
        base_rate=float(y_test.mean()),
        score_full=score, iu=iu, test=test,
    )
    if verbose:
        print(f"=== {bench.name} [{mode}] AE (unsupervised) | {len(seeds)} seeds ===")
        print(f"  AE AUC {out['AUC'][0]:.3f} | AUPRC {out['AUPRC'][0]:.3f} | "
              f"TPR@FDR {out['TPR_at_FDR'][0]:.3f} | ECE(norm) {out['ECE_norm'][0]:.3f} "
              f"[no calibrated posterior]")
    return out


def export_ae_scores(bench, ae_result, path):
    """Write per-connection AE scores [N,N,S] + test_mask (same seed-0 split as the
    GNN) so MATLAB score_grid3 can score all three methods identically."""
    from scipy.io import savemat
    ii, jj = ae_result["iu"]
    test = ae_result["test"]
    N, S = bench.N, bench.S
    ti, tj = ii[test], jj[test]
    score = ae_result["score_full"]

    score_3d = np.full((N, N, S), np.nan)
    if ae_result["mode"] == "aggregated":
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
                   "note": "unsupervised denoising-AE coupling score; higher=more coupled"})
    return path
