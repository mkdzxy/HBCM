"""
Run the supervised GNN edge-classifier on a benchmark and produce the
three quantities that carry the R1.2 rebuttal:

  (1) head-to-head ranking (AUC/AUPRC/TPR@FDR) on held-out connections,
  (2) calibration (ECE/Brier, reliability) with temperature scaling,
  (3) AUC vs label budget (how many labels the GNN needs).

Honest split: connections (region pairs) are partitioned into
train/val/test PAIRS. The model never sees a test pair's label for any
subject, so evaluation is genuine generalization to unseen connections
(and does not leak the shared coupled-set in the nonlinear benchmark).
HBCM is scored on the SAME test pairs; the masks are exported so the
author can compute HBCM's numbers on identical connections.

This produces PRELIMINARY numbers in-session. For the paper, the author
generates the benchmarks in MATLAB, runs this on the exported .mat, and
re-scores the exported GNN scores with CompetingMethods.evaluateThresholdFree
so every method row uses identical scoring code.
"""

import argparse
import numpy as np
import torch
import torch.nn as nn

from benchmarks import generate_nonlinear_benchmark, load_mat_benchmark
from model import GNNEdgeClassifier, build_node_features, normalized_adj
import metrics as M


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def prep_subject_tensors(bench):
    """Precompute per-subject node features, adjacency, and edge extras."""
    S, N, K = bench.S, bench.N, bench.K
    iu = np.triu_indices(N, k=1)
    same_net = (bench.net[iu[0]] == bench.net[iu[1]]).astype(np.float32)
    subs = []
    for s in range(S):
        X = build_node_features(bench.sc[s], bench.fc[s], bench.net, K)
        Ahat = normalized_adj(bench.sc[s])
        sc_e = bench.sc[s][iu].astype(np.float32)
        fc_e = bench.fc[s][iu].astype(np.float32)
        extra = np.stack([sc_e, fc_e, same_net], axis=1)          # [P, 3]
        y = bench.gt[s][iu].astype(np.float32)                    # [P]
        subs.append(dict(
            X=torch.tensor(X), Ahat=torch.tensor(Ahat),
            extra=torch.tensor(extra), y=torch.tensor(y),
        ))
    return subs, iu


def prep_aggregated(bench):
    """Cross-subject aggregated view: one graph, one score per connection.

    This is the FAIR primary regime for a shared-ground-truth benchmark --
    the GNN is given the same multi-subject information HBCM borrows strength
    from (mean/std FC over subjects), rather than being restricted to a single
    subject. Node features and edge features aggregate over subjects; labels
    are the shared per-connection ground truth. Returned as a one-element
    'subject' list so the existing train/predict machinery applies unchanged.
    """
    S, N, K = bench.S, bench.N, bench.K
    iu = np.triu_indices(N, k=1)
    same_net = (bench.net[iu[0]] == bench.net[iu[1]]).astype(np.float32)

    sc_mean = bench.sc.mean(0)                       # [N, N]
    fc_stack = bench.fc                              # [S, N, N]
    fc_mean = fc_stack.mean(0)
    fc_std = fc_stack.std(0)

    # node features from aggregated SC/FC
    onehot = np.zeros((N, K), np.float32); onehot[np.arange(N), bench.net - 1] = 1.0
    node = np.concatenate([
        onehot,
        sc_mean.sum(1, keepdims=True),
        (sc_mean > 0).sum(1, keepdims=True).astype(np.float32),
        fc_mean.mean(1, keepdims=True),
        np.abs(fc_mean).mean(1, keepdims=True),
        fc_std.mean(1, keepdims=True),
    ], axis=1).astype(np.float32)

    Ahat = normalized_adj(sc_mean)
    extra = np.stack([sc_mean[iu], fc_mean[iu], fc_std[iu], same_net], axis=1).astype(np.float32)
    y = bench.gt[0][iu].astype(np.float32)           # shared -> subject 0

    sub = dict(X=torch.tensor(node), Ahat=torch.tensor(Ahat),
               extra=torch.tensor(extra), y=torch.tensor(y))
    return [sub], iu


def standardize(subs, train_pairs):
    """Z-score node features and edge extras using TRAIN-pair statistics only
    (fit on train, applied to all) so the split stays leakage-safe and the
    optimizer sees comparably-scaled inputs -- the fix for single-run variance."""
    E = np.concatenate([s["extra"].numpy()[train_pairs] for s in subs], 0)
    emu, esd = E.mean(0), E.std(0) + 1e-6
    Xall = np.concatenate([s["X"].numpy() for s in subs], 0)
    xmu, xsd = Xall.mean(0), Xall.std(0) + 1e-6
    for s in subs:
        s["extra"] = torch.tensor(((s["extra"].numpy() - emu) / esd).astype(np.float32))
        s["X"] = torch.tensor(((s["X"].numpy() - xmu) / xsd).astype(np.float32))
    return subs


def split_pairs(P, seed, frac_test=0.30, frac_val=0.10):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(P)
    n_test = int(round(frac_test * P))
    n_val = int(round(frac_val * P))
    test = perm[:n_test]
    val = perm[n_test:n_test + n_val]
    train = perm[n_test + n_val:]
    return np.sort(train), np.sort(val), np.sort(test)


def train_gnn(subs, ii, jj, train_pairs, val_pairs, in_dim, seed=0,
              edge_extra_dim=3, epochs=300, lr=5e-3, wd=1e-4, patience=40, verbose=False):
    torch.manual_seed(seed)
    model = GNNEdgeClassifier(in_dim=in_dim, edge_extra_dim=edge_extra_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()

    tr = torch.tensor(train_pairs, dtype=torch.long)
    va = torch.tensor(val_pairs, dtype=torch.long)
    ii_t, jj_t = torch.tensor(ii, dtype=torch.long), torch.tensor(jj, dtype=torch.long)

    best_val, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = 0.0
        for d in subs:
            logits = model(d["X"], d["Ahat"], ii_t[tr], jj_t[tr], d["extra"][tr])
            loss = loss + loss_fn(logits, d["y"][tr])
        loss = loss / len(subs)
        loss.backward()
        opt.step()

        # val AUC (pooled across subjects)
        model.eval()
        with torch.no_grad():
            vs, vy = [], []
            for d in subs:
                lg = model(d["X"], d["Ahat"], ii_t[va], jj_t[va], d["extra"][va])
                vs.append(torch.sigmoid(lg).numpy()); vy.append(d["y"][va].numpy())
            vauc = M.auc_mann_whitney(np.concatenate(vs), np.concatenate(vy))
        if vauc > best_val + 1e-4:
            best_val, best_state, bad = vauc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 25 == 0:
            print(f"    ep{ep:3d} loss {loss.item():.4f} val_auc {vauc:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val


def predict_pairs(model, subs, ii, jj, pairs):
    ii_t, jj_t = torch.tensor(ii, dtype=torch.long), torch.tensor(jj, dtype=torch.long)
    pv = torch.tensor(pairs, dtype=torch.long)
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for d in subs:
            lg = model(d["X"], d["Ahat"], ii_t[pv], jj_t[pv], d["extra"][pv])
            logits.append(lg.numpy()); labels.append(d["y"][pv].numpy())
    return np.concatenate(logits), np.concatenate(labels)


def fit_temperature(val_logits, val_labels):
    """1-parameter temperature scaling by NLL minimization on the val set."""
    t = torch.ones(1, requires_grad=True)
    lg = torch.tensor(val_logits, dtype=torch.float32)
    y = torch.tensor(val_labels, dtype=torch.float32)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=60)
    bce = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = bce(lg / t.clamp(min=1e-3), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.detach().clamp(min=1e-3).item())


def gt_is_shared(bench):
    """True if the per-connection ground truth is identical across subjects."""
    iu = np.triu_indices(bench.N, 1)
    g0 = bench.gt[0][iu]
    return all(np.array_equal(bench.gt[s][iu], g0) for s in range(bench.S))


def _prep(bench, mode):
    if mode == "aggregated":
        subs, iu = prep_aggregated(bench); return subs, iu, 4
    subs, iu = prep_subject_tensors(bench); return subs, iu, 3


def run_once(bench, seed=0, mode=None, train_pairs_override=None):
    """One train/val/test run at a given seed. Returns test predictions,
    labels, masks, and metrics. Features standardized on the train split."""
    if mode is None:
        mode = "aggregated" if gt_is_shared(bench) else "per_subject"
    subs, (ii, jj), edim = _prep(bench, mode)
    P = ii.size
    in_dim = subs[0]["X"].shape[1]
    train, val, test = split_pairs(P, seed=seed)
    if train_pairs_override is not None:
        train = train_pairs_override
    standardize(subs, train)

    model, _ = train_gnn(subs, ii, jj, train, val, in_dim, seed=seed, edge_extra_dim=edim)
    test_logits, test_labels = predict_pairs(model, subs, ii, jj, test)
    val_logits, val_labels = predict_pairs(model, subs, ii, jj, val)
    T = fit_temperature(val_logits, val_labels)

    test_prob = _sig(test_logits)
    test_prob_ts = _sig(test_logits / T)
    return dict(
        mode=mode, seed=seed, P=P, train=train, val=val, test=test, temperature=T,
        test_prob=test_prob, test_prob_ts=test_prob_ts, test_labels=test_labels,
        rank=M.ranking_report(test_prob, test_labels),
        cal_raw=M.calibration_report(test_prob, test_labels),
        cal_ts=M.calibration_report(test_prob_ts, test_labels),
        iu=(ii, jj),
    )


def label_budget_curve(bench, mode, seeds=(0, 1, 2), fracs=(0.1, 0.25, 0.5, 1.0)):
    """GNN test-AUC vs fraction of train connections labeled, averaged over
    seeds. HBCM is a flat line at its (zero-label) AUC for reference."""
    rows = []
    for frac in fracs:
        aucs = []
        for sd in seeds:
            subs, (ii, jj), edim = _prep(bench, mode)
            P = ii.size; in_dim = subs[0]["X"].shape[1]
            train, val, test = split_pairs(P, seed=sd)
            k = max(1, int(round(frac * train.size)))
            rng = np.random.default_rng(sd + 100)
            sub_train = np.sort(rng.choice(train, size=k, replace=False))
            standardize(subs, sub_train)
            m, _ = train_gnn(subs, ii, jj, sub_train, val, in_dim, seed=sd, edge_extra_dim=edim)
            lg, yy = predict_pairs(m, subs, ii, jj, test)
            aucs.append(M.auc_mann_whitney(_sig(lg), yy))
        rows.append((frac, k, float(np.mean(aucs)), float(np.std(aucs))))
    return rows


def evaluate_benchmark(bench, seeds=(0, 1, 2, 3, 4), mode=None, budget=True, verbose=True):
    """Repeated head-to-head + (optional) label-budget curve, over seeds."""
    if mode is None:
        mode = "aggregated" if gt_is_shared(bench) else "per_subject"
    runs = [run_once(bench, seed=s, mode=mode) for s in seeds]

    def agg(key, sub):
        v = [r[sub][key] for r in runs]
        return float(np.mean(v)), float(np.std(v))

    budget_rows = label_budget_curve(bench, mode, seeds=seeds[:3]) if budget else []
    summary = dict(
        name=bench.name, mode=mode, N=bench.N, S=bench.S, K=bench.K, seeds=list(seeds),
        AUC=agg("AUC", "rank"), AUPRC=agg("AUPRC", "rank"),
        TPR_at_FDR=agg("TPR_at_FDR", "rank"),
        ECE_raw=agg("ECE", "cal_raw"), ECE_ts=agg("ECE", "cal_ts"),
        Brier_raw=agg("Brier", "cal_raw"), Brier_ts=agg("Brier", "cal_ts"),
        base_rate=runs[0]["rank"]["base_rate"],
        budget=budget_rows,
        runs=runs,
    )
    if verbose:
        print(f"\n=== {bench.name} [{mode}] | N={bench.N} S={bench.S} K={bench.K} "
              f"| {len(seeds)} seeds ===")
        print(f"  GNN AUC   {summary['AUC'][0]:.3f} ± {summary['AUC'][1]:.3f}")
        print(f"  GNN AUPRC {summary['AUPRC'][0]:.3f} ± {summary['AUPRC'][1]:.3f}")
        print(f"  GNN ECE   {summary['ECE_raw'][0]:.3f} (raw) -> "
              f"{summary['ECE_ts'][0]:.3f} (temp-scaled)")
        print(f"  GNN Brier {summary['Brier_raw'][0]:.3f} -> {summary['Brier_ts'][0]:.3f}")
        if budget_rows:
            print("  label-budget (frac -> AUC±sd):")
            for frac, k, a, sd in budget_rows:
                print(f"    {int(frac*100):3d}% ({k:3d} pairs) -> {a:.3f} ± {sd:.3f}")
    return summary


def run(bench, seed=0, mode=None, verbose=True):
    """Backwards-compatible single-seed entry point."""
    return evaluate_benchmark(bench, seeds=(seed,), mode=mode, verbose=verbose)


if __name__ == "__main__":
    import compare as C
    ap = argparse.ArgumentParser(description="GNN edge-classifier baseline (R1.2)")
    ap.add_argument("--mat", default=None, help="benchmark .mat (else generate nonlinear)")
    ap.add_argument("--linear", action="store_true", help="use linear OU generator")
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds to average")
    ap.add_argument("--hbcm", default=None,
                    help="HBCM results .mat with results.w_indicators_mean, for the head-to-head")
    ap.add_argument("--export", default=None, help="write GNN scores .mat for MATLAB re-scoring")
    ap.add_argument("--figure", default=None, help="write reliability+label-budget figure PNG")
    args = ap.parse_args()

    if args.mat:
        b = load_mat_benchmark(args.mat)
    else:
        b = generate_nonlinear_benchmark(nonlinear=not args.linear, seed=1, verbose=True)

    summary = evaluate_benchmark(b, seeds=tuple(range(args.seeds)), verbose=True)

    hbcm_prob = None
    if args.hbcm:
        is_h5 = False
        try:
            import h5py
            is_h5 = h5py.is_hdf5(args.hbcm)
        except Exception:
            is_h5 = False
        if is_h5:
            # MATLAB v7.3 file: results.w_indicators_mean lives in the 'results'
            # group, stored [S,N,N] (HDF5 reverses MATLAB's [N,N,S]).
            # compare.hbcm_probs_on_test detects the non-square leading axis and
            # reorients, so the raw array can be passed through as-is.
            import h5py
            with h5py.File(args.hbcm, "r") as f:
                grp = f["results"] if "results" in f else f
                if "w_indicators_mean" in grp:
                    hbcm_prob = np.array(grp["w_indicators_mean"])
                else:
                    print("WARNING: no w_indicators_mean in", args.hbcm)
        else:
            from scipy.io import loadmat
            R = loadmat(args.hbcm, squeeze_me=True, struct_as_record=False)
            if "results" in R and hasattr(R["results"], "w_indicators_mean"):
                hbcm_prob = np.asarray(R["results"].w_indicators_mean)
            elif "w_indicators_mean" in R:
                hbcm_prob = np.asarray(R["w_indicators_mean"])
            else:
                print("WARNING: no w_indicators_mean in", args.hbcm)

    rows, _, _, _ = C.head_to_head(summary, hbcm_prob_full=hbcm_prob)
    print("\nHEAD-TO-HEAD (test connections):")
    C.print_table(rows)
    if args.figure:
        print("wrote figure:", C.reliability_figure(summary, hbcm_prob, path=args.figure))
    if args.export:
        print("wrote export:", C.export_gnn_scores(b, summary, args.export))