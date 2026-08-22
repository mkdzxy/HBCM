"""
HBCM calibration for the R1.2 calibration column.

For each benchmark cell with an HBCM run, computes the posterior's Expected
Calibration Error and Brier score on the SAME seed-0 held-out test connections
the GNN/AE use, so HBCM's calibration sits beside the GNN's (from
gnn_grid_results.csv) on a like-for-like basis.

Why this matters for R1.2: HBCM returns a calibrated posterior P(coupled)
directly; the supervised GNN's softmax is overconfident (needs post-hoc
temperature scaling), and the unsupervised baselines produce no probability at
all. ECE quantifies that -- it is the "interpretability not quantified" prong.

Usage:
    python hbcm_calibration.py --dir ./gnn_benchmarks --hbcm ./hbcm_runs --out ./results

Writes <out>/hbcm_calibration.csv (benchmark, mode, base_rate, HBCM_ECE,
HBCM_Brier), and if <out>/gnn_grid_results.csv exists, prints a side-by-side
GNN-vs-HBCM ECE comparison.
"""

import argparse
import csv
import glob
import os
import numpy as np

from benchmarks import load_mat_benchmark
from run_gnn_benchmark import split_pairs, gt_is_shared
import metrics as M


def _load_w_indicators(path):
    """Load HBCM results.w_indicators_mean as [N,N,S] (handles v7 and v7.3)."""
    try:
        import h5py
        is_h5 = h5py.is_hdf5(path)
    except Exception:
        is_h5 = False
    if is_h5:
        import h5py
        with h5py.File(path, "r") as f:
            grp = f["results"] if "results" in f else f
            arr = np.array(grp["w_indicators_mean"])       # HDF5 reverses -> [S,N,N]
    else:
        from scipy.io import loadmat
        R = loadmat(path, squeeze_me=True, struct_as_record=False)
        arr = np.asarray(R["results"].w_indicators_mean if "results" in R
                         else R["w_indicators_mean"])
    if arr.ndim != 3:
        raise ValueError(f"w_indicators_mean not 3D: {arr.shape}")
    if arr.shape[0] != arr.shape[1]:                       # [S,N,N] -> [N,N,S]
        arr = np.transpose(arr, (1, 2, 0))
    return arr


def hbcm_calibration(bench, wm, seed=0):
    """HBCM ECE/Brier on the seed-0 test connections, matching the GNN split."""
    N, S = bench.N, bench.S
    iu = np.triu_indices(N, 1)
    _, _, test = split_pairs(iu[0].size, seed=seed)
    ti, tj = iu[0][test], iu[1][test]
    mode = "aggregated" if gt_is_shared(bench) else "per_subject"

    if mode == "aggregated":
        p = wm[:, :, :].mean(2)[ti, tj]                    # per-connection posterior
        y = bench.gt[0][ti, tj].astype(int)
    else:
        p = np.concatenate([wm[ti, tj, s] for s in range(S)])
        y = np.concatenate([bench.gt[s][ti, tj].astype(int) for s in range(S)])
    return dict(mode=mode, base_rate=float(y.mean()),
                ECE=M.expected_calibration_error(p, y),
                Brier=M.brier_score(p, y),
                n=int(y.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./gnn_benchmarks")
    ap.add_argument("--hbcm", default="./hbcm_runs")
    ap.add_argument("--out", default="./results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for bpath in sorted(glob.glob(os.path.join(args.dir, "benchmark_*.mat"))):
        stem = os.path.splitext(os.path.basename(bpath))[0]
        hpath = os.path.join(args.hbcm, f"mcmc_{stem}.mat")
        if not os.path.isfile(hpath):
            continue
        b = load_mat_benchmark(bpath, name=stem)
        wm = _load_w_indicators(hpath)
        c = hbcm_calibration(b, wm)
        rows.append({"benchmark": stem, "mode": c["mode"],
                     "base_rate": round(c["base_rate"], 4),
                     "HBCM_ECE": round(c["ECE"], 4),
                     "HBCM_Brier": round(c["Brier"], 4)})
        print(f"{stem:34s} [{c['mode']}] HBCM ECE {c['ECE']:.4f} | Brier {c['Brier']:.4f}")

    if not rows:
        raise SystemExit("no cells with matching HBCM runs found")
    out_csv = os.path.join(args.out, "hbcm_calibration.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nwrote {out_csv} ({len(rows)} cells)")

    # side-by-side with GNN ECE if available
    gnn_csv = os.path.join(args.out, "gnn_grid_results.csv")
    if os.path.isfile(gnn_csv):
        gnn = {}
        with open(gnn_csv) as fh:
            for r in csv.DictReader(fh):
                gnn[r["benchmark"]] = r
        print("\nGNN vs HBCM ECE (lower = better calibrated):")
        print(f"{'cell':34s} {'GNN_raw':>9} {'GNN_ts':>9} {'HBCM':>9}")
        for r in rows:
            g = gnn.get(r["benchmark"], {})
            print(f"{r['benchmark']:34s} {g.get('GNN_ECE_raw',''):>9} "
                  f"{g.get('GNN_ECE_ts',''):>9} {r['HBCM_ECE']:>9.4f}")


if __name__ == "__main__":
    main()
