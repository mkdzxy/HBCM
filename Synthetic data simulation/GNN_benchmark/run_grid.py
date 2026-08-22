"""
Run the GNN baseline over a whole folder of benchmark .mat files
(as produced by matlab/export_benchmarks_for_gnn.m) and collect one row per
benchmark into a CSV, plus a per-benchmark .mat of GNN scores for MATLAB
re-scoring against HBCM.

Usage:
    python run_grid.py --dir ./gnn_benchmarks --out results --seeds 5
    python run_grid.py --dir ./gnn_benchmarks --out results --seeds 5 --budget   # +label curve

Each benchmark's regime (aggregated vs per-subject) is auto-detected from its
ground-truth type, so the same command handles the nonlinear file and all 18
well-specified cells. Scores land in <out>/scores/gnn_scores_<name>.mat; the
GNN-side table is <out>/gnn_grid_results.csv. Fill the HBCM column afterwards
with matlab/score_grid.m.
"""

import argparse
import csv
import glob
import os

from benchmarks import load_mat_benchmark
from run_gnn_benchmark import evaluate_benchmark
from compare import export_gnn_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./gnn_benchmarks", help="folder of benchmark_*.mat")
    ap.add_argument("--out", default="./results", help="output folder")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", action="store_true",
                    help="also compute the label-budget curve (slow in per-subject mode)")
    ap.add_argument("--glob", default="benchmark_*.mat")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, args.glob)))
    if not files:
        raise SystemExit(f"no files matching {args.glob} in {args.dir}")
    os.makedirs(os.path.join(args.out, "scores"), exist_ok=True)

    rows = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        b = load_mat_benchmark(path, name=name)
        print(f"\n########## {name}  (N={b.N} S={b.S} K={b.K}) ##########")
        seeds = tuple(range(args.seeds))
        summ = evaluate_benchmark(b, seeds=seeds, budget=args.budget, verbose=True)
        scores_path = os.path.join(args.out, "scores", f"gnn_scores_{name}.mat")
        export_gnn_scores(b, summ, scores_path)

        row = {
            "benchmark": name, "mode": summ["mode"], "N": b.N, "S": b.S, "K": b.K,
            "base_rate": round(summ["base_rate"], 4),
            "GNN_AUC": round(summ["AUC"][0], 4), "GNN_AUC_sd": round(summ["AUC"][1], 4),
            "GNN_AUPRC": round(summ["AUPRC"][0], 4),
            "GNN_TPRatFDR": round(summ["TPR_at_FDR"][0], 4),
            "GNN_ECE_raw": round(summ["ECE_raw"][0], 4),
            "GNN_ECE_ts": round(summ["ECE_ts"][0], 4),
            "GNN_Brier_ts": round(summ["Brier_ts"][0], 4),
            "HBCM_AUC": "", "HBCM_AUPRC": "", "HBCM_TPRatFDR": "",
            "HBCM_ECE": "", "HBCM_Brier": "",   # filled by score_grid.m
        }
        if args.budget:
            for frac, k, a, sd in summ["budget"]:
                row[f"GNN_AUC_at_{int(frac*100)}pct"] = round(a, 4)
        rows.append(row)

    out_csv = os.path.join(args.out, "gnn_grid_results.csv")
    fields = list(rows[0].keys())
    for r in rows:
        for f in r:
            if f not in fields:
                fields.append(f)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nwrote {out_csv} ({len(rows)} benchmarks)")
    print(f"GNN scores in {os.path.join(args.out, 'scores')}/ -- "
          f"fill HBCM columns with matlab/score_grid.m")


if __name__ == "__main__":
    main()
