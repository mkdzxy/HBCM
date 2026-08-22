"""
Run the unsupervised denoising-AE baseline over a folder of benchmark .mat files
(the same ones the GNN and HBCM use) and export per-cell AE scores for MATLAB
scoring, plus a Python-side CSV for a quick read.

Usage:
    python run_ae_grid.py --dir ./gnn_benchmarks --out ./results --seeds 3

Writes:
    <out>/ae_grid_results.csv                 (AE AUC/AUPRC/TPR/ECE_norm per cell)
    <out>/scores_ae/gae_scores_<name>.mat      (for MATLAB score_grid3)

The AE is unsupervised (never sees coupling labels) and is scored on the SAME
seed-0 held-out test connections as the GNN/HBCM, so the three are comparable.
"""

import argparse
import csv
import glob
import os

from benchmarks import load_mat_benchmark
from ae_baseline import evaluate_ae_benchmark, export_ae_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./gnn_benchmarks")
    ap.add_argument("--out", default="./results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--glob", default="benchmark_*.mat")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, args.glob)))
    if not files:
        raise SystemExit(f"no files matching {args.glob} in {args.dir}")
    os.makedirs(os.path.join(args.out, "scores_ae"), exist_ok=True)

    rows = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        b = load_mat_benchmark(path, name=name)
        print(f"\n########## {name} (N={b.N} S={b.S} K={b.K}) ##########")
        r = evaluate_ae_benchmark(b, seeds=tuple(range(args.seeds)), verbose=True)
        export_ae_scores(b, r, os.path.join(args.out, "scores_ae", f"gae_scores_{name}.mat"))
        rows.append({
            "benchmark": name, "mode": r["mode"], "base_rate": round(r["base_rate"], 4),
            "AE_AUC": round(r["AUC"][0], 4), "AE_AUPRC": round(r["AUPRC"][0], 4),
            "AE_TPRatFDR": round(r["TPR_at_FDR"][0], 4),
            "AE_ECE_norm": round(r["ECE_norm"][0], 4),
        })

    out_csv = os.path.join(args.out, "ae_grid_results.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nwrote {out_csv} ({len(rows)} cells)")
    print(f"AE scores in {os.path.join(args.out, 'scores_ae')}/ -- "
          f"score all three methods with matlab/score_grid3.m")


if __name__ == "__main__":
    main()
