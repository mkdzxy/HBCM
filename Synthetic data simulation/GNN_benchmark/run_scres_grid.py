"""
Run the unsupervised SC-aware residual detector over a folder of benchmark .mat
files and export per-cell scores for MATLAB scoring, plus a Python CSV.

Usage:
    python run_scres_grid.py --dir ./gnn_benchmarks --out ./results

Writes:
    <out>/scres_grid_results.csv
    <out>/scores_scres/gae_scores_<name>.mat   (score_grid3 reads these unchanged)

Fully unsupervised (no coupling labels); scored on the SAME seed-0 held-out
connections as the GNN/HBCM/AE. To fill the corresponding column in the MATLAB
table, run score_grid3 pointing its AE-scores argument at this output folder:
  score_grid3('./gnn_benchmarks','./results/scores','./results/scores_scres', ...
              './hbcm_runs','final_scres.csv')
"""

import argparse
import csv
import glob
import os

from benchmarks import load_mat_benchmark
from sc_residual_baseline import evaluate_scres_benchmark, export_scres_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./gnn_benchmarks")
    ap.add_argument("--out", default="./results")
    ap.add_argument("--glob", default="benchmark_*.mat")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, args.glob)))
    if not files:
        raise SystemExit(f"no files matching {args.glob} in {args.dir}")
    os.makedirs(os.path.join(args.out, "scores_scres"), exist_ok=True)

    rows = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        b = load_mat_benchmark(path, name=name)
        print(f"\n########## {name} (N={b.N} S={b.S} K={b.K}) ##########")
        r = evaluate_scres_benchmark(b, verbose=True)
        export_scres_scores(b, r, os.path.join(args.out, "scores_scres", f"gae_scores_{name}.mat"))
        rows.append({
            "benchmark": name, "mode": r["mode"], "base_rate": round(r["base_rate"], 4),
            "SCres_AUC": round(r["AUC"][0], 4), "SCres_AUPRC": round(r["AUPRC"][0], 4),
            "SCres_TPRatFDR": round(r["TPR_at_FDR"][0], 4),
            "SCres_ECE_norm": round(r["ECE_norm"][0], 4),
        })

    out_csv = os.path.join(args.out, "scres_grid_results.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nwrote {out_csv} ({len(rows)} cells)")
    print(f"scores in {os.path.join(args.out, 'scores_scres')}/ -- score with "
          f"score_grid3 (point its AE arg at this folder)")


if __name__ == "__main__":
    main()
