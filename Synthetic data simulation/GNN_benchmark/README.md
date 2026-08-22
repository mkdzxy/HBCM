# GNN baseline for HBCM (Reviewer R1.2)

A supervised graph-neural-network edge-classifier that competes with HBCM on the
connection-level coupling-detection task, built to answer Reviewer 1, Comment 2:
add a state-of-the-art deep-learning baseline, stop calling deep learning a
"black box", and quantify HBCM's interpretability against an alternative.

The design deliberately does **not** race on raw AUC (which is a near-tie once
the GNN is given the same multi-subject data HBCM uses). It compares on the axes
where a Bayesian model has a principled, non-cosmetic advantage:

1. **Calibration** — reliability curve + ECE + Brier. HBCM's posterior P(w=1) is
   calibrated by construction; the GNN's softmax is overconfident and needs a
   post-hoc temperature fit (on held-out labels) even to approach it.
2. **Label efficiency** — GNN test-AUC vs the number of labeled connections.
   HBCM uses **zero** labels; the GNN needs hundreds to reach the same AUC.
3. **AUC/AUPRC** — reported for completeness and conceded to be a wash on the
   well-specified/aggregated setting.

## Files

Python (the GNN):
- `benchmarks.py`   — data. `generate_nonlinear_benchmark` (tanh-SDE, misspecified,
  the fair fight + R2.3 headline), `generate_wellspecified_stand_in` (per-subject,
  SNR — a **stand-in** for previewing only), and `load_mat_benchmark` (loads the
  real MATLAB-generated data for the paper).
- `model.py`        — dense mean-aggregator GraphSAGE encoder + MLP edge head.
- `metrics.py`      — AUC/AUPRC/TPR@FDR (match sklearn, hence the MATLAB scorer,
  to 1e-9) + ECE/Brier/reliability.
- `run_gnn_benchmark.py` — training, connection-level CV, label-budget sweep,
  temperature scaling; the CLI.
- `compare.py`      — head-to-head table, reliability figure, and the .mat export
  of GNN scores for MATLAB re-scoring.

MATLAB (the bridge to your pipeline):
- `matlab/export_benchmarks_for_gnn.m` — run once; generates both benchmark
  families and writes the .mat files the Python driver reads.
- `matlab/score_gnn_row.m` — scores the GNN **and** HBCM on the same held-out
  connections using `CompetingMethods.evaluateThresholdFree`, so the official
  table row uses identical code to every other method.

## Workflow for the paper

```matlab
% 1. In MATLAB, generate the benchmarks the GNN will see (same data as the
%    other methods). Requires generate_nonlinear_benchmark.m and
%    SubjectSpecificDataGenerator.m on the path.
export_benchmarks_for_gnn('./gnn_benchmarks')
```

```bash
# 2. Train + evaluate the GNN on a benchmark; export scores + a figure.
python run_gnn_benchmark.py --mat ./gnn_benchmarks/benchmark_nonlinear.mat \
       --seeds 5 --export gnn_scores_nonlinear.mat --figure reliability_nonlinear.png
```

```matlab
% 3. Run HBCM (your corrected sampler) on the SAME benchmark data to get
%    results.w_indicators_mean, saved to e.g. mcmc_results_benchmark_nonlinear.mat.
%    Then score both models on the same held-out connections:
score_gnn_row('gnn_scores_nonlinear.mat', ...
              'mcmc_results_benchmark_nonlinear.mat', ...
              './gnn_benchmarks/benchmark_nonlinear.mat')
```

For the calibration figure with HBCM overlaid, pass HBCM's results to Python too:

```bash
python run_gnn_benchmark.py --mat ./gnn_benchmarks/benchmark_nonlinear.mat --seeds 5 \
       --hbcm mcmc_results_benchmark_nonlinear.mat --figure reliability_nonlinear.png
```

Repeat step 2–3 for each `benchmark_wellspec_*_snr*.mat` to build the SNR/form
table. Per-subject ground truth is auto-detected and switches the GNN to
per-subject mode; the shared-GT nonlinear benchmark uses the aggregated mode.

## Running locally

You're on macOS (Apple silicon); the GNN runs on CPU in minutes, no GPU needed.

This project uses a single consolidated venv location, `~/.venvs/` (i.e.
`/Users/HouxiangWang/.venvs/`), so all environments live together:

```bash
# 1. one-time setup: one venv per project, kept together under ~/.venvs
mkdir -p ~/.venvs
python3 -m venv ~/.venvs/hbcm-gnn
source ~/.venvs/hbcm-gnn/bin/activate
cd gnn_baseline
pip install -r requirements.txt          # torch, numpy, scipy, scikit-learn, matplotlib

# later, to use it again:
source ~/.venvs/hbcm-gnn/bin/activate

# 2. sanity check the install (no MATLAB needed -- uses the built-in generator)
python run_gnn_benchmark.py --seeds 5 --figure reliability_nonlinear.png
```

If `pip install torch` is slow or picks a huge build, the CPU wheel is enough:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## The full 6-form × 3-SNR grid (comprehensive table)

```matlab
% A. In MATLAB, generate every benchmark once (nonlinear + linearOU + 18
%    well-specified cells). Needs generate_nonlinear_benchmark.m and
%    SubjectSpecificDataGenerator.m on the path.
export_benchmarks_for_gnn('./gnn_benchmarks')
```

```bash
# B. Run the GNN over the whole folder. Auto-detects regime per benchmark.
#    ~30-45 min on a laptop CPU for all 20 files at 5 seeds (per-subject cells
#    are the slow ones). Add --budget only if you also want label-efficiency
#    curves for every cell (much slower; you likely only need it on nonlinear).
python run_grid.py --dir ./gnn_benchmarks --out ./results --seeds 5
```

This writes `results/gnn_grid_results.csv` (one row per benchmark, GNN columns
filled, HBCM columns blank) and `results/scores/gnn_scores_*.mat`.

```matlab
% C. Run HBCM (your corrected sampler) on each exported benchmark, saving each
%    run as ./hbcm_runs/mcmc_benchmark_<name>.mat containing
%    results.w_indicators_mean. Then fill the HBCM column, scored on the SAME
%    held-out connections with your own evaluateThresholdFree:
score_grid('./gnn_benchmarks', './results/scores', './hbcm_runs', 'final_grid.csv')
```

`final_grid.csv` is the comprehensive R1.2 table: GNN vs HBCM AUC/AUPRC/TPR@FDR
across all 6 forms × 3 SNR (plus the nonlinear cell), every number from
identical scoring code. For the calibration figure with HBCM overlaid on any one
cell, run `run_gnn_benchmark.py --mat <cell>.mat --hbcm <hbcm>.mat --figure ...`.

**Naming convention** (so `score_grid.m` matches files up): benchmark
`benchmark_<name>.mat` → GNN scores `gnn_scores_benchmark_<name>.mat` (automatic)
→ HBCM results `mcmc_benchmark_<name>.mat` (you save these).

## Notes

- **Only HBCM's numbers require your machine.** The GNN half runs anywhere
  (CPU, seconds). I cannot run your MATLAB sampler here, so the head-to-head is
  completed once you supply `w_indicators_mean` on the same benchmarks.
- Requirements: `torch` (CPU is fine), `numpy`, `scipy`, `scikit-learn`,
  `matplotlib`.
- The stand-in well-specified generator is for previewing the per-subject regime
  only; the paper's well-specified numbers must come from
  `SubjectSpecificDataGenerator.m` via `export_benchmarks_for_gnn.m`.
