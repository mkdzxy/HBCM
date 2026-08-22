# HBCM — Run Order

Reproduction guide for *HBCM: A Multi-Scale Framework for Connection-Level
Inference of Brain Structure–Function Coupling*.

Everything below assumes `HierarchicalSpikeSlab_MCMC.m` (project root) is on the
MATLAB path and that **no other file of that name is** — verify with `which
HierarchicalSpikeSlab_MCMC`. A single shared copy serves all three pipelines.

The three pipelines are independent and can be run in any order. Within each,
the order given is required.

---

## 0. Environment

| component | version | lock file |
|---|---|---|
| MATLAB | R2024b or later | — |
| Python (NeuroSynth) | 3.14.3 | `Real data analysis/.../requirements.lock.txt` |
| Python (GNN / AE baselines) | 3.14.3 | `Synthetic data simulation/GNN_benchmark/requirements.lock.txt` |
| R | see `R_sessionInfo.txt` | `R_sessionInfo.txt` |

Python environments are plain `venv`s, not conda.

The NeuroSynth topic-map cache (`neurosynth_data/topic_maps/`, 37 `.nii.gz`,
15 MB) ships with the repository. With the cache present the analysis runs on
`nibabel` alone and **does not require NiMARE** — a stronger reproducibility
guarantee than a version pin, since it removes the dependency on the remote
Neurosynth service entirely.

---

## 1. Real data analysis

Working directory: `Real data analysis/BHA2 ROI391 Yeo17 Standardized/`

### 1.1 Preprocessing

```
matlab -batch "Stage1_data_preprocessing"
```

Produces `processed_data_391roi_yeo17networks_standard/` — K = 17 networks,
N = 378 ROIs, S = 136 subjects, 153 network pairs.

Stage1 is deterministic and only needs re-running if the input cohort changes.

### 1.2 Posterior estimation (two chains, sequential)

```
caffeinate -i -s env HBCM_CHAIN=1 matlab -batch "Stage2_bayesian_estimation"
caffeinate -i -s env HBCM_CHAIN=2 matlab -batch "Stage2_bayesian_estimation"
```

`HBCM_CHAIN` sets `rng(1000 + id)` and the output filename. Distinct seeds are
**mandatory**: without them both chains draw identical sequences and R-hat is
meaningless.

- 8000 iterations, 3000 burn-in, thin 5 → 1000 retained samples per chain
- ~20.5 h and ~21.2 h respectively at 136 subjects (~0.10–0.11 it/s)
- Output: `results_bayesian_model/mcmc_results_chain{1,2}.mat`, ~2.33 GB each
- Run **sequentially**; 16 GB RAM does not support concurrent chains
- k-means "failed to converge" warnings at initialisation are cosmetic
  (inducing-point placement) and harmless

**All reported results use chain 1.** Chain 2 exists solely to support the
convergence argument (see `diagnostics/`).

### 1.3 Derived results and export

```
matlab -batch "Stage3_visualization"      % v7.0
matlab -batch "run_sdi_comparison_ts"     % requires computeClassicalSDI.m
```

Stage3 writes, into `comprehensive_analysis_results_yeo17/`:
`roi_data_complete.csv`, `subject_effects_data.csv`,
`variance_decomposition.csv` (3 rows: Region / Subject / Residual),
`network_statistics.csv`, `significant_network_pairs.csv`, and four `.node`
files for BrainNet Viewer (node-only; no `.edge` required).

`run_sdi_comparison_ts` writes `sdi_ts_vs_hbcm_region.csv`.

### 1.4 Meta-analytic decoding (Figure 5)

```
cd comprehensive_analysis_results_yeo17
python neurosynth_coupling_analysis_v8.py
```

Reads `roi_data_complete.csv` **from its own directory** — confirm a fresh copy
is present before running. Writes `output/stats.csv`,
`output/gradient_matrix.csv`, `output/bin_info.csv`.

Sanity check: coupling should span 0.356–0.652. A span of roughly 0.13–0.53
means a pre-correction `roi_data_complete.csv` reached the script.

Note that `stats.csv` contains all 25 generated topics, and all 25 are
reported. `plot_stats_bar.R` exposes an `APPLY_TOPIC_DROP` switch that would
exclude four spatially scattered / non-cognitive topics; it must remain FALSE,
which is the setting that produced Figure 5 as published (25 topics, 10
FDR-significant). FDR is computed over all 25.

---

## 2. Physiological model simulation

Working directory: `Physiological model simulation/`

```
matlab -batch "run_all_tests"
matlab -batch "patch_test3_labels"     % must precede the converter
matlab -batch "convert_mat_to_csv"
```

Configuration: 30 subjects, 50 regions, 4 networks, MCMC 2000/1000/thin 2 → 500
retained.

**Order matters.** `patch_test3_labels` repairs display-only configuration
labels in the existing test-3 `.mat`; running the converter first propagates
malformed labels into `test3_sensitivity_metrics.csv`. The patch is idempotent
and backs up before writing.

The global-coupling sweep is `G = 0.8 : 0.025 : 1.2`. Because
`TestUtils.generateModularSC` normalises SC to λ_max = 1 and decay is ≈ 1, the
linear system's stability boundary sits at exactly G = 1, and the sweep
therefore straddles a bifurcation. The subcritical and supercritical branches
behave differently by construction; this is expected, not a defect.

---

## 3. Synthetic data simulation

Working directory: `Synthetic data simulation/`

### 3.1 Generate benchmarks

```
matlab -batch "generate_nonlinear_benchmark"
matlab -batch "GNN_benchmark/matlab/export_benchmarks_for_gnn"
```

Note: `random_snr03`, `random_snr05` and `random_snr08` contain **identical**
`z_data` and `x_data`. SNR was never varied for the null condition; report one
null control, not three.

### 3.2 Fit HBCM across the grid

```
matlab -batch "GNN_benchmark/matlab/run_hbcm_grid"
```

15000 iterations / 5000 burn-in / thin 5 → 2000 retained, at 40 regions and 30
subjects. Ten cells (nine `wellspec_*` plus `benchmark_linearOU`) complete in
~340 min total; ~37 min per cell, except `benchmark_linearOU` at ~3.8 min
because it is trivially separable and the indicators hard-assign early.

### 3.3 Baselines and scoring

```
matlab -batch "GNN_benchmark/matlab/run_comparison_table"
python GNN_benchmark/hbcm_calibration.py
```

`run_comparison_table` writes `comparison_table_section31.csv` (20 cells) using
a threshold-free scorer matched to scikit-learn.

Two properties of the competing methods are structural, not bugs:

- **M2 and M3 return `NaN` on `linearOU` and `nonlinear`.** Both benchmarks use
  a single group-level SC, so SC does not vary across subjects and every
  connection is skipped. This is inapplicability, not chance-level performance.
- **M1 and M4 are near-equivalent** under connection-level scoring
  (Spearman ρ = 0.980). M4 is a per-subject linear regression of FC on SC to
  four decimal places (ρ = 0.99919); its communicability machinery cancels
  under a monotone transform of the predictor.

---

## 4. Figures

R scripts read CSVs from the **working directory** and must be run from the
directory holding their inputs.

| figure | script | run from |
|---|---|---|
| physiological | `Combined_Visualization.R` | `Physiological model simulation/` |
| meta-analytic decoding | `plot_stats_bar.R` | `comprehensive_analysis_results_yeo17/output/` |
| empirical | `Visualize_real_data_results.R` | `comprehensive_analysis_results_yeo17/` |
| cortical surface | BrainNet Viewer (GUI) | `coupling_strength.node` |

Both R scripts derive their axis limits from the data and abort rather than
clip. If either stops with a limits error, the input has moved outside the
expected range and the data should be checked before the limits are widened.

---

## 5. Known non-determinism

- MCMC chains are seeded and reproducible given the same seed and MATLAB
  version.
- **M3's permutation test is unseeded**; its AUC varies by ~1e-4 between runs.
  All other scored methods reproduce to five decimal places.
- BrainNet Viewer rendering is manual and not scripted.
