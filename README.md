# HBCM — Hierarchical Bayesian Coupling Model

Code accompanying:

> **HBCM: A Multi-Scale Framework for Connection-Level Inference of Brain
> Structure–Function Coupling**
> Houxiang Wang, Fuchun Lin
> *Computer Methods and Programs in Biomedicine* (under review)

The HBCM estimates, for each individual connection, the posterior probability
that structural and functional connectivity are coupled, together with the
strength of that coupling — without thresholding and without requiring labelled
examples. Spike-and-slab priors handle connection selection; network-specific
Gaussian processes capture nonlinear structure–function relationships.

**Version `v1.0-cmpb-r1` corresponds to the revised manuscript.** Whatever the
state of `main`, that tag always points at the code and derived results that
produced the reported figures and tables.

---

## Start here

**[`RUN_ORDER.md`](RUN_ORDER.md)** is the reproduction guide. It gives the
required order of operations for each pipeline, expected runtimes, environment
versions, and notes on known non-determinism. Read it before running anything.

---

## Repository layout

| path | contents |
|---|---|
| `HierarchicalSpikeSlab_MCMC.m` | The model. A single shared sampler used by all three pipelines. |
| `Real data analysis/` | MPI-LEMON application: preprocessing, estimation, visualisation, SDI comparison, NeuroSynth decoding. |
| `Synthetic data simulation/` | 18-cell benchmark grid, competing methods, GNN and autoencoder baselines. |
| `Physiological model simulation/` | Four-test suite on simulated neural activity. |
| `hbcm_paths.m` | Resolves paths to inputs not redistributed here. |
| `hbcm_local_paths_TEMPLATE.m` | Copy to `hbcm_local_paths.m` and edit; see below. |
| `RUN_ORDER.md` | Reproduction guide. |
| `R_sessionInfo.txt` | R environment record. |

`HierarchicalSpikeSlab_MCMC.m` must be on the MATLAB path and **must be the only
file of that name** — verify with `which HierarchicalSpikeSlab_MCMC`.

---

## Setup

Two external inputs are not redistributed here. Point the code at your own
copies:

```bash
cp hbcm_local_paths_TEMPLATE.m hbcm_local_paths.m
```

Then edit `hbcm_local_paths.m`:

| variable | points to |
|---|---|
| `HBCM_DATA_ROOT` | MPI-LEMON BHA2 `iPA_391` directory (contains `fc/`, `sc/`, `ts/`) |
| `HBCM_YEO_ATLAS` | Yeo 2011 17-network MNI152 NIfTI file |
| `HBCM_BRAINNET` | BrainNet Viewer install — optional, superseded figure route only |

Verify:

```bash
matlab -batch "disp(hbcm_paths('HBCM_DATA_ROOT'))"
```

Environment variables of the same names also work and take precedence. The local
file is preferred because environment variables are not inherited by MATLAB
launched from the macOS Dock or Finder. `hbcm_local_paths.m` is gitignored.

---

## Environment

| component | version |
|---|---|
| MATLAB | R2024b or later |
| Python | 3.14.3 (two `venv`s, lock files alongside each pipeline) |
| R | see `R_sessionInfo.txt` |

The NeuroSynth topic-map cache (`neurosynth_data/topic_maps/`, 37 files, ~15 MB)
ships with this repository. With it present the decoding analysis runs on
`nibabel` alone and needs neither NiMARE nor the remote Neurosynth service.

---

## Data availability

Resting-state fMRI and diffusion data come from the publicly available
**MPI-LEMON** dataset, obtainable from NITRC:
<https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html>

Per-subject derived data are not redistributed here. The MCMC chain files
(~2.2 GB each) are also omitted; the small derived `.csv` files that the figures
and tables are built from **are** included, so every figure can be regenerated
in seconds without rerunning the sampler.

---

## What can be reproduced without the raw data

The committed `.csv` outputs are sufficient to regenerate the reported figures:

```bash
# Figure 5 — meta-analytic decoding
cd "Real data analysis/BHA2 ROI391 Yeo17 Standardized"
Rscript plot_stats_bar.R

# Figure 4 — regional coupling on a glass brain
cd comprehensive_analysis_results_yeo17
python plot_figure4_coupling.py
```

`plot_stats_bar.R` exposes an `APPLY_TOPIC_DROP` switch. It **must remain
`FALSE`** — that is the setting that produced Figure 5 as published (25 topics,
10 FDR-significant). The comment block above the switch explains why the
alternative was rejected.

Full reproduction from raw inputs requires the MPI-LEMON download and roughly
41 hours of MCMC across two chains. See `RUN_ORDER.md`.

---

## Citation

Please cite the paper. This repository is archived at tag `v1.0-cmpb-r1`.

## Contact

Fuchun Lin — <fclin@wipm.ac.cn> (corresponding author)
Houxiang Wang — <wanghouxiang24@mails.ucas.ac.cn>
