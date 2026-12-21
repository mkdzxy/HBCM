# HBCM

**A Multi-Scale Framework for Connection-Level Inference of Brain Structure–Function Coupling**

Houxiang Wang and Fuchun Lin

[HBCMChain.m](HBCMChain.m) jointly estimates network-pair Gaussian process curves and connection-level component membership probabilities. [hbcm_fit.m](hbcm_fit.m) runs one chain and computes regional summaries.

## Quick start

Run from the repository root with MATLAB, Statistics and Machine Learning Toolbox and a C++ compiler.

```matlab
hbcm_build
r = hbcm_demo;    % small synthetic example and mask checks
```

On Apple Silicon, you can build with `sh build_macos.sh /Applications/MATLAB_R2025a.app` instead. Python scoring uses NumPy and SciPy. Only the GNN needs PyTorch (tested with 2.13 on CPU).

## Reproduce the main results

| Paper result | MATLAB | Shell |
| --- | --- | --- |
| Table 1 · HBCM and GNN AUCs | `hbcm_benchmark` | `python analysis/benchmark.py --gnn` |
| Figures 3–5 · regional and network summaries, variance shares and topic correlations | `hbcm_human` | — |
| Held-out prediction · both reference models and SC exchange | `hbcm_holdout` | `python analysis/holdout.py` |
| Figure 2 · original panels | `run_dynamics('original')` | `python analysis/figure2.py --fits original` |
| Section S8 · revised Figure 2 fits | `run_dynamics('revised')` | `python analysis/figure2.py --fits revised` |
| Stable linear OU · first run `python analysis/stable_ou.py` | `run_dynamics('ou')` | `python analysis/stable_ou.py --score` |

Omit `--gnn` to score HBCM alone. Full fits are long runs.

### Dynamical simulations

Figure 2 needs Signal Processing Toolbox. `run_dynamics('inputs')` generates 20 BOLD datasets for 27 fits. Panel D reuses one dataset across eight priors. The saved random streams separate simulation from fitting. To try one configuration, use `run_dynamics('inputs',1)` and then `run_dynamics('revised',1)`.

Run `python analysis/figure2.py --check-inputs` to check available BOLD and OU inputs against the study. Completed files in `results/dynamics/` are reused. Use a fresh output folder if inputs change. For a quick check of published summaries, run `python analysis/figure2.py Supplementary_Data.zip`.

Only the original fits require the [archived sampler](https://github.com/mkdzxy/HBCM/blob/ed7b2a8e0f9e9f9ffcfde92419c20a29a4de19d8/HierarchicalSpikeSlab_MCMC.m). A full Git clone supplies it locally. For a ZIP download, save that file in `results/dynamics/`. To score the earlier OU fits, run `run_dynamics('ou-original')` then `python analysis/stable_ou.py --score original`.

## Human data

For [BHA2](https://zenodo.org/records/8158914), add SPM12 to the MATLAB path. Use a fresh session for preprocessing. The `iPA_391` folder should contain `fc/`, `sc/`, `iPA_391.csv` and `iPA_391.nii`.

```matlab
setenv('HBCM_DATA_ROOT','/path/to/iPA_391')
setenv('HBCM_YEO_ATLAS','/path/to/Yeo2011_17Networks.nii')
hbcm_preprocess
```

With an existing study input, call `hbcm_human('path/to/processed_data.mat')` or `hbcm_holdout('path/to/processed_data.mat')` directly.

Keep `results/` private. The primary fits write separate folders for seeds 97001 and 97002. In `region.csv`, **N** is the selected count, **P** the selected fraction and **C** the regional coupling index. `network.csv` reports network medians. Figure 5 uses the tied ranks of 25 NeuroSynth topic maps in study ROI order.

For chain diagnostics, install h5py and ArviZ 0.22 and run `python diagnose.py results/97001/chain.mat results/97002/chain.mat > results/checks.csv`. Compare chains separately because some parameters failed convergence checks. Numerical libraries can affect individual trajectories.
