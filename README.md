# HBCM

**A Multi-Scale Framework for Connection-Level Inference of Brain Structure–Function Coupling**

Houxiang Wang and Fuchun Lin

HBCM estimates how often an observation is assigned to a Gaussian process
component relating structural connectivity (SC) to functional connectivity
(FC). The code covers the primary human analysis, from BHA2 connectivity
matrices through chain-specific regional summaries and diagnostics.

## Model

The sampler computes fixed knots from SC, uses a zero-mean Gaussian
reference and jointly updates the intercept and Gaussian process (GP). An excluded observation
contributes neither a negative indicator nor an augmentation term to the logit
updates. Search for `kap` in [HBCMChain.m](HBCMChain.m) and for `mask` in the
[participant update](private/cost_subject_update.m).

## Quick start

Use MATLAB with the Statistics and Machine Learning Toolbox and a C++ compiler.
Run these commands in the directory containing this guide.

```matlab
hbcm_build
r = hbcm_demo;
```

The demo creates eight participants and six regions. It checks 108 fitted
observations, 107 observations available for regional reporting and six retained
states. It changes FC on excluded observations and checks that the continuous
draws and allocation frequencies remain identical. This short test is unrelated
to statistical convergence.

On Apple Silicon with standalone Command Line Tools, an alternative to
`hbcm_build` is the following shell command. Adjust the MATLAB path, then run
`hbcm_demo` in MATLAB.

```sh
sh build_macos.sh /Applications/MATLAB_R2025a.app
```

The standalone build was tested with MATLAB R2025a on Apple Silicon. The
Matérn kernel calls Accelerate on macOS and uses standard C++ exponentials
elsewhere. Other platforms and the generic MEX build remain unverified.
Compiler, library, thread count and floating-point differences can change
individual MCMC trajectories.

## Primary human analysis

If you already have the study's `processed_data.mat`, skip preprocessing.
Otherwise, obtain the [BHA2 matrices](https://zenodo.org/records/8158914),
the Yeo 17-network atlas and SPM12. Add SPM12 to the MATLAB path. The
`iPA_391` directory must contain `iPA_391.nii`, `iPA_391.csv`, `fc/` and `sc/`.
The preprocessing script reads FC files named `fc_sub-<id>.csv` and SC files
named `sub-<id>_SC.csv`. In MATLAB, replace the two example paths below.

```matlab
setenv('HBCM_DATA_ROOT','/path/to/iPA_391')
setenv('HBCM_YEO_ATLAS','/path/to/Yeo2011_17Networks.nii')
hbcm_preprocess
```

The script writes `processed_data.mat` and registration checks to
`processed_data_391roi_yeo17networks_standard/`. It clears the MATLAB
workspace and closes figures. Run it in a fresh MATLAB session.

The input order is **Fisher-transformed FC, log SC, network labels**.
Both arrays have shape participant × region × region. Use the same ROI order
in both arrays and the positive integer label vector. After symmetrization we
use the strict upper triangle. Preprocessing divides each SC matrix by its maximum,
adds 1e-10 before taking logs and uses −20 for weights below 1e-10 before
logging. Raw zero SC must not be passed as log SC. The sampler uses finite
observations with log SC greater than −15. The primary analysis has 136
participants, 378 regions, 17 networks and 3,807,443 fitted observations.

Run the following from the repository root. Adjust the input path if needed.
Use a new output directory for each fit. Each full
chain is a long computation. This compact runner writes results only after
completion and omits job scheduling and checkpoint recovery.

```matlab
file = fullfile('processed_data_391roi_yeo17networks_standard','processed_data.mat');
a = load(file,'z_data','x_data','network_assignment_reordered');
assert(isequal(size(a.z_data),[136 378 378]))
for seed = [97001 97002]
    folder = fullfile('results',num2str(seed));
    assert(~isfolder(folder),'Choose a new output folder.')
    r = hbcm_fit(a.z_data,a.x_data,a.network_assignment_reordered, ...
                 seed,8000,3000,5,150);
    hbcm_save(r,folder)
    assert(nnz(isfinite(r.rho))==3807443)
    assert(sum(r.reporting_neighbors(:))==2*3789005)
    clear r
end
```

The last four arguments are total iterations, burn-in, thinning interval and
maximum knots per network pair. The knot seed is 62001 and the upper bound on
the network and edge logit variance parameters is 16. The retained iterations
are 3005, 3010, …, 8000. The original analysis used four computational threads.

## Read the outputs

- `region.csv` gives the mean selected count N, mean participant-specific
  selected fraction P and mean relative fit C. Only regional reporting applies
  the FC floor of 0.01 times the sample standard deviation of the full FC
  array. A draw with no selected neighbors has C = 0. P is undefined if a
  participant has no eligible reporting neighbors for that region.
- `network.csv` gives the median of each regional statistic within each network.
  Compare each chain separately with the corresponding N, P and C columns in
  the supplementary file `Figure4_Regional_Values.csv` (97001 is chain 1).
- `chain.mat` contains retained continuous parameters, fixed settings, knots,
  region-pair indices and allocation frequencies. Rows of `rho` correspond to
  one-based ROI pairs in `edges`. Columns correspond to participants. Excluded
  observations are NaN. Edges excluded for everyone have no row. Keep these
  outputs private.

For optional diagnostics, install Python with ArviZ 0.22.0, NumPy, SciPy and
h5py. Use two independent seeds, the same data and settings, and at least
40 retained draws per chain.

```sh
python diagnose.py results/97001/chain.mat results/97002/chain.mat > results/checks.csv
```

The script compares allocation ranks across chains and checks each retained
parameter over the full and final-half windows. It flags rank-normalized
R-hat above 1.01 or bulk or tail ESS below 400. Constant chains and undefined
diagnostics are reported separately. The original runs flagged 13,172 of
88,089 coordinates in the full window. The allocation rank correlation of
0.9886 does not establish joint convergence. Report descriptive summaries
for each chain separately. Component allocation alone does not measure the
incremental predictive value of SC.

## Scope and attribution

This implementation covers the primary human fit and its summaries. It omits
ancillary sensitivity studies, figure pipelines, per-iteration local trace
exports and simulation benchmarks. The new driver and output format differ
from the internal computation scripts. No participant data or binaries ship
with the source.

The Pólya–Gamma MEX source adapts BayesLogit by Nicholas Polson, James Scott
and Jesse Windle. Its GPL-3.0-or-later notice and modification notes are in
[the source](private/pg1_devroye_mex.cpp). See the [license text](third_party/COPYING)
and [upstream revision and hashes](third_party/provenance.json).
