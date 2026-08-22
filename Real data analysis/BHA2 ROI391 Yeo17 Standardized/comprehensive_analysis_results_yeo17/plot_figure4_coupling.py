#!/usr/bin/env python3
"""
Figure 4 -- regional coupling strength on a glass brain.

Replacement for the BrainNet Viewer render, removing the MATLAB-version
dependency. Reads the MNI coordinates and coupling values already present in
roi_data_complete.csv, so it needs no additional inputs and no .node files.

Advantages over the BrainNet route beyond unblocking it: the figure becomes
scriptable and reproducible (BrainNet rendering was a manual GUI step, and
RUN_ORDER.md has to flag it as non-scripted), and the open-source release no
longer requires a specific MATLAB version to regenerate a published figure.

Cost: the rendering style differs from the submitted Figure 4 -- glass-brain
projection rather than a 3D surface. The three viewing angles, the warm-to-cool
mapping, and the node-based presentation are preserved.

Usage:
    python plot_figure4_coupling.py [roi_data_complete.csv] [outdir]

Defaults: ./roi_data_complete.csv and ./real_data_figures

Requires: nilearn, matplotlib, pandas, numpy
    pip install nilearn
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nilearn import plotting

# ---- Configuration ----------------------------------------------------------

CSV = sys.argv[1] if len(sys.argv) > 1 else "roi_data_complete.csv"
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "real_data_figures"
STEM = "figure4_coupling_glassbrain"

# 'turbo' approximates the blue->green->yellow->red ordering of the submitted
# figure while being perceptually better behaved than 'jet'. For a
# colourblind-safer option at some cost in dynamic range, use 'RdYlBu_r'.
CMAP = "turbo"

# Views. nilearn accepts only a fixed set of glass-brain projections:
#   'l', 'r', 'lr', 'lzr', 'lyr', 'lzry', 'lyrz', 'ortho', 'x', 'y', 'z',
#   'xz', 'yx', 'yz'
# Arbitrary combinations such as 'lzy' are rejected.
#
# 'lzr' = left lateral, dorsal (axial), right lateral. This is the closest
# match to the submitted Figure 4's three panels; it substitutes a right
# lateral view for the anterior one, which shows both hemispheres rather than
# one. Use 'lyr' to keep a coronal (anterior) middle panel instead, or 'lyrz'
# for four views at reduced panel size.
DISPLAY_MODE = "lzr"

VALID_DISPLAY_MODES = {
    "l", "r", "lr", "lzr", "lyr", "lzry", "lyrz",
    "ortho", "x", "y", "z", "xz", "yx", "yz",
}

NODE_SIZE = 22

# ---- Load -------------------------------------------------------------------

if DISPLAY_MODE not in VALID_DISPLAY_MODES:
    sys.exit(f"DISPLAY_MODE '{DISPLAY_MODE}' is not valid for nilearn glass brains.\n"
             f"  Choose one of: {', '.join(sorted(VALID_DISPLAY_MODES))}")

if not os.path.exists(CSV):
    sys.exit(f"Cannot find {CSV}\n  Working directory: {os.getcwd()}\n"
             f"  Pass the path as the first argument, or cd to the Stage3 output folder.")

df = pd.read_csv(CSV)

required = {"X_MNI", "Y_MNI", "Z_MNI", "Coupling_Strength"}
missing = required - set(df.columns)
if missing:
    sys.exit(f"{CSV} is missing required columns: {sorted(missing)}")

coords = df[["X_MNI", "Y_MNI", "Z_MNI"]].to_numpy(dtype=float)
values = df["Coupling_Strength"].to_numpy(dtype=float)

if np.isnan(values).any():
    sys.exit(f"Coupling_Strength contains {int(np.isnan(values).sum())} NaN values.")

os.makedirs(OUTDIR, exist_ok=True)

# ---- Sanity check against the corrected Stage3 output -----------------------
# Post-correction coupling spans roughly 0.356-0.652 with mean ~0.480.
# A span near 0.13-0.53 means a pre-correction file reached this script.

print(f"Reading : {os.path.abspath(CSV)}")
print(f"Writing : {os.path.abspath(OUTDIR)}")
print(f"ROIs    : {len(df)}")
print(f"Coupling: mean {values.mean():.4f}, range [{values.min():.4f}, {values.max():.4f}]")

if len(df) != 378:
    print(f"  WARNING: expected 378 ROIs, found {len(df)}")
if not (0.30 < values.mean() < 0.60):
    print("  WARNING: mean coupling outside the expected post-correction range.")
if values.max() < 0.55:
    print("  WARNING: maximum below 0.55 -- this may be a PRE-CORRECTION file.")

# ---- Colour scale -----------------------------------------------------------
# Derived from the data, not hardcoded. The submitted figure's 0.16-0.54
# colourbar was sized for the pre-correction distribution and would compress
# the corrected range into the top third of the scale.

vmin = np.floor(values.min() * 100) / 100
vmax = np.ceil(values.max() * 100) / 100
print(f"Colour scale: [{vmin:.2f}, {vmax:.2f}]")

# ---- Render -----------------------------------------------------------------

fig = plt.figure(figsize=(14, 5))

display = plotting.plot_markers(
    node_values=values,
    node_coords=coords,
    node_size=NODE_SIZE,
    node_cmap=CMAP,
    node_vmin=vmin,
    node_vmax=vmax,
    display_mode=DISPLAY_MODE,
    colorbar=True,
    alpha=0.7,
    figure=fig,
)

# Colourbar label matching the manuscript's terminology.
# display._cbar is a private attribute and its presence varies across nilearn
# versions, so failing to label the bar must not lose the figure.
try:
    cbar = getattr(display, "_cbar", None)
    if cbar is not None:
        cbar.set_label("Coupling Strength", fontsize=13)
        cbar.ax.tick_params(labelsize=11)
    else:
        print("  NOTE: could not access the colourbar handle; bar is unlabelled.")
except Exception as exc:
    print(f"  NOTE: colourbar labelling skipped ({exc}).")

pdf_path = os.path.join(OUTDIR, STEM + ".pdf")
png_path = os.path.join(OUTDIR, STEM + ".png")

fig.savefig(pdf_path, bbox_inches="tight")
fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"\u2713 PDF saved: {pdf_path}")
print(f"\u2713 PNG saved: {png_path}")

# ---- Values for the Section 3.3.2 rewrite -----------------------------------
# The submitted 3.3.2 text quotes values ("exceeding 0.80", "0.55-0.70",
# "below 0.50") that match NEITHER the submitted figure (colourbar topped out
# at 0.54) nor the corrected data. That paragraph must be rewritten from these
# numbers rather than rescaled from the old ones.

print("\n--- for the Section 3.3.2 rewrite ---")
qs = [0, 10, 25, 50, 75, 90, 100]
for q in qs:
    print(f"  {q:3d}th percentile: {np.percentile(values, q):.3f}")

if "Network_Name" in df.columns:
    print("\n  strongest 5 ROIs by coupling:")
    for _, r in df.nlargest(5, "Coupling_Strength").iterrows():
        print(f"    {r['Network_Name']:<18} {r['Coupling_Strength']:.3f}  "
              f"({r['X_MNI']:.0f}, {r['Y_MNI']:.0f}, {r['Z_MNI']:.0f})")
    print("  weakest 5 ROIs by coupling:")
    for _, r in df.nsmallest(5, "Coupling_Strength").iterrows():
        print(f"    {r['Network_Name']:<18} {r['Coupling_Strength']:.3f}  "
              f"({r['X_MNI']:.0f}, {r['Y_MNI']:.0f}, {r['Z_MNI']:.0f})")

# Anterior-posterior gradient (Spearman), confirmed at rho = -0.275:
# more posterior (more negative Y) = stronger coupling.
try:
    from scipy.stats import spearmanr
    rho, p = spearmanr(values, df["Y_MNI"])
    print(f"\n  coupling vs Y_MNI: rho = {rho:.3f}, p = {p:.2e} "
          f"(negative = posterior regions more strongly coupled)")
except ImportError:
    pass