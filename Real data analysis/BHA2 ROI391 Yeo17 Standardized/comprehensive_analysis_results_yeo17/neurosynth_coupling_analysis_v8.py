#!/usr/bin/env python3
"""
NeuroSynth × Structure-Function Coupling Gradient Analysis (v7 — all-in-one final)

Full pipeline:
   1. Load cached topic maps; fall back to NiMARE only for missing ones
   2. Generate MKDA meta-analytic maps for the 25 selected topics (cache-aware)
   3. Extract z-stat for 378 ROIs
   4. Build gradient matrix
   5. Select topics (drop list empty as of 2026-08-11: all 25 reported)
   6. Sort by Spearman rho
   7. Generate publication-quality heatmap + bar chart

NOTE: stats.csv is written BEFORE the selection step, so it contains all generated
topics and its p_fdr values are corrected over that full set. With the drop list
empty, the figure now shows all 25 topics and the two counts agree. If the
manuscript reports a different topic count, reconcile before quoting p_FDR
values.
"""
import os, sys, warnings, glob, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════
ROI_DATA_PATH = "roi_data_complete.csv"
NEUROSYNTH_DIR = "neurosynth_data"
OUTPUT_DIR = "output"
N_PERCENTILE_BINS = 20
SPHERE_RADIUS_MM = 8
Z_THRESHOLD = 3.1

# 25 topics (all reported as of 2026-08-11)
SELECTED_TOPICS = {
    # ── Sensory / Motor ──
    "Visual perception":       45,
    "Motor":                   17,
    "Auditory processing":      6,
    "Eye movements / Sleep":   44,
    "Somatosensory / Pain":    32,
    "Action observation":      19,
    "Face processing":         40,
    # ── Intermediate ──
    "Spatial / Body":          25,
    "Reading / Language":      37,
    "Numerical cognition":     18,
    "Visual attention":        47,
    "Stimulus repetition":      4,
    "Cingulate cortex":         3,
    "Cerebellum / Basal ganglia": 2,
    # ── Higher cognitive ──
    "Working memory":           9,
    "Inhibition / Control":    16,
    "Cognitive control":       20,
    "Semantic / Category":     38,
    "Declarative memory":      33,
    "Mental imagery":          41,
    "Social cognition":         8,
    "Emotion":                 26,
    "Reward":                   7,
    "Decision making":         30,
    "Prefrontal cortex":       48,
}

# REVISION 2026-08-11: the drop list is now EMPTY and all 25 topics are
# reported. The names below are retained only as a record of what earlier
# versions removed.
#
# Reason for the change: the list was a hardcoded set of topic names, not the
# output of any spatial-scatter computation, and step 6 applied it AFTER the
# statistics were computed. Two of the four are FDR-significant (Eye movements /
# Sleep, rho = +0.282, the second-largest effect in the analysis; and Cerebellum
# / Basal ganglia, rho = +0.151). No criterion existed that could be stated in
# the Methods if a reviewer asked how the four were identified.
#
# If an exclusion is wanted, replace this with a pre-specified MEASURABLE
# criterion -- e.g. the fraction of each topic map's mass falling inside the
# 378-ROI cortical parcellation, thresholded at a value fixed in advance -- and
# report it for all 25 topics with failures flagged rather than deleted. That
# criterion may not select the same four maps.
#
# NOTE: the manuscript includes Figure/stats_bar.pdf, which is produced by
# plot_stats_bar.R, not by this script. This script's stats_bar_final.* and
# heatmap_final.* are not used in the paper, so this edit is for consistency of
# the code record; it does not change any reported figure.
DROP_TOPICS_HISTORICAL = [
    "Eye movements / Sleep",
    "Stimulus repetition",
    "Cingulate cortex",
    "Cerebellum / Basal ganglia",
]
DROP_TOPICS = []

# Label highlighting
SENSORY_MOTOR = {"Visual perception", "Motor", "Auditory processing", "Somatosensory / Pain"}
HIGHER_COGNITIVE = {"Social cognition", "Reward", "Emotion", "Decision making"}


# ═══════════════════════════════════════════════════════════════════════════
# Part 1: NiMARE data loading and topic map generation
# ═══════════════════════════════════════════════════════════════════════════
def load_neurosynth_via_nimare(save_dir):
    from nimare.extract import fetch_neurosynth
    from nimare.io import convert_neurosynth_to_dataset

    print("  Fetching data via NiMARE...")
    files = fetch_neurosynth(
        data_dir=save_dir, version="7", overwrite=False,
        source="abstract", vocab="LDA50",
    )
    inner = files[0]
    coordinates_file = inner["coordinates"]
    metadata_file = inner["metadata"]
    annotations_files = inner["features"]

    print(f"  coordinates: ...{os.path.basename(coordinates_file)}")
    print(f"  metadata:    ...{os.path.basename(metadata_file)}")
    print(f"  features:    {len(annotations_files)} sets")
    print("\n  Building Dataset (~1-3 min)...")

    dset = convert_neurosynth_to_dataset(
        coordinates_file=coordinates_file,
        metadata_file=metadata_file,
        annotations_files=annotations_files,
    )
    print(f"  Success! {len(dset.ids)} studies")
    return dset


def load_cached_topic_maps(selected_topics, save_dir):
    """Load whichever topic maps are already cached on disk.

    Requires only nibabel -- NOT nimare. The cache filenames must match the
    scheme used by generate_topic_maps() below; keep the two in sync.

    Returns {display_name: Nifti1Image} for the maps found. An empty dict
    means nothing is cached and NiMARE will be needed.
    """
    import nibabel as nib
    maps = {}
    if not os.path.isdir(save_dir):
        return maps
    for display_name in selected_topics:
        safe_name = display_name.replace(" ", "_").replace("/", "-")
        cache = os.path.join(save_dir, f"topic_{safe_name}_z.nii.gz")
        if os.path.exists(cache):
            try:
                maps[display_name] = nib.load(cache)
            except Exception as e:
                print(f"  [cache] '{display_name}' unreadable, will regenerate: {e}")
    return maps


def generate_topic_maps(dset, selected_topics, save_dir):
    from nimare.meta.cbma.mkda import MKDADensity
    import nibabel as nib
    os.makedirs(save_dir, exist_ok=True)
    topic_maps = {}

    all_cols = dset.annotations.columns.tolist()
    annotation_cols = [c for c in all_cols if "LDA50" in c]
    print(f"\n  Available: {len(annotation_cols)} annotations, selected: {len(selected_topics)} topics\n")

    for display_name, topic_num in selected_topics.items():
        prefix = f"LDA50_abstract_weight__{topic_num}_"
        matched = [c for c in annotation_cols if prefix in c]
        if not matched:
            print(f"  [skip] '{display_name}' (number {topic_num})")
            continue

        col = matched[0]
        safe_name = display_name.replace(" ", "_").replace("/", "-")
        cache = os.path.join(save_dir, f"topic_{safe_name}_z.nii.gz")
        if os.path.exists(cache):
            print(f"  [cache] {display_name}")
            topic_maps[display_name] = nib.load(cache)
            continue

        print(f"  Generating: {display_name}...", end=" ", flush=True)
        try:
            ids = dset.annotations.loc[dset.annotations[col] > 0.05]["id"].tolist()
            if len(ids) < 10:
                print(f"n={len(ids)}, skip")
                continue
            res = MKDADensity().fit(dset.slice(ids))
            img = res.get_map("z")
            topic_maps[display_name] = img
            nib.save(img, cache)
            print(f"Done (n={len(ids)})")
        except Exception as e:
            print(f"Failed: {e}")
    return topic_maps


# ═══════════════════════════════════════════════════════════════════════════
# Part 2: Data extraction and matrix construction
# ═══════════════════════════════════════════════════════════════════════════
def extract_values(roi_df, maps, radius=8):
    coords = list(roi_df[["X_MNI", "Y_MNI", "Z_MNI"]].itertuples(index=False, name=None))
    res = {}
    for name, img in maps.items():
        print(f"  Extracting: {name}...", end=" ", flush=True)
        try:
            from nilearn.maskers import NiftiSpheresMasker
            m = NiftiSpheresMasker(seeds=coords, radius=radius, allow_overlap=True, standardize=False)
            res[name] = m.fit_transform(img).flatten()
            print("Done")
        except Exception:
            data = img.get_fdata()
            inv = np.linalg.inv(img.affine)
            v = [data[tuple(np.clip(np.round(inv @ [*c, 1])[:3].astype(int), 0,
                 np.array(data.shape) - 1))] for c in coords]
            res[name] = np.array(v)
            print("Done (nearest)")
    return pd.DataFrame(res, index=roi_df.index)


def build_matrix(roi_df, tdf, n=20):
    c = roi_df["Coupling_Strength"].values
    pcts = np.linspace(0, 100, n + 1)
    edges = np.percentile(c, pcts)
    labs = [f"{int(pcts[i])}-{int(pcts[i + 1])}" for i in range(n)]
    assign = np.digitize(c, edges[1:-1])
    mat = np.zeros((len(tdf.columns), n))
    info = []
    for b in range(n):
        m = assign == b
        nn = m.sum()
        info.append({"bin": labs[b], "n": nn, "mean": c[m].mean() if nn else np.nan})
        for t, col in enumerate(tdf.columns):
            if nn:
                mat[t, b] = tdf[col].values[m].mean()
    return pd.DataFrame(mat, index=tdf.columns, columns=labs), pd.DataFrame(info)


def _bh_fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg FDR (pure NumPy; no statsmodels dependency).
    Returns (p_fdr, sig) aligned to the input order. NaN p-values are carried
    through as NaN p_fdr / False sig and excluded from the ranking."""
    p = np.asarray(pvals, dtype=float)
    p_fdr = np.full(p.shape, np.nan)
    sig = np.zeros(p.shape, dtype=bool)
    finite = np.isfinite(p)
    m = int(finite.sum())
    if m == 0:
        return p_fdr, sig
    idx = np.where(finite)[0]
    order = idx[np.argsort(p[idx])]
    ranked = p[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]      # enforce monotonicity
    adj = np.clip(adj, 0, 1)
    p_fdr[order] = adj
    sig[order] = adj < alpha
    return p_fdr, sig


def do_stats(roi_df, tdf):
    c = roi_df["Coupling_Strength"].values
    rows = []
    for col in tdf.columns:
        rho, p = stats.spearmanr(c, tdf[col].values, nan_policy="omit")
        rows.append({"topic": col, "rho": rho, "p": p})
    df = pd.DataFrame(rows)
    # BH-FDR across topics. Always produces p_fdr/sig so stats.csv is complete
    # for plot_stats_bar.R (previously this was silently skipped when statsmodels
    # was unavailable, yielding an incomplete stats.csv and a downstream R error).
    df["p_fdr"], df["sig"] = _bh_fdr(df["p"].values, alpha=0.05)
    return df.sort_values("rho")


# ═══════════════════════════════════════════════════════════════════════════
# Part 3: Publication-quality plotting
# ═══════════════════════════════════════════════════════════════════════════
def plot_heatmap(g, rho_map, pval_map, path):
    """Heatmap: strong coupling on the left, sensory-motor on top."""

    # Flip columns: strong coupling (high percentile) on the left
    g = g[g.columns[::-1]]

    data = g.values.copy()
    data_masked = np.where(data < Z_THRESHOLD, np.nan, data)
    n_topics, n_bins = data.shape

    fig_height = max(7, n_topics * 0.42 + 2.0)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    colors_list = ["#FFFFFF", "#D8D8D8", "#A0A0A0", "#686868", "#383838", "#000000"]
    cmap = mcolors.LinearSegmentedColormap.from_list("gray", colors_list, N=256)
    cmap.set_bad(color="white")

    vmin = Z_THRESHOLD
    vmax = np.nanmax(data_masked) if np.any(~np.isnan(data_masked)) else 10

    im = ax.imshow(data_masked, aspect="auto", cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="nearest")

    for i in range(n_topics + 1):
        ax.axhline(i - 0.5, color="white", linewidth=0.7)
    for j in range(n_bins + 1):
        ax.axvline(j - 0.5, color="white", linewidth=0.7)

    # X axis
    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(g.columns, rotation=55, ha="right", fontsize=7.5)
    ax.xaxis.set_tick_params(length=3, width=0.5, pad=2)

    # Y axis
    ax.set_yticks(range(n_topics))
    ax.set_yticklabels(list(g.index), fontsize=9.5, fontweight="bold")
    ax.yaxis.set_tick_params(length=0, pad=6)

    # Label highlighting
    for idx, topic in enumerate(g.index):
        if topic in SENSORY_MOTOR:
            ax.get_yticklabels()[idx].set_bbox(dict(
                facecolor="#FFE44D", edgecolor="none", alpha=0.6,
                pad=2, boxstyle="round,pad=0.15"))
        elif topic in HIGHER_COGNITIVE:
            ax.get_yticklabels()[idx].set_bbox(dict(
                facecolor="#C8A2E8", edgecolor="none", alpha=0.45,
                pad=2, boxstyle="round,pad=0.15"))

    ax.set_xlabel(
        "Percentile along coupling gradient\n"
        r"($\leftarrow$ Strong coupling          Weak coupling $\rightarrow$)",
        fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("NeuroSynth topic terms", fontsize=11, fontweight="bold", labelpad=10)

    cbar = plt.colorbar(im, ax=ax, shrink=0.55, aspect=20, pad=0.02)
    cbar.set_label("Z-stat", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    for ext in [".pdf", ".png"]:
        fig.savefig(path + ext, dpi=300, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        print(f"  Saved: {path}{ext}")
    plt.close()


def plot_stats_bar(stats_df, path):
    """Spearman rho bar chart."""
    df = stats_df.sort_values("rho")
    fig, ax = plt.subplots(figsize=(8, max(5, len(df) * 0.38)))

    colors = ["#2166AC" if r < 0 else "#B2182B" for r in df["rho"]]
    sig_col = df["p_fdr"] if "p_fdr" in df.columns else df["p"]
    edge_colors = ["black" if p < 0.05 else "#888888" for p in sig_col]

    ax.barh(range(len(df)), df["rho"], color=colors, edgecolor=edge_colors,
            linewidth=0.8, height=0.7)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["topic"], fontsize=9.5)
    ax.set_xlabel("Spearman ρ  (coupling strength × topic z-stat)", fontsize=10.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (_, row) in enumerate(df.iterrows()):
        p = row["p_fdr"] if "p_fdr" in row else row["p"]
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        if star:
            x_pos = row["rho"] + (0.008 if row["rho"] >= 0 else -0.008)
            ha = "left" if row["rho"] >= 0 else "right"
            ax.text(x_pos, i, star, va="center", ha=ha, fontsize=9, fontweight="bold")

    plt.tight_layout()
    for ext in [".pdf", ".png"]:
        fig.savefig(path + ext, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {path}{ext}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("NeuroSynth x Coupling gradient analysis (v7 - all-in-one final)")
    print("=" * 60)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load ROI data ─────────────────────────────────────────
    print("\nStep 1: Load ROI data")
    roi = pd.read_csv(ROI_DATA_PATH)
    print(f"  {len(roi)} ROIs, coupling: {roi['Coupling_Strength'].min():.4f}-{roi['Coupling_Strength'].max():.4f}")

    # ── Step 2: Get topic maps ────────────────────────────────────────
    # Cache first. Reading cached maps needs only nibabel, so a complete cache
    # lets the whole analysis run with no nimare install at all. NiMARE is
    # invoked only for topics that are genuinely missing.
    print("\nStep 2: Fetch topic maps")
    tdir = os.path.join(NEUROSYNTH_DIR, "topic_maps")
    maps = load_cached_topic_maps(SELECTED_TOPICS, tdir)
    if maps:
        print(f"  [cache] {len(maps)}/{len(SELECTED_TOPICS)} topic maps loaded from {tdir}")

    missing = {k: v for k, v in SELECTED_TOPICS.items() if k not in maps}
    if not missing:
        print("  All topic maps cached - NiMARE not required.")
    else:
        print(f"  {len(missing)} topic map(s) not cached; NiMARE needed for:")
        for k in missing:
            print(f"    - {k}")
        try:
            dset = load_neurosynth_via_nimare(NEUROSYNTH_DIR)
            maps.update(generate_topic_maps(dset, missing, tdir))
        except ImportError as e:
            print(f"\n  NiMARE unavailable: {e}")
            print("  Install it (pip install nimare) or supply the cached maps at:")
            print(f"    {os.path.abspath(tdir)}")
        except Exception as e:
            print(f"\n  NiMARE failed: {e}")
            import traceback
            traceback.print_exc()

    if len(maps) < 5:
        print(f"\n  Only found {len(maps)} maps, not enough to analyze; exiting")
        sys.exit(1)
    print(f"\n  {len(maps)} maps total")
    if missing and len(maps) < len(SELECTED_TOPICS):
        # Partial runs change the FDR family size, so make it loud rather than
        # letting an incomplete stats.csv pass as a full one.
        absent = [k for k in SELECTED_TOPICS if k not in maps]
        print(f"  WARNING: {len(absent)} topic(s) still missing; FDR will be")
        print(f"  computed over {len(maps)} topics, not {len(SELECTED_TOPICS)}. Missing:")
        for k in absent:
            print(f"    - {k}")

    # ── Step 3: Extract z-values ──────────────────────────────────────
    print("\nStep 3: Extract z values")
    tdf = extract_values(roi, maps, SPHERE_RADIUS_MM)

    # ── Step 4: Statistics ────────────────────────────────────────────
    print("\nStep 4: Statistical analysis")
    stats_all = do_stats(roi, tdf)
    stats_all.to_csv(os.path.join(OUTPUT_DIR, "stats.csv"), index=False)

    # ── Step 5: Build gradient matrix ─────────────────────────────────
    print("\nStep 5: Gradient matrix")
    g, bi = build_matrix(roi, tdf, N_PERCENTILE_BINS)
    g.to_csv(os.path.join(OUTPUT_DIR, "gradient_matrix.csv"))
    bi.to_csv(os.path.join(OUTPUT_DIR, "bin_info.csv"), index=False)

    # -- Step 6: Select topics ----------------------------------------
    # DROP_TOPICS is empty as of 2026-08-11; all generated topics are reported.
    # See the note at DROP_TOPICS_HISTORICAL above.
    print("\nStep 6: Select topics")
    before = len(g)
    g = g.drop([t for t in DROP_TOPICS if t in g.index], errors="ignore")
    stats_final = stats_all[~stats_all["topic"].isin(DROP_TOPICS)].copy()
    if DROP_TOPICS:
        print(f"  Dropped {before - len(g)} topics, kept {len(g)}")
    else:
        n_sig = int(stats_final["sig"].sum()) if "sig" in stats_final else -1
        print(f"  No topics dropped; reporting all {len(g)} "
              f"({n_sig} FDR-significant)")
        reinstated = [t for t in DROP_TOPICS_HISTORICAL if t in g.index]
        if reinstated:
            print("  Retained topics removed by earlier versions: "
                  + ", ".join(reinstated))

    # -- Step 7: Sort by Spearman rho ---------------------------------
    print("\nStep 7: Sort (Spearman rho)")
    rho_map = dict(zip(stats_final["topic"], stats_final["rho"]))
    pval_map = dict(zip(stats_final["topic"],
                        stats_final["p_fdr"] if "p_fdr" in stats_final.columns else stats_final["p"]))
    order = sorted(g.index, key=lambda x: -rho_map.get(x, 0.0))
    g = g.loc[order]

    # -- Step 8: Heatmap ----------------------------------------------
    print("\nStep 8: Generate heatmap")
    plot_heatmap(g, rho_map, pval_map, os.path.join(OUTPUT_DIR, "heatmap_final"))

    # -- Step 9: Bar chart --------------------------------------------
    print("\nStep 9: Generate bar chart")
    plot_stats_bar(stats_final, os.path.join(OUTPUT_DIR, "stats_bar_final"))

    # -- Step 10: Print statistics table ------------------------------
    print(f"\n{'='*60}")
    print(f"  Final statistics ({len(stats_final)} topics)")
    print(f"{'='*60}")
    print(f"  {'Topic':<30s} {'ρ':>7s} {'p':>10s} {'p_FDR':>10s}  sig")
    print("  " + "-" * 65)
    for _, r in stats_final.sort_values("rho").iterrows():
        p_fdr = r.get("p_fdr", r["p"])
        sig = "***" if p_fdr < 0.001 else "**" if p_fdr < 0.01 else "*" if p_fdr < 0.05 else ""
        print(f"  {r['topic']:<30s} {r['rho']:+.3f}  {r['p']:.1e}  {p_fdr:.1e}  {sig}")

    print(f"\nDone! Output directory: {os.path.abspath(OUTPUT_DIR)}/")
    print(f"  heatmap_final.pdf / .png")
    print(f"  stats_bar_final.pdf / .png")
    print(f"  gradient_matrix.csv")
    print(f"  stats.csv")


if __name__ == "__main__":
    main()
