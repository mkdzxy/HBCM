#!/usr/bin/env python3
"""
Publication-quality NeuroSynth × Coupling gradient heatmap
Style reference: Preti & Van De Ville (2019) Nature Communications, Fig. 3a
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────────
OUTPUT_PREFIX = "output/heatmap_publication"
GRADIENT_MATRIX_CSV = "output/gradient_matrix.csv"
STATS_CSV = "output/stats.csv"
Z_THRESHOLD = 3.1  # mask values below this

# ── Clean label mapping ───────────────────────────────────────────────────
# Map raw NiMARE topic labels → clean display names (like the reference paper)
LABEL_MAP = {
    "abstract weight  45 motion perception visual": "Visual perception",
    "abstract weight  17 motor cortex hand": "Motor",
    "abstract weight  6 auditory speech temporal": "Auditory processing",
    "abstract weight  37 language reading word": "Reading / Language",
    "abstract weight  47 attention attentional target": "Visual attention",
    "abstract weight  32 pain somatosensory stimulation": "Pain / Somatosensory",
    "abstract weight  19 action actions observation": "Action",
    "abstract weight  18 number ips numerical": "Numerical cognition",
    "abstract weight  9 memory working wm": "Working memory",
    "abstract weight  16 response inhibition control": "Inhibition",
    "abstract weight  15 task performance cognitive": "Cognitive control",
    "abstract weight  8 mpfc social medial": "Social cognition",
    "abstract weight  40 face faces facial": "Face processing",
    "abstract weight  26 emotional amygdala negative": "Emotion",
    "abstract weight  7 reward feedback striatum": "Reward",
}

# Define cognitive hierarchy groups for coloring y-labels
# (yellow highlight like in the reference figure)
SENSORY_MOTOR = {"Visual perception", "Motor", "Auditory processing"}
HIGHER_COGNITIVE = {"Social cognition", "Reward", "Emotion"}


def load_data():
    """Load the gradient matrix and stats."""
    g = pd.read_csv(GRADIENT_MATRIX_CSV, index_col=0)
    s = pd.read_csv(STATS_CSV)
    
    # CRITICAL FIX: In build_matrix, bins are ordered by percentile of
    # Coupling_Strength from LOW to HIGH (bin 0-5 = weakest coupling,
    # bin 95-100 = strongest coupling).
    # The reference paper (Preti & Van De Ville 2019) puts STRONG coupling
    # on the LEFT. So we need to REVERSE the column order.
    g = g[g.columns[::-1]]
    
    return g, s


def clean_labels(g):
    """Rename index labels to clean display names."""
    new_index = []
    for old in g.index:
        clean = LABEL_MAP.get(old, old)
        new_index.append(clean)
    g.index = new_index
    return g


def sort_by_peak(g, z_thresh=3.1):
    """Sort topics by weighted peak position along the gradient (left→right)."""
    positions = []
    for topic in g.index:
        row = g.loc[topic].values.copy()
        # Weight by values above threshold
        weights = np.maximum(row - z_thresh, 0)
        if weights.sum() > 0:
            pos = np.average(range(len(row)), weights=weights)
        else:
            pos = np.argmax(row)
        positions.append(pos)
    order = np.argsort(positions)
    return g.iloc[order]


def remove_noisy_topic(g):
    """
    Remove overly broad topics like 'Cognitive control' (task performance cognitive)
    that span the entire gradient and obscure the diagonal structure.
    You can comment this out if you want to keep all topics.
    """
    drop = []
    for topic in g.index:
        row = g.loc[topic].values
        # If >60% of bins are above threshold, it's too broad
        frac_above = np.mean(row > Z_THRESHOLD)
        if frac_above > 0.55:
            drop.append(topic)
            print(f"  [Removed broad topic] '{topic}' ({frac_above:.0%} bins > threshold)")
    if drop:
        g = g.drop(drop)
    return g


def plot_publication_heatmap(g, stats_df, path_prefix):
    """
    Create publication-quality heatmap matching Preti & Van De Ville style.
    """
    data = g.values.copy()
    mask = data < Z_THRESHOLD
    data_masked = np.where(mask, np.nan, data)

    n_topics, n_bins = data.shape
    
    # ── Figure setup ──────────────────────────────────────────────────────
    fig_height = max(6, n_topics * 0.42 + 1.5)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    
    # ── Colormap: white → light gray → dark gray → black ─────────────────
    colors_list = ["#FFFFFF", "#D8D8D8", "#A0A0A0", "#686868", "#383838", "#000000"]
    cmap = mcolors.LinearSegmentedColormap.from_list("paper_gray", colors_list, N=256)
    cmap.set_bad(color="white")  # NaN / below-threshold → white
    
    vmin = Z_THRESHOLD
    vmax = np.nanmax(data_masked) if np.any(~np.isnan(data_masked)) else 10
    
    # ── Draw heatmap ──────────────────────────────────────────────────────
    im = ax.imshow(
        data_masked, aspect="auto", cmap=cmap,
        vmin=vmin, vmax=vmax, interpolation="nearest",
    )
    
    # ── Grid lines (white) ────────────────────────────────────────────────
    for i in range(n_topics + 1):
        ax.axhline(i - 0.5, color="white", linewidth=0.8)
    for j in range(n_bins + 1):
        ax.axvline(j - 0.5, color="white", linewidth=0.8)
    
    # ── X-axis (percentile bins) ──────────────────────────────────────────
    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(g.columns, rotation=55, ha="right", fontsize=8,
                       fontfamily="Helvetica")
    ax.xaxis.set_tick_params(length=3, width=0.5, pad=2)
    
    # ── Y-axis (topic names) with colored highlights ──────────────────────
    ax.set_yticks(range(n_topics))
    y_labels = list(g.index)
    ax.set_yticklabels(y_labels, fontsize=9.5, fontfamily="Helvetica",
                       fontweight="bold")
    ax.yaxis.set_tick_params(length=0, pad=6)
    
    # Add colored background boxes for sensory-motor and higher-cognitive topics
    for idx, label in enumerate(y_labels):
        if label in SENSORY_MOTOR:
            bbox = FancyBboxPatch(
                (-0.5, idx - 0.45), 0.01, 0.9,
                boxstyle="round,pad=0.02",
                facecolor="#FFD700", edgecolor="none", alpha=0.5,
                transform=ax.get_yaxis_transform(),
                clip_on=False,
            )
            # Draw a yellow rectangle behind the label
            ax.annotate(
                "", xy=(-0.02, idx), xycoords=("axes fraction", "data"),
                annotation_clip=False,
            )
            # Use a yellow background on the tick label
            tick_label = ax.get_yticklabels()[idx]
            tick_label.set_bbox(dict(
                facecolor="#FFE44D", edgecolor="none", alpha=0.6,
                pad=2, boxstyle="round,pad=0.15"
            ))
        elif label in HIGHER_COGNITIVE:
            tick_label = ax.get_yticklabels()[idx]
            tick_label.set_bbox(dict(
                facecolor="#C8A2E8", edgecolor="none", alpha=0.45,
                pad=2, boxstyle="round,pad=0.15"
            ))
    
    # ── Axis labels ───────────────────────────────────────────────────────
    ax.set_xlabel(
        "Percentile along coupling gradient\n"
        r"($\leftarrow$ Strong coupling          Weak coupling $\rightarrow$)",
        fontsize=11, fontfamily="Helvetica", fontweight="bold",
        labelpad=10,
    )
    ax.set_ylabel(
        "NeuroSynth topic terms",
        fontsize=11, fontfamily="Helvetica", fontweight="bold",
        labelpad=10,
    )
    
    # ── Colorbar ──────────────────────────────────────────────────────────
    cbar = plt.colorbar(
        im, ax=ax, shrink=0.5, aspect=20, pad=0.02,
    )
    cbar.set_label("Z-stat", fontsize=10, fontfamily="Helvetica")
    cbar.ax.tick_params(labelsize=8)
    # Show threshold at bottom of colorbar
    cbar.ax.set_ylim(vmin, vmax)
    
    # ── Fine-tune layout ──────────────────────────────────────────────────
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    
    plt.tight_layout()
    
    # ── Save ──────────────────────────────────────────────────────────────
    for ext in [".pdf", ".png"]:
        fig.savefig(path_prefix + ext, dpi=300, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        print(f"  Saved: {path_prefix}{ext}")
    plt.close()


def plot_stats_bar(stats_df, path_prefix):
    """Create a horizontal bar chart of Spearman correlations."""
    # Clean labels
    stats_df = stats_df.copy()
    stats_df["topic_clean"] = stats_df["topic"].map(LABEL_MAP).fillna(stats_df["topic"])
    stats_df = stats_df.sort_values("rho")
    
    fig, ax = plt.subplots(figsize=(7, max(4, len(stats_df) * 0.35)))
    
    colors = ["#2166AC" if r < 0 else "#B2182B" for r in stats_df["rho"]]
    sig = stats_df.get("p_fdr", stats_df["p"])
    edge_colors = ["black" if p < 0.05 else "gray" for p in sig]
    
    bars = ax.barh(
        range(len(stats_df)), stats_df["rho"],
        color=colors, edgecolor=edge_colors, linewidth=0.8, height=0.7,
    )
    
    ax.set_yticks(range(len(stats_df)))
    ax.set_yticklabels(stats_df["topic_clean"], fontsize=9, fontfamily="Helvetica")
    ax.set_xlabel("Spearman ρ (coupling strength × topic z-stat)",
                  fontsize=10, fontfamily="Helvetica")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Add significance markers
    for i, (_, row) in enumerate(stats_df.iterrows()):
        p = row.get("p_fdr", row["p"])
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        if star:
            x_pos = row["rho"] + (0.01 if row["rho"] >= 0 else -0.01)
            ha = "left" if row["rho"] >= 0 else "right"
            ax.text(x_pos, i, star, va="center", ha=ha, fontsize=9,
                    fontweight="bold", color="black")
    
    plt.tight_layout()
    for ext in [".pdf", ".png"]:
        fig.savefig(path_prefix + "_stats" + ext, dpi=300, bbox_inches="tight",
                    facecolor="white")
        print(f"  Saved: {path_prefix}_stats{ext}")
    plt.close()


def main():
    print("=" * 60)
    print("Publication-quality heatmap generation")
    print("=" * 60)
    
    # Load data
    print("\nLoading gradient matrix...")
    g, stats = load_data()
    print(f"  {g.shape[0]} topics × {g.shape[1]} bins")
    
    # Clean labels
    g = clean_labels(g)
    print(f"  Labels cleaned")
    
    # Optionally remove overly broad topics
    g = remove_noisy_topic(g)
    
    # Re-sort by peak position
    g = sort_by_peak(g, Z_THRESHOLD)
    print(f"  Sorted by peak position: {g.shape[0]} topics remaining")
    
    # Plot
    print("\nGenerating heatmap...")
    plot_publication_heatmap(g, stats, OUTPUT_PREFIX)
    
    print("\nGenerating stats bar chart...")
    plot_stats_bar(stats, OUTPUT_PREFIX)
    
    print(f"\nDone!")


if __name__ == "__main__":
    main()