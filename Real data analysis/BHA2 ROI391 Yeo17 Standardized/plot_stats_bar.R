# ==============================================================================
# Meta-Analytic Cognitive Decoding: Figure 5 (stats_bar)
# Spearman correlation between regional coupling strength and NeuroSynth
# topic activation maps. Publication-quality horizontal bar chart.
#
# Design goals:
#   - Double-column friendly aspect ratio (wider than tall)
#   - Larger, readable fonts matching the Visualize_real_data_results.R style
#   - Clear distinction between FDR-significant and non-significant topics
#   - Rho values labeled at bar ends for readability
#   - Consistent red-positive / blue-negative coloring
#
# ------------------------------------------------------------------------------
# REVISION 2026-08-04 (post-sampler-correction). Three changes:
#
#   1. TOPIC DROP LIST APPLIED. stats.csv contains all 25 generated topics;
#      neurosynth_coupling_analysis_v8.py reports 21, having dropped four
#      spatially scattered / non-cognitive topics. This script previously
#      plotted all 25, so the figure disagreed with the analysis and with the
#      manuscript. Two of the four dropped topics are FDR-significant, which is
#      why the figure said 10 significant where v8 said 8.
#
#   2. X-AXIS LIMITS ARE NOW DATA-DRIVEN. The old hardcoded c(-0.30, 0.28) was
#      sized for the pre-correction rho range and silently clipped Motor
#      (+0.334) and Eye movements/Sleep (+0.282) out of the figure -- the
#      "Removed 2 rows containing missing values" warnings. Limits are now
#      computed from the data, and a hard guard aborts if anything would still
#      fall outside the panel.
#
#   3. INPUT/OUTPUT PATHS ARE EXPLICIT. Previously the CSV was read relative to
#      getwd() while the figure was written relative to the RStudio editor
#      context, so input and output could resolve to different directories.
#      Both are now set in one place and echoed to the console.
# ==============================================================================

library(ggplot2)
library(dplyr)
library(scales)

# ---- Configuration ----------------------------------------------------------

# Path to the v8 output. Relative paths resolve against getwd().
stats_csv <- "stats.csv"

# Where figures are written. NULL = <script or working dir>/real_data_figures
output_dir <- NULL

# Base filename (no extension). v8 writes "stats_bar_final"; confirm which name
# HBCM_CMPB_v1.tex actually \includegraphics before changing this.
output_stem <- "stats_bar"

# Topics generated but NOT reported: spatially scattered / non-cognitive maps.
# MUST match the drop list in neurosynth_coupling_analysis_v8.py. Verify against
# the Python source before relying on this figure.
#
# NOTE FOR THE MANUSCRIPT: p_fdr in stats.csv is corrected over all 25 generated
# topics, not over the 21 reported here. Conversation 4 verified that
# recomputing BH over the kept 21 yields the identical significant set (8 either
# way, nothing near the boundary), so the values are left as computed. Section
# 3.3.3 should describe what the code does rather than imply the family was 21.
DROP_TOPICS <- c(
  "Cingulate cortex",
  "Stimulus repetition",
  "Cerebellum / Basal ganglia",
  "Eye movements / Sleep"
)

# REVISION 2026-08-11: set to FALSE. The drop list above is a hardcoded set of
# topic NAMES, not the output of any spatial-scatter computation, and it is
# applied after the statistics are computed. Two of the four names are
# FDR-significant, and one of them (Eye movements / Sleep, rho = +0.282) is the
# second-largest effect in the analysis. There is therefore no criterion that
# could be stated in the Methods if a reviewer asked how these four were
# identified. All 25 topics are now plotted; the block below still reports what
# WOULD have been dropped, for the record.
#
# Both reinstated significant topics are positive and sensorimotor in character,
# so including them enlarges and strengthens the positive pole (7 positive
# associations rather than 5) rather than weakening the result.
APPLY_TOPIC_DROP <- FALSE

# ---- Setup ------------------------------------------------------------------

# Matches the aesthetic used in Visualize_real_data_results.R.
# IMPORTANT: theme_set here *replaces* any previously-set theme from other scripts
# in the same R session (e.g. a sourced visualization script that set legend.position
# to "bottom"). This ensures reproducible output regardless of session history.
theme_set(theme_classic(base_size = 20, base_family = "sans") +
            theme(
              plot.title        = element_text(face = "bold", size = 24, hjust = 0),
              axis.title        = element_text(face = "bold", size = 21),
              axis.text         = element_text(size = 18),
              legend.position   = "top",
              legend.title      = element_text(size = 20, face = "bold"),
              legend.text       = element_text(size = 18),
              panel.grid.major  = element_line(color = "gray90", linewidth = 0.3),
              panel.grid.minor  = element_blank(),
              panel.border      = element_rect(color = "black", fill = NA, linewidth = 1),
              plot.margin       = margin(15, 20, 15, 15)
            ))

# Resolve output directory relative to the script location (RStudio) or cwd
if (is.null(output_dir)) {
  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable() &&
      !is.null(rstudioapi::getSourceEditorContext()$path) &&
      nzchar(rstudioapi::getSourceEditorContext()$path)) {
    script_dir <- dirname(rstudioapi::getSourceEditorContext()$path)
  } else {
    script_dir <- getwd()
  }
  output_dir <- file.path(script_dir, "real_data_figures")
}
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

# ---- Load data --------------------------------------------------------------

if (!file.exists(stats_csv)) {
  stop(sprintf(
    "Cannot find '%s'.\n  Working directory is: %s\n  Set stats_csv to a full path, or setwd() to the directory holding it.",
    stats_csv, getwd()))
}

stats <- read.csv(stats_csv, stringsAsFactors = FALSE)

cat(sprintf("Reading : %s\n", normalizePath(stats_csv)))
cat(sprintf("Writing : %s\n", normalizePath(output_dir)))
cat(sprintf("Loaded %d topics; %d significant after FDR correction.\n",
            nrow(stats), sum(stats$sig == "True")))

# Normalize the significance flag to a logical vector (handles 'True'/'False' strings)
stats$sig <- as.logical(as.character(stats$sig))

# ---- Apply the reported-topic filter ----------------------------------------

if (!APPLY_TOPIC_DROP) {
  would_drop <- stats[stats$topic %in% DROP_TOPICS, ]
  if (nrow(would_drop) > 0) {
    cat("\nTopic drop DISABLED. Retained topics that earlier versions removed:\n")
    for (i in seq_len(nrow(would_drop))) {
      cat(sprintf("   + %-28s rho = %+0.3f%s\n",
                  would_drop$topic[i], would_drop$rho[i],
                  ifelse(would_drop$sig[i], "   [FDR-significant]", "")))
    }
    cat(sprintf("Reporting all %d topics; %d significant.\n\n",
                nrow(stats), sum(stats$sig)))
  }
}

if (APPLY_TOPIC_DROP) {
  missing_drops <- setdiff(DROP_TOPICS, stats$topic)
  if (length(missing_drops) > 0) {
    warning(sprintf(
      "DROP_TOPICS names not present in %s (topic set may have changed): %s",
      stats_csv, paste(missing_drops, collapse = ", ")))
  }
  n_before <- nrow(stats)
  dropped  <- stats[stats$topic %in% DROP_TOPICS, ]
  stats    <- stats[!stats$topic %in% DROP_TOPICS, ]
  
  cat(sprintf("\nDropped %d of %d topics (not reported in the analysis):\n",
              nrow(dropped), n_before))
  if (nrow(dropped) > 0) {
    for (i in seq_len(nrow(dropped))) {
      cat(sprintf("   - %-28s rho = %+0.3f%s\n",
                  dropped$topic[i], dropped$rho[i],
                  ifelse(dropped$sig[i], "   [was FDR-significant]", "")))
    }
  }
  cat(sprintf("Reporting %d topics; %d significant.\n\n",
              nrow(stats), sum(stats$sig)))
}

# ---- Prepare plotting columns -----------------------------------------------

plot_df <- stats %>%
  mutate(
    direction = ifelse(rho >= 0, "Positive", "Negative"),
    # Four-level fill to distinguish sign and significance
    fill_grp  = factor(
      case_when(
        rho >= 0 &  sig ~ "Pos-Sig",
        rho >= 0 & !sig ~ "Pos-NS",
        rho <  0 &  sig ~ "Neg-Sig",
        rho <  0 & !sig ~ "Neg-NS"
      ),
      levels = c("Neg-Sig", "Neg-NS", "Pos-NS", "Pos-Sig")
    ),
    # Significance marker
    sig_mark  = case_when(
      p_fdr < 0.001 ~ "***",
      p_fdr < 0.01  ~ "**",
      p_fdr < 0.05  ~ "*",
      TRUE          ~ ""
    ),
    # Combined label: rho value + stars (stars go on the outer side of the value)
    rho_text  = sprintf("%+.3f", rho),
    label_txt = ifelse(
      rho >= 0,
      paste0(rho_text, sig_mark),   # e.g. "+0.334***"
      paste0(sig_mark, rho_text)    # e.g. "***-0.200"
    ),
    # Label position just past the bar end
    label_pos = rho + ifelse(rho >= 0, 0.010, -0.010),
    hjust_val = ifelse(rho >= 0, 0, 1),
    # Bold label for significant topics
    label_face = ifelse(sig, "bold", "plain"),
    # Bold y-axis label for significant topics
    topic_face = ifelse(sig, "bold", "plain")
  ) %>%
  arrange(rho) %>%
  mutate(topic = factor(topic, levels = topic))

# ---- Color palette ----------------------------------------------------------
# Deep red/blue for significant, muted red/blue for non-significant.
fill_values <- c(
  "Neg-Sig" = "#0D47A1",   # deep blue
  "Neg-NS"  = "#90CAF9",   # light blue
  "Pos-NS"  = "#FFAB91",   # light red/salmon
  "Pos-Sig" = "#C62828"    # deep red
)

# ---- Build a face lookup so significant tick labels render bold -------------
# (ggplot2 warns that vectorized element_text() is unsupported. It works, and
# the alternative requires an ggtext dependency; left as-is deliberately.)
face_lookup <- plot_df$topic_face
names(face_lookup) <- as.character(plot_df$topic)

# ---- Axis limits: derived from the data, never hardcoded --------------------
# Headroom past the label anchor for the label text itself ("+0.334***").
label_headroom <- 0.075

x_lim <- c(
  min(-0.05, min(plot_df$label_pos) - label_headroom),
  max( 0.05, max(plot_df$label_pos) + label_headroom)
)
# Round outward to a tidy 0.05 grid
x_lim <- c(floor(x_lim[1] / 0.05) * 0.05, ceiling(x_lim[2] / 0.05) * 0.05)

x_breaks <- seq(ceiling(x_lim[1] / 0.05) * 0.05,
                floor(x_lim[2] / 0.05) * 0.05,
                by = 0.05)

# GUARD: refuse to emit a figure that silently omits a bar. This is the check
# that would have caught the pre-correction hardcoded limit.
clipped <- plot_df$topic[plot_df$rho < x_lim[1] | plot_df$rho > x_lim[2]]
if (length(clipped) > 0) {
  stop(sprintf("Axis limits [%.3f, %.3f] would clip %d bar(s): %s",
               x_lim[1], x_lim[2], length(clipped),
               paste(clipped, collapse = ", ")))
}
cat(sprintf("Axis limits: [%.2f, %.2f]  (rho range [%.3f, %.3f])\n",
            x_lim[1], x_lim[2], min(plot_df$rho), max(plot_df$rho)))

# ---- Main plot --------------------------------------------------------------

p_stats <- ggplot(plot_df, aes(x = rho, y = topic, fill = fill_grp)) +
  # Reference line at zero
  geom_vline(xintercept = 0, color = "gray30", linewidth = 0.7) +
  # Bars
  geom_col(width = 0.72, color = "gray25", linewidth = 0.5, alpha = 0.95) +
  # Combined rho + stars labels at bar ends. Split into sig/non-sig
  # so fontface can be set constant per layer (bold vs plain).
  geom_text(data = subset(plot_df, sig),
            aes(x = label_pos, label = label_txt, hjust = hjust_val),
            size = 5.5, color = "gray10", fontface = "bold") +
  geom_text(data = subset(plot_df, !sig),
            aes(x = label_pos, label = label_txt, hjust = hjust_val),
            size = 5.2, color = "gray25", fontface = "plain") +
  scale_fill_manual(
    values = fill_values,
    breaks = c("Pos-Sig", "Pos-NS", "Neg-NS", "Neg-Sig"),
    labels = c("Positive, FDR-significant",
               "Positive, n.s.",
               "Negative, n.s.",
               "Negative, FDR-significant"),
    name   = NULL,
    guide  = guide_legend(nrow = 1,
                          override.aes = list(color = "gray25"))
  ) +
  scale_x_continuous(
    limits = x_lim,
    breaks = x_breaks,
    labels = number_format(accuracy = 0.01),
    expand = expansion(mult = c(0, 0))
  ) +
  labs(
    x = expression(paste("Spearman ", rho,
                         " (regional coupling strength \u00d7 topic z-stat)")),
    y = NULL,
    # Significance star key shown as the plot subtitle (under the title,
    # above the legend). This is simpler and more robust than trying to
    # coax ggplot into showing two separate legends in one row.
    subtitle = expression(paste(
      "FDR significance:   ",
      bold("*"), " ", italic(p), " < 0.05         ",
      bold("**"), " ", italic(p), " < 0.01         ",
      bold("***"), " ", italic(p), " < 0.001"
    ))
  ) +
  theme(
    plot.subtitle      = element_text(size = 16, color = "gray25",
                                      hjust = 0.5,
                                      margin = margin(t = 2, b = 8)),
    axis.text.y        = element_text(
      size = 17,
      color = "gray15",
      face  = face_lookup[levels(plot_df$topic)]
    ),
    axis.text.x        = element_text(size = 17, color = "gray20"),
    axis.title.x       = element_text(size = 20, face = "bold",
                                      margin = margin(t = 10)),
    panel.grid.major.x = element_line(color = "gray92", linewidth = 0.35),
    panel.grid.major.y = element_blank(),
    legend.position    = "top",
    legend.direction   = "horizontal",
    legend.box         = "horizontal",
    legend.justification = "center",
    legend.margin      = margin(t = 2, b = 2),
    legend.key.size    = unit(0.9, "cm"),
    legend.text        = element_text(size = 16),
    plot.margin        = margin(12, 20, 12, 10)
  )

# ---- Final belt-and-braces: lock legend to the top ---------------------------
# Put this AFTER every other theme() so nothing in the session state can
# override it (e.g. a previously sourced theme_set() call).
p_stats <- p_stats + theme(
  legend.position      = "top",
  legend.direction     = "horizontal",
  legend.box           = "horizontal",
  legend.justification = "center"
)

# ---- Save -------------------------------------------------------------------

output_pdf <- file.path(output_dir, paste0(output_stem, ".pdf"))
output_png <- file.path(output_dir, paste0(output_stem, ".png"))

# 14 x 10.5 inches: double-column-spanning, sized for 25 rows. The previous
# height of 9 was set for 21 rows and crowds the tick labels at 25.
fig_w <- 14
fig_h <- 10.5
pdf(output_pdf, width = fig_w, height = fig_h)
print(p_stats)
dev.off()
cat(sprintf("\u2713 PDF saved: %s\n", output_pdf))

ggsave(output_png, p_stats,
       width = fig_w, height = fig_h, dpi = 300, bg = "white")
cat(sprintf("\u2713 PNG saved: %s\n", output_png))

# ---- Summary ----------------------------------------------------------------
cat("\n========================================\n")
cat("Meta-Analytic Cognitive Decoding Summary\n")
cat("========================================\n")
cat(sprintf("Topics plotted          : %d\n", nrow(plot_df)))
if (APPLY_TOPIC_DROP) {
  cat(sprintf("Topics dropped          : %d\n", length(DROP_TOPICS)))
}
cat(sprintf("FDR-significant         : %d\n", sum(plot_df$sig)))
cat(sprintf("   Positive (red)       : %d\n", sum(plot_df$sig & plot_df$rho > 0)))
cat(sprintf("   Negative (blue)      : %d\n", sum(plot_df$sig & plot_df$rho < 0)))
cat(sprintf("Rho range               : [%.3f, %.3f]\n",
            min(plot_df$rho), max(plot_df$rho)))
cat("========================================\n")