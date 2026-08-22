# ==============================================================================
# Enhanced Real Data Analysis: Combined Publication-Quality Figure
# Hierarchical Spike-and-Slab MCMC Results
# Professional Design with Data-Driven Color Intensity
#
# ------------------------------------------------------------------------------
# REVISION 2026-08-04 (post-sampler-correction, Stage3 v7.0 outputs). Changes:
#
#   1. PANEL C F-TEST REMOVED. The script computed
#        f_stat  <- var_region / var_subject
#        p_value <- pf(f_stat, df1 = n_rois - 1, df2 = n_subjects - 1, ...)
#      and annotated the panel "p < 0.001***". This test is not valid: these are
#      posterior variance COMPONENTS from a hierarchical decomposition, not
#      independent sample variances from normal samples, so the F reference
#      distribution does not apply. It also hardcoded n_subjects = 30 (a pilot
#      leftover; the analysis is 136). On the corrected decomposition it returns
#      F = 0.856, p = 0.75 (n=30) or p = 0.87 (n=136) -- non-significant, and in
#      the opposite direction to the annotation it printed. Panel C now reports
#      the proportional variance split with no significance claim.
#
#   2. PANEL C READS THE v7.0 LABELS. Stage3 v7.0 writes Source values
#      "Region" / "Subject" / "Residual"; the script expected "Region_Level" /
#      "Subject_Level". Every level failed to match, so factor() produced all-NA
#      and the subset returned a length-3 vector -- the
#      "the condition has length > 1" error. All three components are now shown.
#
#   3. PANEL A AXIS LIMITS ARE DATA-DRIVEN. The hardcoded limits = c(0.15, 0.55)
#      were sized for the pre-correction coupling distribution (mean 0.328).
#      Corrected coupling spans 0.356-0.652, so every ROI above 0.55 was being
#      silently dropped from the boxplots while the lower half of the axis sat
#      empty. A guard now aborts rather than clipping.
#
#   4. CLOSING SUMMARY TEXT CORRECTED. It asserted regional architecture was the
#      primary source of variation with individual differences secondary. The
#      corrected decomposition reverses this: between-subject is slightly
#      LARGER (46.6% vs 39.9%).
#
#   5. PATHS MADE EXPLICIT. rstudioapi::getSourceEditorContext() errors under
#      Rscript and resolves output to the editor's directory rather than the
#      data directory when it does work.
# ==============================================================================

library(ggplot2)
library(dplyr)
library(patchwork)
library(scales)
library(tidyr)

# Enhanced academic publication theme with larger fonts
theme_set(theme_classic(base_size = 20, base_family = "sans") +
            theme(
              plot.title = element_text(face = "bold", size = 24, hjust = 0),
              axis.title = element_text(face = "bold", size = 20),
              axis.text = element_text(size = 18),
              legend.position = "top",
              legend.title = element_text(size = 20, face = "bold"),
              legend.text = element_text(size = 18),
              panel.grid.major = element_line(color = "gray90", linewidth = 0.3),
              panel.grid.minor = element_blank(),
              panel.border = element_rect(color = "black", fill = NA, linewidth = 1),
              plot.margin = margin(15, 15, 15, 15)
            ))

# ==============================================================================
# Setup Output Directory
# ==============================================================================

# Set output_dir explicitly to pin the destination regardless of how the script
# is invoked. NULL = <script dir if in RStudio, else working dir>/real_data_figures
output_dir <- NULL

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

if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
  cat(sprintf("Created output directory: %s\n", output_dir))
}

# ==============================================================================
# Load Real Data
# ==============================================================================

cat("\n========================================\n")
cat("Loading Data and Creating Visualizations\n")
cat("========================================\n\n")

if (!file.exists("roi_data_complete.csv")) {
  stop(sprintf(paste0("Cannot find 'roi_data_complete.csv'.\n",
                      "  Working directory is: %s\n",
                      "  setwd() to the directory holding the Stage3 CSVs."), getwd()))
}

data_roi <- read.csv("roi_data_complete.csv")

cat(sprintf("Reading from: %s\n", getwd()))
cat(sprintf("Writing to  : %s\n", output_dir))
cat(sprintf("Loaded %d ROIs across %d networks\n", 
            nrow(data_roi), 
            length(unique(data_roi$Network_ID))))

# ==============================================================================
# Smart Color Scheme: Maintain Network Order, Color by Coupling Strength
# ==============================================================================

# Define original Yeo 17 network order (by functional systems)
network_order <- c("VisualA", "VisualB", 
                   "SomatomotorA", "SomatomotorB",
                   "DorsalAttentionA", "DorsalAttentionB",
                   "VentralAttentionA", "VentralAttentionB",
                   "LimbicA", "LimbicB",
                   "FrontoparietalA", "FrontoparietalB", "FrontoparietalC",
                   "DefaultA", "DefaultB", "DefaultC",
                   "TemporalPole")

# Calculate mean coupling strength for each network
network_stats <- data_roi %>%
  group_by(Network_Name) %>%
  summarise(Mean_Coupling = mean(Coupling_Strength, na.rm = TRUE)) %>%
  ungroup()

# Find the range of coupling strengths
min_coupling <- min(network_stats$Mean_Coupling)
max_coupling <- max(network_stats$Mean_Coupling)

# Create color mapping: maintain network order but assign colors by coupling strength
network_colors <- sapply(network_order, function(net) {
  coupling_value <- network_stats$Mean_Coupling[network_stats$Network_Name == net]
  
  # Normalize coupling strength to [0, 1]
  normalized_value <- (coupling_value - min_coupling) / (max_coupling - min_coupling)
  
  # Map to blue gradient: light blue (#E3F2FD) to dark blue (#0D47A1)
  # Use colorRamp to interpolate
  color_ramp <- colorRamp(c("#E3F2FD", "#0D47A1"))
  rgb_values <- color_ramp(normalized_value) / 255
  rgb(rgb_values[1], rgb_values[2], rgb_values[3])
})

# Set proper factor ordering (original network order, reversed for horizontal boxplot)
data_roi$Network_Name <- factor(data_roi$Network_Name, 
                                levels = rev(network_order))

# ==============================================================================
# Panel A: Horizontal Boxplot of Coupling Strength by Network
# Colors Reflect Coupling Strength While Maintaining Network Grouping
# ==============================================================================

overall_coupling_mean <- mean(data_roi$Coupling_Strength, na.rm = TRUE)
overall_coupling_sd <- sd(data_roi$Coupling_Strength, na.rm = TRUE)

# ---- Panel A x-axis: derived from the data, never hardcoded ------------------
# Boxplot whiskers and outliers must all fit, so pad the observed range.
coupling_rng <- range(data_roi$Coupling_Strength, na.rm = TRUE)
a_pad  <- 0.05
a_lim  <- c(floor((coupling_rng[1] - a_pad) / 0.05) * 0.05,
            ceiling((coupling_rng[2] + a_pad) / 0.05) * 0.05)
a_brks <- seq(a_lim[1], a_lim[2], by = 0.05)

# GUARD: refuse to emit a figure that silently omits data points.
a_clipped <- sum(data_roi$Coupling_Strength < a_lim[1] |
                   data_roi$Coupling_Strength > a_lim[2], na.rm = TRUE)
if (a_clipped > 0) {
  stop(sprintf("Panel A limits [%.2f, %.2f] would clip %d of %d ROIs.",
               a_lim[1], a_lim[2], a_clipped, nrow(data_roi)))
}
cat(sprintf("Panel A x-limits: [%.2f, %.2f]  (coupling range [%.4f, %.4f])\n",
            a_lim[1], a_lim[2], coupling_rng[1], coupling_rng[2]))

p1 <- ggplot(data_roi, aes(y = Network_Name, x = Coupling_Strength, fill = Network_Name)) +
  geom_boxplot(outlier.shape = 21, outlier.size = 2.5, outlier.alpha = 0.5,
               alpha = 0.8, linewidth = 0.6, outlier.stroke = 0.8,
               color = "gray30") +
  geom_vline(xintercept = overall_coupling_mean, 
             linetype = "dashed", color = "#0D47A1", linewidth = 1.2) +
  scale_fill_manual(values = network_colors) +
  scale_x_continuous(labels = number_format(accuracy = 0.01),
                     limits = a_lim,
                     breaks = a_brks) +
  labs(
    title = "A",
    y = "Brain Network (Yeo 17 Parcellation)",
    x = "Regional Coupling Strength"
  ) +
  annotate("text", 
           x = a_lim[2] - 0.01, y = 17, 
           label = sprintf("Overall:\nµ = %.3f ± %.3f", 
                           overall_coupling_mean, overall_coupling_sd),
           hjust = 1, vjust = 1,
           size = 7, color = "gray20",
           fontface = "italic") +
  theme(
    plot.title = element_text(hjust = 0, size = 26, face = "bold"),
    axis.text.y = element_text(size = 17, hjust = 1, color = "gray20"),
    axis.title.y = element_text(size = 21, face = "bold"),
    axis.title.x = element_text(size = 21, face = "bold"),
    panel.grid.major.x = element_line(color = "gray90", linewidth = 0.4),
    panel.grid.major.y = element_blank(),
    legend.position = "none"
  )

# ==============================================================================
# Load Individual Differences Data
# ==============================================================================

data_subject <- read.csv("subject_effects_data.csv")
data_variance <- read.csv("variance_decomposition.csv")

cat(sprintf("Loaded data for %d subjects\n", nrow(data_subject)))

# ==============================================================================
# Panel B: Subject Effects Distribution
# Solid Purple Color (#9467bd from Combined_Visualization.R)
# ==============================================================================

subject_mean <- mean(data_subject$Effect_Mean)
subject_sd <- sd(data_subject$Effect_Mean)
n_subjects <- nrow(data_subject)

p2 <- ggplot(data_subject, aes(x = Effect_Mean)) +
  geom_histogram(aes(y = after_stat(density)), 
                 bins = 12, 
                 fill = "#9467bd", 
                 alpha = 0.7, 
                 color = "gray30",
                 linewidth = 0.6) +
  geom_density(color = "#7a4fa0", linewidth = 2, alpha = 0.9) +
  geom_vline(xintercept = subject_mean, 
             linetype = "dashed", 
             color = "#7a4fa0", 
             linewidth = 1.2) +
  labs(
    title = "B",
    x = "Subject-Specific Effect",
    y = "Density"
  ) +
  annotate("text", 
           x = Inf, y = Inf,
           label = sprintf("N = %d\nmean = %.4f\nSD = %.4f",
                           n_subjects, subject_mean, subject_sd),
           hjust = 1.1, vjust = 1.3,
           size = 7,
           color = "gray20",
           fontface = "italic") +
  theme(
    plot.title = element_text(hjust = 0, size = 26, face = "bold"),
    axis.title.x = element_text(size = 21, face = "bold"),
    axis.title.y = element_text(size = 21, face = "bold"),
    panel.grid.major.x = element_line(color = "gray90", linewidth = 0.4),
    panel.grid.major.y = element_line(color = "gray90", linewidth = 0.4)
  )

# ==============================================================================
# Panel C: Variance Decomposition with Statistical Significance
# Single Solid Purple Color (#9467bd - No Gradient)
# ==============================================================================

# Stage3 v7.0 writes Source values "Region" / "Subject" / "Residual".
# Accept the v7.0 names and fail loudly if the contract changes again rather
# than silently producing all-NA (which is what the previous hardcoded
# "Region_Level" / "Subject_Level" levels did).
expected_sources <- c("Region", "Subject", "Residual")
if (!setequal(data_variance$Source, expected_sources)) {
  stop(sprintf(paste0("variance_decomposition.csv has unexpected Source values.\n",
                      "  found   : %s\n  expected: %s"),
               paste(data_variance$Source, collapse = ", "),
               paste(expected_sources, collapse = ", ")))
}

data_variance$Source <- factor(data_variance$Source,
                               levels = expected_sources,
                               labels = c("Region", "Subject", "Residual"))

# Proportional split -- this is what the manuscript reports.
total_variance <- sum(data_variance$Variance)
data_variance$Pct <- 100 * data_variance$Variance / total_variance

# Kept for the closing summary.
sd_ratio <- data_variance$SD[data_variance$Source == "Subject"] /
  data_variance$SD[data_variance$Source == "Region"]

# NOTE: no significance test is performed here, deliberately. The previous
# version ran an F-test on these two variance components and annotated the panel
# "p < 0.001***". Variance components from a hierarchical posterior are not
# independent sample variances, so the F reference distribution does not apply;
# the test also hardcoded n_subjects = 30 against a 136-subject analysis. See
# the revision header. The proportional split is reported without a p-value.

p3 <- ggplot(data_variance, aes(x = Source, y = Pct)) +
  geom_col(width = 0.65, alpha = 0.8, fill = "#9467bd", color = "gray30", linewidth = 0.7) +
  geom_text(aes(label = sprintf("%.1f%%\n(SD %.4f)", Pct, SD)),
            vjust = -0.35, size = 6, fontface = "bold", color = "gray20",
            lineheight = 0.95) +
  scale_y_continuous(limits = c(0, 100),
                     expand = expansion(mult = c(0, 0.20)),
                     breaks = seq(0, 100, 20)) +
  labs(
    title = "C",
    x = "Variance Source",
    y = "Share of Total Variance (%)"
  ) +
  theme(
    plot.title = element_text(hjust = 0, size = 26, face = "bold"),
    axis.title.x = element_text(size = 21, face = "bold"),
    axis.title.y = element_text(size = 21, face = "bold"),
    axis.text.x = element_text(size = 18),
    panel.grid.major.y = element_line(color = "gray90", linewidth = 0.4),
    panel.grid.major.x = element_blank(),
    legend.position = "none"
  )

# ==============================================================================
# Combine All Panels with Enhanced Layout
# ==============================================================================

combined_figure <- p1 + (p2 / p3) +
  plot_layout(widths = c(2.2, 1)) +
  plot_annotation(
    title = "Structure-Function Coupling Analysis: Network-Level Patterns and Individual Differences",
    theme = theme(
      plot.title = element_text(size = 24, face = "bold", hjust = 0.5, margin = margin(b = 15))
    )
  )

# ==============================================================================
# Save Combined Figure as PDF
# ==============================================================================

output_file_pdf <- file.path(output_dir, "combined_network_individual_analysis.pdf")

cat("\nSaving high-quality PDF figure...\n")

pdf(output_file_pdf, width = 18, height = 11)
print(combined_figure)
dev.off()

cat(sprintf("✓ Combined figure saved as PDF: %s\n", output_file_pdf))

if (file.exists(output_file_pdf)) {
  file_size_mb <- file.info(output_file_pdf)$size / 1024^2
  cat(sprintf("  File size: %.2f MB\n", file_size_mb))
  cat("  PDF file verified and ready for publication.\n")
} else {
  cat("  WARNING: PDF file was not created!\n")
}

output_file_png <- file.path(output_dir, "combined_network_individual_analysis.png")
ggsave(output_file_png, combined_figure, 
       width = 18, height = 11, dpi = 300, bg = "white")
cat(sprintf("✓ Combined figure saved as PNG: %s\n", output_file_png))

# ==============================================================================
# Statistical Summary
# ==============================================================================

cat("\n========================================\n")
cat("Statistical Summary\n")
cat("========================================\n\n")

cat("Network-Level Analysis:\n")
cat(sprintf("  Overall coupling strength: %.4f ± %.4f\n", 
            overall_coupling_mean, overall_coupling_sd))
cat(sprintf("  Number of networks: %d\n", length(unique(data_roi$Network_ID))))
cat(sprintf("  Range: [%.4f, %.4f]\n", 
            min(data_roi$Coupling_Strength), max(data_roi$Coupling_Strength)))

cat("\nIndividual Differences:\n")
cat(sprintf("  Sample size: %d subjects\n", n_subjects))
cat(sprintf("  Region-level SD  : %.6f  (%.1f%% of total variance)\n",
            data_variance$SD[data_variance$Source == "Region"],
            data_variance$Pct[data_variance$Source == "Region"]))
cat(sprintf("  Subject-level SD : %.6f  (%.1f%% of total variance)\n",
            data_variance$SD[data_variance$Source == "Subject"],
            data_variance$Pct[data_variance$Source == "Subject"]))
cat(sprintf("  Residual SD      : %.6f  (%.1f%% of total variance)\n",
            data_variance$SD[data_variance$Source == "Residual"],
            data_variance$Pct[data_variance$Source == "Residual"]))
cat(sprintf("  SD Ratio (Subject/Region): %.3f\n", sd_ratio))

cat("\nColor Scheme Information:\n")
cat("Panel A: Network order preserved (functional system grouping)\n")
cat("         Color intensity reflects mean coupling strength per network\n")
cat("  - Lighter blue = Lower coupling strength\n")
cat("  - Darker blue = Higher coupling strength\n")
cat("Panels B & C: Solid purple color (#9467bd) for consistency\n")
cat("  - Panel B: Purple histogram with darker purple density line\n")
cat("  - Panel C: Single purple color for both bars (no gradient)\n")

cat("\nInterpretation: regional architecture and between-subject differences contribute\n")
cat("comparably to coupling strength variation, with the between-subject component\n")
cat("slightly larger in this young adult sample. (The earlier claim that regional\n")
cat("variation exceeds between-subject variation at p < 0.001 rested on a Stage3 bug\n")
cat("that compared subject effects on the log-odds scale to region coupling on the\n")
cat("probability scale; it does not survive the corrected decomposition.)\n")

cat("\n========================================\n")
cat("Figure Specifications\n")
cat("========================================\n")
cat("Format: PDF (publication-ready)\n")
cat("Dimensions: 18 × 11 inches\n")
cat("Layout: Panel A (2 rows) | Panels B & C (stacked)\n")
cat("Color scheme: Data-driven intensity with preserved network grouping\n")
cat("Font sizes: Title 20pt, Axes 17pt, Text 14-16pt\n")
cat("========================================\n\n")
cat("Visualization Complete!\n")