# ==============================================================================
# Combined Visualization: All Four Tests in Single Figure
# Layout: A B B // C D D (Horizontal arrangement with equal panel sizes)
# Primary output: PDF format (using standard pdf device)
# ==============================================================================

library(ggplot2)
library(dplyr)
library(patchwork)
library(scales)

# ---- Typography -------------------------------------------------------------
# One place for every font size. Panels previously overrode axis.text to 13
# while the base theme said 14, and in-panel annotations were set in geom units
# (size = 5, 5.5, 6.5, 8) that do not correspond to any of the theme sizes, so
# text was inconsistent from panel to panel. Everything below is in POINTS;
# annotations are converted with .pt so that `size = FS_ANNOT / .pt` renders at
# exactly FS_ANNOT points and therefore matches the axis text.
#
# ---- SIZING: why these numbers are large --------------------------------------
# The figure is exported at EXPORT_W inches and printed at roughly 7.1 inches
# (one full text width in a two-column layout), so every font is reduced on the
# page by a factor of 7.1 / EXPORT_W. The previous settings exported at 20
# inches, a reduction to 0.32, which rendered 14 pt axis text at about 4.5 pt on
# the page. Exporting closer to the printed size and enlarging the nominal sizes
# together put the text at roughly 9 to 12 pt where the reader sees it.
#
# To retarget: on-page size = FS x 7.1 / EXPORT_W.
EXPORT_W      <- 16   # inches; see ggsave at the end of this script
EXPORT_H      <- 10

FS_TITLE      <- 20   # ~8.9 pt on the page
FS_AXIS_TITLE <- 18   # ~8.0 pt
FS_AXIS_TEXT  <- 16   # ~7.1 pt
FS_LEGEND     <- 16   # ~7.1 pt
FS_ANNOT      <- 16   # in-panel statistics: same size as axis text
FS_STAR       <- 26   # significance asterisks
FS_MATRIX     <- 20   # confusion-matrix cell labels

theme_set(theme_classic(base_size = FS_AXIS_TITLE, base_family = "sans") +
            theme(
              plot.title = element_text(face = "bold", size = FS_TITLE, hjust = 0.5),
              axis.title = element_text(face = "bold", size = FS_AXIS_TITLE),
              axis.text = element_text(size = FS_AXIS_TEXT),
              # Legends sit between the title and the plot, as in the published
              # version. patchwork then reserves the same vertical strip in
              # every panel of the row, so panels without a legend stay aligned.
              legend.position = "top",
              legend.title = element_text(size = FS_LEGEND, face = "bold"),
              legend.text = element_text(size = FS_LEGEND),
              legend.margin = margin(t = 0, b = 2),
              panel.grid.major = element_line(color = "gray90", linewidth = 0.3),
              panel.grid.minor = element_blank(),
              plot.margin = margin(12, 14, 12, 14)
            ))

# ==============================================================================
# Setup Output Directory
# ==============================================================================

script_dir <- dirname(rstudioapi::getSourceEditorContext()$path)
output_dir <- file.path(script_dir, "output_figures")

if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
  cat(sprintf("Created output directory: %s\n", output_dir))
}

# ==============================================================================
# Load All Data with Error Checking
# ==============================================================================

cat("Loading all test data...\n")

# Test 1 data
test1_data <- read.csv("test_results/exported_data/test1_monotonicity_data.csv", 
                       stringsAsFactors = FALSE)
test1_stats <- read.csv("test_results/exported_data/test1_monotonicity_stats.csv", 
                        stringsAsFactors = FALSE)
cat(sprintf("  Test 1: Loaded %d rows\n", nrow(test1_data)))

# Test 2 data
test2_connections <- read.csv("test_results/exported_data/test2_separation_connections.csv", 
                              stringsAsFactors = FALSE)
test2_stats <- read.csv("test_results/exported_data/test2_separation_stats.csv", 
                        stringsAsFactors = FALSE)
test2_connections$connection_type <- factor(test2_connections$connection_type,
                                            levels = c("between", "within"),
                                            labels = c("Between", "Within"))
cat(sprintf("  Test 2: Loaded %d connections\n", nrow(test2_connections)))

# Test 3 data
test3_metrics <- read.csv("test_results/exported_data/test3_sensitivity_metrics.csv", 
                          stringsAsFactors = FALSE)
test3_valid <- test3_metrics %>% filter(!is.na(mean_coupling) & !is.infinite(mean_coupling))
cat(sprintf("  Test 3: Loaded %d valid configurations\n", nrow(test3_valid)))

# Test 4 data
test4_subjects <- read.csv("test_results/exported_data/test4_heterogeneity_subjects.csv", 
                           stringsAsFactors = FALSE)
test4_stats <- read.csv("test_results/exported_data/test4_heterogeneity_stats.csv", 
                        stringsAsFactors = FALSE)
test4_confusion <- read.csv("test_results/exported_data/test4_heterogeneity_confusion.csv", 
                            stringsAsFactors = FALSE)
cat(sprintf("  Test 4: Loaded %d subjects\n", nrow(test4_subjects)))

cat("Data loading complete!\n\n")

# ==============================================================================
# Panel A: Test 1 - Monotonicity (Mean Coupling vs G)
# ==============================================================================

lm_coupling <- lm(mean_coupling ~ G, data = test1_data)
r2_coupling <- summary(lm_coupling)$r.squared
test1_data$fitted_coupling <- predict(lm_coupling, test1_data)

annotation_text_a <- sprintf("R² = %.3f\nrho = %.3f, p < 0.001",
                             r2_coupling, test1_stats$spearman_rho)

panel_a <- ggplot(test1_data, aes(x = G, y = mean_coupling)) +
  geom_ribbon(aes(ymin = mean_coupling - std_coupling,
                  ymax = mean_coupling + std_coupling),
              fill = "#9467bd", alpha = 0.2) +
  geom_line(aes(y = fitted_coupling), color = "#9467bd",
            linewidth = 1.2, linetype = "dashed", alpha = 0.7) +
  geom_line(color = "#9467bd", linewidth = 1.8) +
  geom_point(color = "#9467bd", size = 4, shape = 16) +
  scale_x_continuous(breaks = seq(0.8, 1.2, 0.1)) +
  # Headroom so the annotation never sits on the ribbon or the fitted line.
  scale_y_continuous(labels = number_format(accuracy = 0.001),
                     expand = expansion(mult = c(0.05, 0.18))) +
  labs(title = "A. Monotonicity",
       x = "Global coupling G",
       y = "Coupling strength") +
  # The fitted line rises left-to-right, so the top-right corner is data.
  # Anchor to the top-LEFT, which is empty.
  annotate("text", x = -Inf, y = Inf,
           label = annotation_text_a,
           hjust = -0.08, vjust = 1.25, size = FS_ANNOT / .pt,
           color = "gray20", fontface = "italic", lineheight = 1.1)

cat("Panel A created\n")

# ==============================================================================
# Panel B: Test 2 - Separation (Box Plot)
# ==============================================================================

y_max <- max(test2_connections$coupling_strength)
y_min <- min(test2_connections$coupling_strength)
y_range <- y_max - y_min
y_sig <- y_max + 0.12 * y_range

sig_label <- "***"

panel_b <- ggplot(test2_connections, aes(x = connection_type, y = coupling_strength,
                                         fill = connection_type)) +
  geom_boxplot(alpha = 0.7, width = 0.5, outlier.size = 2, outlier.alpha = 0.5) +
  scale_fill_manual(values = c("#1f77b4", "#9467bd"), name = NULL) +
  labs(title = "B. Separation",
       x = NULL,
       y = "Coupling strength") +
  # Headroom for the bracket, the asterisks above it, and the effect-size
  # annotation, so that none of the three overprint each other.
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.22))) +
  annotate("segment", x = 1, xend = 2, y = y_sig, yend = y_sig,
           color = "black", linewidth = 1.2) +
  annotate("text", x = 1.5, y = y_sig + 0.03 * y_range,
           label = sig_label, size = FS_STAR / .pt, fontface = "bold") +
  annotate("text", x = 0.5, y = Inf,
           label = sprintf("Cohen's d = %.3f\np < 0.001", test2_stats$cohens_d),
           hjust = 0, vjust = 1.25, size = FS_ANNOT / .pt, color = "gray20",
           fontface = "italic", lineheight = 1.1)

cat("Panel B created\n")

# ==============================================================================
# Panel C: Test 2 - Separation (Distribution)
# ==============================================================================

panel_c <- ggplot(test2_connections, aes(x = coupling_strength, fill = connection_type)) +
  geom_histogram(aes(y = after_stat(density)),
                 bins = 30, alpha = 0.6, position = "identity") +
  geom_density(aes(color = connection_type), linewidth = 1.8, alpha = 0) +
  scale_fill_manual(values = c("#1f77b4", "#9467bd")) +
  scale_color_manual(values = c("#1f77b4", "#9467bd")) +
  labs(title = "C. Separation",
       x = "Coupling strength",
       y = "Density",
       fill = NULL,
       color = NULL) +
  geom_vline(xintercept = test2_stats$mean_between,
             color = "#1f77b4", linetype = "dashed", linewidth = 1.2, alpha = 0.7) +
  geom_vline(xintercept = test2_stats$mean_within,
             color = "#9467bd", linetype = "dashed", linewidth = 1.2, alpha = 0.7) +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.12))) +
  annotate("text", x = Inf, y = Inf,
           label = sprintf("p < 0.001"),
           hjust = 1.15, vjust = 1.6, size = FS_ANNOT / .pt, color = "gray20",
           fontface = "italic")

cat("Panel C created\n")

# ==============================================================================
# Panel D: Test 3 - Sensitivity Analysis
# ==============================================================================

overall_mean <- mean(test3_valid$mean_coupling, na.rm = TRUE)
overall_sd <- sd(test3_valid$mean_coupling, na.rm = TRUE)
cv_coupling <- overall_sd / overall_mean

# ---- Y-axis precision -------------------------------------------------------
# The configurations vary by ~2e-4, so accuracy = 0.0001 rounded three of the
# five ticks to the same string ("0.5100" three times). Choose the precision
# from the observed spread so every tick is distinct.
d_span <- diff(range(test3_valid$mean_coupling, na.rm = TRUE))
d_accuracy <- if (d_span < 5e-4) 0.00001 else if (d_span < 5e-3) 0.0001 else 0.001

# ---- Reference band ---------------------------------------------------------
# Panel D demonstrates INSENSITIVITY to hyperparameters, but ggplot autoscales
# to the 2e-4 spread, so near-identical values render as a dramatic zigzag --
# the panel visually contradicts the claim it is making. The subtitle states the
# spread in absolute terms so a reader can see the scale of the y-axis at a
# glance without reading tick labels.
# Reported to the console for the figure caption rather than printed as a
# subtitle, which would push panel D's plot area below those of E and F.
cat(sprintf("Panel D caption note: all %d configurations within %.1e of the mean (%.4f)\n",
            nrow(test3_valid), d_span, overall_mean))

panel_d <- ggplot(test3_valid, aes(x = factor(config_id), y = mean_coupling)) +
  annotate("rect", xmin = -Inf, xmax = Inf,
           ymin = overall_mean - overall_sd,
           ymax = overall_mean + overall_sd,
           fill = "gray80", alpha = 0.3) +
  geom_hline(yintercept = overall_mean,
             linetype = "dashed", color = "#9467bd", linewidth = 1.4, alpha = 0.8) +
  geom_line(aes(group = 1), color = "#9467bd", linewidth = 1.8, alpha = 0.6) +
  geom_point(color = "#9467bd", size = 4.5, shape = 16) +
  # Tick labels such as "0.50990" are seven characters wide and dominate a panel
  # this size. Plot the deviation from the mean in units of 1e-4 instead; the
  # mean itself is stated in the axis title, so no information is lost.
  scale_y_continuous(
    labels = function(v) sprintf("%+.1f", (v - overall_mean) / 1e-4)) +
  labs(title = "D. Sensitivity",
       x = "Configuration",
       y = sprintf("Deviation from %.3f (10^-4)", overall_mean)) +
  annotate("text", x = -Inf, y = Inf,
           label = sprintf("CV = %.2f%%", cv_coupling * 100),
           hjust = -0.1, vjust = 1.25, size = FS_ANNOT / .pt,
           color = "gray20", fontface = "italic") +
  theme(axis.text.x = element_text(angle = 0, hjust = 0.5))

cat("Panel D created\n")

# ==============================================================================
# Panel E: Test 4 - Heterogeneity (Scatter by Subject)
# ==============================================================================

test4_subjects$group_label <- factor(test4_subjects$true_group,
                                     levels = c(1, 2),
                                     labels = c(sprintf("Weak G=%.1f", test4_stats$G_weak),
                                                sprintf("Strong G=%.1f", test4_stats$G_strong)))

panel_e <- ggplot(test4_subjects, aes(x = subject_id, y = mean_coupling,
                                      color = group_label, shape = group_label)) +
  geom_point(size = 3.5, alpha = 0.7) +
  scale_color_manual(values = c("#1f77b4", "#9467bd")) +
  scale_shape_manual(values = c(16, 17)) +
  labs(title = "E. Heterogeneity",
       x = "Subject",
       y = "Coupling strength",
       color = NULL,
       shape = NULL) +
  geom_hline(yintercept = test4_stats$mean_coupling_weak,
             color = "#1f77b4", linetype = "dashed", linewidth = 1.2, alpha = 0.5) +
  geom_hline(yintercept = test4_stats$mean_coupling_strong,
             color = "#9467bd", linetype = "dashed", linewidth = 1.2, alpha = 0.5)

cat("Panel E created\n")

# ==============================================================================
# Panel F: Test 4 - Confusion Matrix
# ==============================================================================

conf_matrix_wide <- test4_confusion %>%
  mutate(
    true_label = factor(true_group,
                        levels = c("Weak", "Strong"),
                        labels = c("Weak", "Strong")),
    pred_label = factor(predicted_group,
                        levels = c("Weak", "Strong"),
                        labels = c("Weak", "Strong"))
  )

panel_f <- ggplot(conf_matrix_wide, aes(x = pred_label, y = true_label, fill = percentage)) +
  geom_tile(color = "white", linewidth = 2.5) +
  geom_text(aes(label = sprintf("%d\n(%.0f%%)", count, percentage)),
            size = FS_MATRIX / .pt, fontface = "bold", color = "darkgreen",
            lineheight = 1.1) +
  scale_fill_gradient(low = "white", high = "gray80",
                      limits = c(0, 100),
                      name = "Accuracy (%)") +
  labs(title = "F. Confusion matrix",
       x = "Predicted",
       y = "True") +
  # No coord_equal / aspect.ratio: the panel fills its cell like every other,
  # which is what keeps the two rows aligned.
  theme(panel.grid = element_blank(),
        axis.text = element_text(face = "bold"),
        legend.position = "none")

cat("Panel F created\n")

# ==============================================================================
# Combine All Panels with Equal Sizing
# ==============================================================================

cat("Combining panels...\n")

# ---- Alignment --------------------------------------------------------------
# Every panel previously carried aspect.ratio = 1, which forces a SQUARE plot
# area. patchwork allots each column the same total width, but the y-axis label
# widths differ between panels ("0.5739" is much wider than "0.2"), so the plot
# areas ended up different widths -- and, being square, different HEIGHTS. That
# is what left rows one and two visibly unaligned. With aspect.ratio removed,
# each plot area expands to fill its cell, so all six share one height per row
# and the two rows align exactly, as in the published version.
combined_plot <- (panel_a | panel_b | panel_c) /
  (panel_d | panel_e | panel_f) +
  plot_annotation(
    title = "Comprehensive Validation Results: Four Key Tests of Model Performance",
    theme = theme(
      plot.title = element_text(size = 26, face = "bold", hjust = 0.5,
                                margin = margin(b = 16))
    )
  ) +
  plot_layout(widths = c(1, 1, 1), heights = c(1, 1))

cat("Combined plot created\n")

# ==============================================================================
# Save PDF Output using standard pdf device
# ==============================================================================

output_file <- file.path(output_dir, "combined_all_tests_visualization.pdf")

cat(sprintf("Saving PDF to: %s\n", output_file))

# Use standard pdf device instead of cairo_pdf
ggsave(output_file, combined_plot,
       width = EXPORT_W, height = EXPORT_H, dpi = 300,
       device = "pdf",
       bg = "white")

cat(sprintf("\nPDF saved successfully: %s\n", output_file))

# Verify PDF was created
if (file.exists(output_file)) {
  file_size_mb <- file.info(output_file)$size / 1024^2
  cat(sprintf("  File size: %.2f MB\n", file_size_mb))
  cat("  PDF file verified and ready to open.\n")
} else {
  cat("  WARNING: PDF file was not created!\n")
}

cat("\n========================================\n")
cat("Combined Visualization Summary\n")
cat("========================================\n")
cat("Output format: PDF (standard device)\n")
cat("Layout: A B B // C D D (equal panel sizes)\n")
cat("Dimensions: 20 x 12 inches @ 300 DPI\n")
cat("\nTop row:\n")
cat("  Panel A: Test 1 - Monotonicity Test\n")
cat("  Panel B: Test 2 - Separation (Box Plot)\n")
cat("  Panel C: Test 2 - Separation (Distribution)\n")
cat("Bottom row:\n")
cat("  Panel D: Test 3 - Sensitivity Analysis\n")
cat("  Panel E: Test 4 - Heterogeneity (Subject Profiles)\n")
cat("  Panel F: Test 4 - Heterogeneity (Confusion Matrix)\n")
cat("========================================\n\n")
cat("Visualization complete! Please open the PDF file.\n")