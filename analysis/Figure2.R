# Figure 2. Chain 1 for all panels. Run in the directory containing the CSV files.
library(ggplot2)
library(dplyr)
library(patchwork)
library(scales)

EXPORT_W      <- 16
EXPORT_H      <- 10

FS_TITLE      <- 20
FS_AXIS_TITLE <- 18
FS_AXIS_TEXT  <- 16
FS_LEGEND     <- 16
FS_ANNOT      <- 16
FS_MATRIX     <- 20

theme_set(theme_classic(base_size = FS_AXIS_TITLE, base_family = "sans") +
            theme(
              plot.title = element_text(face = "bold", size = FS_TITLE, hjust = 0.5),
              axis.title = element_text(face = "bold", size = FS_AXIS_TITLE),
              axis.text = element_text(size = FS_AXIS_TEXT),
              legend.position = "top",
              legend.title = element_text(size = FS_LEGEND, face = "bold"),
              legend.text = element_text(size = FS_LEGEND),
              legend.margin = margin(t = 0, b = 2),
              panel.grid.major = element_line(color = "gray90", linewidth = 0.3),
              panel.grid.minor = element_blank(),
              plot.margin = margin(12, 14, 12, 14)
            ))

cfg=read.csv("Figure2_Configurations.csv")
pan=read.csv("Figure2_Panels.csv")[1,]
test1_data=with(cfg[1:17,],data.frame(G=G_panel_A,mean_coupling=chain1,std_coupling=chain1_SD))
test1_stats=list(spearman_rho=pan$A_Spearman_rho)
test2_connections=read.csv("Figure2_Connections.csv")
test2_connections$coupling_strength=test2_connections$chain1
test2_stats=list(cohens_d=pan$BC_d,mean_between=mean(subset(test2_connections,connection_type=="between")$chain1),mean_within=mean(subset(test2_connections,connection_type=="within")$chain1))
test2_connections$connection_type=factor(test2_connections$connection_type,levels=c("between","within"),labels=c("Between","Within"))
test3_valid=data.frame(config_id=1:8,mean_coupling=cfg$chain1[19:26])
test4_subjects=read.csv("Figure2_Participants.csv")
test4_subjects$mean_coupling=test4_subjects$chain1_C
test4_stats=list(G_weak=.5,G_strong=1.2,mean_coupling_weak=mean(subset(test4_subjects,true_group==1)$chain1_C),mean_coupling_strong=mean(subset(test4_subjects,true_group==2)$chain1_C))
tab=with(test4_subjects,table(true_group,chain1_cluster))
test4_confusion=expand.grid(true_group=c("Weak","Strong"),predicted_group=c("Weak","Strong"))
test4_confusion$count=as.integer(tab)
test4_confusion$percentage=as.numeric(prop.table(tab,1))*100
lm_coupling <- lm(mean_coupling ~ G, data = test1_data)
r2_coupling <- summary(lm_coupling)$r.squared
test1_data$fitted_coupling <- predict(lm_coupling, test1_data)

annotation_text_a <- sprintf("R² = %.3f", r2_coupling)
rank_label <- sprintf("italic(r)[italic(s)] == %.3f", test1_stats$spearman_rho)

panel_a <- ggplot(test1_data, aes(x = G, y = mean_coupling)) +
  geom_ribbon(aes(ymin = mean_coupling - std_coupling,
                  ymax = mean_coupling + std_coupling),
              fill = "#9467bd", alpha = 0.2) +
  geom_line(aes(y = fitted_coupling), color = "#9467bd",
            linewidth = 1.2, linetype = "dashed", alpha = 0.7) +
  geom_line(color = "#9467bd", linewidth = 1.8) +
  geom_point(color = "#9467bd", size = 4, shape = 16) +
  scale_x_continuous(breaks = seq(0.8, 1.2, 0.1)) +
  scale_y_continuous(labels = number_format(accuracy = 0.001),
                     expand = expansion(mult = c(0.05, 0.18))) +
  labs(title = "A. Monotonicity",
       x = "Global coupling G",
       y = "Regional coupling index") +
  annotate("text", x = -Inf, y = Inf,
           label = annotation_text_a,
           hjust = -0.15, vjust = 1.64, size = FS_ANNOT / .pt,
           color = "gray20", fontface = "italic") +
  annotate("text", x = -Inf, y = Inf, label = rank_label, parse = TRUE,
           hjust = -0.15, vjust = 3.15, size = FS_ANNOT / .pt, color = "gray20")

panel_b <- ggplot(test2_connections, aes(x = connection_type, y = coupling_strength,
                                         fill = connection_type)) +
  geom_boxplot(alpha = 0.7, width = 0.5, outlier.size = 2, outlier.alpha = 0.5) +
  scale_fill_manual(values = c("#1f77b4", "#9467bd"), name = NULL) +
  labs(title = "B. Network separation",
       x = NULL,
       y = "GP assignment frequency") +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.19))) +
  annotate("text", x = 0.52, y = Inf,
           label = sprintf("Cohen's d = %.3f", test2_stats$cohens_d),
           hjust = 0, vjust = 1.25, size = FS_ANNOT / .pt, color = "gray20",
           fontface = "italic", lineheight = 1.1)

# Keep the 30 bin centers fixed when extending the axis to show the density tails.
freq_range <- range(test2_connections$coupling_strength)
freq_breaks <- freq_range[1] + ((0:30) - 0.5) * diff(freq_range) / 29
panel_c <- ggplot(test2_connections, aes(x = coupling_strength, fill = connection_type)) +
  geom_histogram(aes(y = after_stat(density)),
                 breaks = freq_breaks, alpha = 0.32, position = "identity") +
  geom_density(aes(color = connection_type), linewidth = 1.35, alpha = 0) +
  scale_fill_manual(values = c("#1f77b4", "#9467bd")) +
  scale_color_manual(values = c("#1f77b4", "#9467bd")) +
  scale_x_continuous(limits = c(0.415, 0.73), breaks = seq(0.45, 0.70, 0.05),
                     expand = expansion(mult = c(0.01, 0.01))) +
  labs(title = "C. Distribution of GP assignments",
       x = "GP assignment frequency",
       y = "Density",
       fill = NULL,
       color = NULL) +
  geom_vline(xintercept = test2_stats$mean_between,
             color = "#1f77b4", linetype = "dashed", linewidth = 1.2, alpha = 0.7) +
  geom_vline(xintercept = test2_stats$mean_within,
             color = "#9467bd", linetype = "dashed", linewidth = 1.2, alpha = 0.7) +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.12)))

overall_mean <- mean(test3_valid$mean_coupling, na.rm = TRUE)
overall_sd <- sd(test3_valid$mean_coupling, na.rm = TRUE)
cv_coupling <- overall_sd / overall_mean

panel_d <- ggplot(test3_valid, aes(x = factor(config_id), y = mean_coupling)) +
  annotate("rect", xmin = -Inf, xmax = Inf,
           ymin = overall_mean - overall_sd,
           ymax = overall_mean + overall_sd,
           fill = "gray80", alpha = 0.3) +
  geom_hline(yintercept = overall_mean,
             linetype = "dashed", color = "#9467bd", linewidth = 1.4, alpha = 0.8) +
  geom_line(aes(group = 1), color = "#9467bd", linewidth = 1.8, alpha = 0.6) +
  geom_point(color = "#9467bd", size = 4.5, shape = 16) +
  scale_y_continuous(
    breaks=overall_mean+(-2:2)*2e-5, labels=c("-4","-2","0","+2","+4"),
    expand=expansion(mult=c(.07,.19))) +
  labs(title = "D. Prior sensitivity",
       x = "Prior setting",
       y = expression(bold("Deviation from mean")~("×" * 10^{-5}))) +
  annotate("text", x = -Inf, y = Inf,
           label = sprintf("CV = %.4f%%", cv_coupling * 100),
           hjust = -0.1, vjust = 1.25, size = FS_ANNOT / .pt,
           color = "gray20", fontface = "italic") +
  theme(axis.text.x = element_text(angle = 0, hjust = 0.5))

test4_subjects$group_label <- factor(test4_subjects$true_group,
                                     levels = c(1, 2),
                                     labels = c(sprintf("Low gain (G=%.1f)", test4_stats$G_weak),
                                                sprintf("High gain (G=%.1f)", test4_stats$G_strong)))

panel_e <- ggplot(test4_subjects, aes(x = subject_id, y = mean_coupling,
                                      color = group_label, shape = group_label)) +
  geom_point(size = 3.5, alpha = 0.7) +
  scale_color_manual(values = c("#1f77b4", "#9467bd")) +
  scale_shape_manual(values = c(16, 17)) +
  labs(title = "E. Heterogeneity",
       x = "Participant",
       y = "Regional coupling index",
       color = NULL,
       shape = NULL) +
  geom_hline(yintercept = test4_stats$mean_coupling_weak,
             color = "#1f77b4", linetype = "dashed", linewidth = 1.2, alpha = 0.5) +
  geom_hline(yintercept = test4_stats$mean_coupling_strong,
             color = "#9467bd", linetype = "dashed", linewidth = 1.2, alpha = 0.5)

conf_matrix_wide <- test4_confusion %>%
  mutate(
    true_label = factor(true_group,
                        levels = c("Weak", "Strong"),
                        labels = c("Low", "High")),
    pred_label = factor(predicted_group,
                        levels = c("Weak", "Strong"),
                        labels = c("Low", "High"))
  )

panel_f <- ggplot(conf_matrix_wide, aes(x = pred_label, y = true_label, fill = percentage)) +
  geom_tile(color = "white", linewidth = 2.5) +
  geom_text(aes(label = sprintf("%d\n(%.0f%%)", count, percentage)),
            size = FS_MATRIX / .pt, fontface = "bold", color = "darkgreen",
            lineheight = 1.1) +
  scale_fill_gradient(low = "white", high = "gray80",
                      limits = c(0, 100),
                      name = "Accuracy (%)") +
  labs(title = "F. Cluster agreement",
       x = "Assigned cluster",
       y = "Gain group") +
  scale_y_discrete(limits = c("High", "Low")) +
  theme(panel.grid = element_blank(),
        axis.text = element_text(face = "bold"),
        # Keep the three lower panels aligned with the top row.
        axis.title.y = element_text(margin = margin(r = 4.5 + 15.68 * 72.27 / 72)),
        legend.position = "none")

combined_plot <- (panel_a | panel_b | panel_c) / (panel_d | panel_e | panel_f) + plot_layout(widths=c(1,1,1),heights=c(1,1))
ggsave("Figure_2.pdf",combined_plot,width=16,height=10,device="pdf",bg="white")
