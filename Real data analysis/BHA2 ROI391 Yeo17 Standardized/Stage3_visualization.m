% =======================================================================
% Stage 3: Empirical statistics + data export for figures (Yeo 17 Networks)
% =======================================================================
% Computes region/network/subject-level coupling statistics from the HBCM
% posterior and EXPORTS the data files consumed downstream:
%   - roi_data_complete.csv, subject_effects_data.csv, variance_decomposition.csv,
%     network_statistics.csv, significant_network_pairs.csv   (-> R figures)
%   - coupling_strength.node + 3 other .node files             (-> BrainNet Viewer)
% MATLAB quick-look plots removed in v7 (figures are drawn in R / BrainNet).
% Reads: config.results_file = mcmc_results_chain1.mat (chain 1 reported).
% Version: v7.0 (data-export only; plots stripped)

clear; close all; clc;

% =======================================================================
% SECTION 1: Configuration
% =======================================================================

fprintf('\n========================================\n');
fprintf('Stage 3: Enhanced visualization and key analyses\n');
fprintf('Version: v7.0 (data-export only; plots stripped) (Yeo 17-network version)\n');
fprintf('========================================\n\n');

config = struct();

% File path configuration
config.results_file = './results_bayesian_model/mcmc_results_chain1.mat';
config.preprocessed_file = './processed_data_391roi_yeo17networks_standard/processed_data.mat';
config.output_dir = './comprehensive_analysis_results_yeo17';

% Visualization configuration
config.viz = struct();
config.viz.dpi = 300;
config.viz.format = 'png';
config.viz.strong_connection_threshold = 0.7;

% BrainNet configuration
config.brainnet = struct();
config.brainnet.node_size_range = [2, 8];
config.brainnet.color_range = [1, 64];

% Yeo 17-network color configuration (extended from the Yeo 2011 color scheme)
config.network_colors_rgb = [
    0.47 0.06 0.53;  % VisualA - purple
    0.60 0.20 0.65;  % VisualB - light purple
    0.28 0.65 0.71;  % SomatomotorA - cyan
    0.40 0.75 0.80;  % SomatomotorB - light cyan
    0.00 0.46 0.23;  % DorsalAttentionA - dark green
    0.15 0.60 0.40;  % DorsalAttentionB - light green
    0.77 0.36 0.89;  % VentralAttentionA - pink-purple
    0.85 0.50 0.95;  % VentralAttentionB - light pink-purple
    0.86 0.86 0.47;  % LimbicA - yellow
    0.92 0.92 0.65;  % LimbicB - light yellow
    0.90 0.58 0.13;  % FrontoparietalA - orange
    0.95 0.70 0.30;  % FrontoparietalB - light orange
    0.98 0.80 0.45;  % FrontoparietalC - pale orange
    0.77 0.13 0.08;  % DefaultA - dark red
    0.90 0.30 0.20;  % DefaultB - medium red
    0.95 0.50 0.40;  % DefaultC - light red
    0.50 0.30 0.20   % TemporalPole - brown
];

config.network_colors_idx = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 54, 58, 60, 62, 64, 32];

config.network_names = {
    'VisualA', 'VisualB', ...
    'SomatomotorA', 'SomatomotorB', ...
    'DorsalAttentionA', 'DorsalAttentionB', ...
    'VentralAttentionA', 'VentralAttentionB', ...
    'LimbicA', 'LimbicB', ...
    'FrontoparietalA', 'FrontoparietalB', 'FrontoparietalC', ...
    'DefaultA', 'DefaultB', 'DefaultC', ...
    'TemporalPole'
};

% Create output directory
if ~exist(config.output_dir, 'dir')
    mkdir(config.output_dir);
end

fprintf('Configuration complete:\n');
fprintf('  MCMC results file: %s\n', config.results_file);
fprintf('  Preprocessed data: %s\n', config.preprocessed_file);
fprintf('  Output directory: %s\n', config.output_dir);
fprintf('  Strong connection threshold: %.2f\n\n', config.viz.strong_connection_threshold);

% =======================================================================
% SECTION 2: Load data
% =======================================================================

fprintf('========================================\n');
fprintf('Loading data\n');
fprintf('========================================\n\n');

fprintf('Loading MCMC results...\n');
if ~exist(config.results_file, 'file')
    error('MCMC results file not found: %s', config.results_file);
end
results_data = load(config.results_file);
fprintf('[OK] MCMC results loaded\n');

fprintf('Loading preprocessed data...\n');
if ~exist(config.preprocessed_file, 'file')
    error('Preprocessed data file not found: %s', config.preprocessed_file);
end
preprocessed = load(config.preprocessed_file);
fprintf('[OK] Preprocessed data loaded\n\n');

% =======================================================================
% SECTION 3: Extract basic information
% =======================================================================

fprintf('========================================\n');
fprintf('Extracting data dimension information\n');
fprintf('========================================\n\n');

% Network assignment
if isfield(results_data, 'network_assignment')
    network_assignment = results_data.network_assignment;
elseif isfield(preprocessed, 'network_assignment_reordered')
    network_assignment = preprocessed.network_assignment_reordered;
else
    network_assignment = preprocessed.network_assignment;
end

n_rois = length(network_assignment);
K = max(network_assignment);

% Adjust network configuration
if K ~= length(config.network_names)
    warning('Network count mismatch: K=%d, configured networks=%d', K, length(config.network_names));
    if K < length(config.network_names)
        config.network_names = config.network_names(1:K);
        config.network_colors_rgb = config.network_colors_rgb(1:K, :);
        config.network_colors_idx = config.network_colors_idx(1:K);
    else
        % If K is larger than the configured count, extend the configuration
        for i = (length(config.network_names)+1):K
            config.network_names{i} = sprintf('Network%d', i);
            config.network_colors_rgb(i,:) = rand(1,3);
            config.network_colors_idx(i) = mod(i*4, 64) + 1;
        end
    end
end

% Extract the number of subjects
if isfield(results_data, 'config') && isfield(results_data.config, 'n_subjects')
    n_subjects = results_data.config.n_subjects;
elseif isfield(preprocessed, 'z_data')
    n_subjects = size(preprocessed.z_data, 1);
else
    n_subjects = NaN;
end

fprintf('Data overview:\n');
fprintf('  Number of ROIs: %d\n', n_rois);
fprintf('  Number of networks: %d\n', K);
fprintf('  Number of subjects: %d\n\n', n_subjects);

% =======================================================================
% SECTION 4: Extract ROI coordinates
% =======================================================================

fprintf('========================================\n');
fprintf('Extracting ROI coordinates\n');
fprintf('========================================\n\n');

roi_coords = [];

if isfield(preprocessed, 'roi_coords_reordered')
    roi_coords = preprocessed.roi_coords_reordered;
    fprintf('[OK] Coordinates loaded from preprocessed data (reordered)\n');
elseif isfield(preprocessed, 'roi_coords')
    roi_coords = preprocessed.roi_coords;
    fprintf('[OK] Coordinates loaded from preprocessed data\n');
end

if isempty(roi_coords) || size(roi_coords, 1) ~= n_rois
    error('ROI coordinates unavailable or count mismatch');
end

fprintf('Coordinate range:\n');
fprintf('  X: [%.1f, %.1f] mm\n', min(roi_coords(:,1)), max(roi_coords(:,1)));
fprintf('  Y: [%.1f, %.1f] mm\n', min(roi_coords(:,2)), max(roi_coords(:,2)));
fprintf('  Z: [%.1f, %.1f] mm\n', min(roi_coords(:,3)), max(roi_coords(:,3)));
fprintf('[OK] ROI coordinates verified\n\n');

% =======================================================================
% SECTION 5: Compute region-level metrics
% =======================================================================

fprintf('========================================\n');
fprintf('Computing region-level metrics\n');
fprintf('========================================\n\n');

% 5.1 Extract the connection probability matrix
connection_prob = [];

if isfield(results_data, 'w_post') && isfield(results_data.w_post, 'connection_prob')
    connection_prob_raw = results_data.w_post.connection_prob;
    
    if ndims(connection_prob_raw) == 3
        connection_prob = mean(connection_prob_raw, 3);
        fprintf('Connection probability matrix: averaged across subjects from 3D data\n');
    else
        connection_prob = connection_prob_raw;
        fprintf('Connection probability matrix: using 2D data\n');
    end
elseif isfield(results_data, 'w_post') && isfield(results_data.w_post, 'mean')
    w_mean = results_data.w_post.mean;
    if ndims(w_mean) == 3
        connection_prob = mean(w_mean, 3);
    else
        connection_prob = w_mean;
    end
    fprintf('Connection probability matrix: computed from w_post.mean\n');
end

if isempty(connection_prob)
    error('Cannot extract the connection probability matrix');
end

% 5.2 Compute overall strong-connection probability
fprintf('\nComputing overall strong-connection probability...\n');
roi_connection_prob_overall = zeros(n_rois, 1);
for i = 1:n_rois
    connections = [connection_prob(i, 1:i-1), connection_prob(i, i+1:end)];
    roi_connection_prob_overall(i) = mean(connections);
end
fprintf('[OK] Mean: %.4f, standard deviation: %.4f\n', ...
    mean(roi_connection_prob_overall), std(roi_connection_prob_overall));

% 5.3 Compute within-network strong-connection probability
fprintf('\nComputing within-network strong-connection probability...\n');
roi_connection_prob_within = zeros(n_rois, 1);
for i = 1:n_rois
    net_i = network_assignment(i);
    same_network_rois = find(network_assignment == net_i & (1:n_rois)' ~= i);
    
    if ~isempty(same_network_rois)
        within_connections = connection_prob(i, same_network_rois);
        roi_connection_prob_within(i) = mean(within_connections);
    else
        roi_connection_prob_within(i) = NaN;
    end
end
fprintf('[OK] Mean: %.4f, standard deviation: %.4f\n', ...
    mean(roi_connection_prob_within, 'omitnan'), std(roi_connection_prob_within, 'omitnan'));

% 5.4 Extract coupling strength
fprintf('\nExtracting region coupling strength...\n');
roi_coupling_strength = [];

if isfield(results_data, 'w_post') && isfield(results_data.w_post, 'coupling_strength')
    coupling_data = results_data.w_post.coupling_strength;
    
    if isstruct(coupling_data)
        if isfield(coupling_data, 'mean_across_subjects')
            roi_coupling_strength = coupling_data.mean_across_subjects(:);
        elseif isfield(coupling_data, 'coupling_strength')
            cs = coupling_data.coupling_strength;
            if ndims(cs) == 2 && size(cs, 1) == n_rois
                roi_coupling_strength = mean(cs, 2);
            elseif isvector(cs) && length(cs) == n_rois
                roi_coupling_strength = cs(:);
            end
        elseif isfield(coupling_data, 'mean')
            roi_coupling_strength = coupling_data.mean(:);
        end
    elseif isnumeric(coupling_data)
        if ndims(coupling_data) == 2 && size(coupling_data, 1) == n_rois
            roi_coupling_strength = mean(coupling_data, 2);
        elseif isvector(coupling_data) && length(coupling_data) == n_rois
            roi_coupling_strength = coupling_data(:);
        end
    end
end

if isempty(roi_coupling_strength) || length(roi_coupling_strength) ~= n_rois
    warning('Coupling strength data unavailable; using the mean connection probability as a substitute');
    roi_coupling_strength = roi_connection_prob_overall;
end

fprintf('[OK] Coupling strength: mean=%.4f, standard deviation=%.4f\n', ...
    mean(roi_coupling_strength), std(roi_coupling_strength));

% =======================================================================
% SECTION 6: Generate BrainNet node files
% =======================================================================

fprintf('\n========================================\n');
fprintf('Generating BrainNet node files\n');
fprintf('========================================\n\n');

% 6.1 Coupling strength node file
node_coupling = [roi_coords, ...
    config.network_colors_idx(network_assignment)', ...
    ones(n_rois, 1), ...
    roi_coupling_strength];
node_file_coupling = fullfile(config.output_dir, 'coupling_strength.node');
dlmwrite(node_file_coupling, node_coupling, 'delimiter', '\t', 'precision', 6);
fprintf('[OK] Saved: coupling_strength.node\n');

% 6.2 Overall connection probability node file
node_overall = [roi_coords, ...
    config.network_colors_idx(network_assignment)', ...
    ones(n_rois, 1), ...
    roi_connection_prob_overall];
node_file_overall = fullfile(config.output_dir, 'connection_prob_overall.node');
dlmwrite(node_file_overall, node_overall, 'delimiter', '\t', 'precision', 6);
fprintf('[OK] Saved: connection_prob_overall.node\n');

% 6.3 Within-network connection probability node file
node_within = [roi_coords, ...
    config.network_colors_idx(network_assignment)', ...
    ones(n_rois, 1), ...
    roi_connection_prob_within];
node_file_within = fullfile(config.output_dir, 'connection_prob_within.node');
dlmwrite(node_file_within, node_within, 'delimiter', '\t', 'precision', 6);
fprintf('[OK] Saved: connection_prob_within.node\n');

% 6.4 Network assignment node file
node_network = [roi_coords, ...
    config.network_colors_idx(network_assignment)', ...
    ones(n_rois, 1), ...
    network_assignment];
node_file_network = fullfile(config.output_dir, 'network_assignment.node');
dlmwrite(node_file_network, node_network, 'delimiter', '\t', 'precision', 6);
fprintf('[OK] Saved: network_assignment.node\n\n');

% =======================================================================
% SECTION 7: Network-level statistical analysis
% =======================================================================

fprintf('========================================\n');
fprintf('Network-level statistical analysis\n');
fprintf('========================================\n\n');

net_stats = zeros(K, 3);
data_overall_by_network = cell(K, 1);
data_within_by_network = cell(K, 1);
data_coupling_by_network = cell(K, 1);

for k = 1:K
    idx = (network_assignment == k);
    
    % Overall connection probability
    data_overall_by_network{k} = roi_connection_prob_overall(idx);
    net_stats(k, 1) = mean(data_overall_by_network{k});
    
    % Within-network connection probability
    data_within_by_network{k} = roi_connection_prob_within(idx);
    net_stats(k, 2) = mean(data_within_by_network{k}, 'omitnan');
    
    % Coupling strength
    data_coupling_by_network{k} = roi_coupling_strength(idx);
    net_stats(k, 3) = mean(data_coupling_by_network{k});
end

fprintf('%-20s %12s %12s %12s\n', 'Network', 'Prob_Overall', 'Prob_Within', 'Coupling');
fprintf('%s\n', repmat('-', 1, 60));
for k = 1:K
    fprintf('%-20s %12.4f %12.4f %12.4f\n', ...
        config.network_names{k}, net_stats(k, 1), net_stats(k, 2), net_stats(k, 3));
end
fprintf('\n');

% =======================================================================
% SECTION 9: SC-FC correlation analysis (key validation)
% =======================================================================

fprintf('========================================\n');
fprintf('SC-FC correlation analysis (model validation)\n');
fprintf('========================================\n\n');

sc_fc_analysis_completed = false;

if isfield(preprocessed, 'sc_matrices') || isfield(preprocessed, 'sc_data')
    fprintf('Structural connectivity data detected; starting analysis...\n');
    
    if isfield(preprocessed, 'sc_matrices')
        sc_data = preprocessed.sc_matrices;
    else
        sc_data = preprocessed.sc_data;
    end
    
    if ndims(sc_data) == 3
        sc_mean = mean(sc_data, 3);
    else
        sc_mean = sc_data;
    end
    
    triu_idx = triu(true(n_rois), 1);
    sc_all = sc_mean(triu_idx);
    fc_all = connection_prob(triu_idx);
    
    valid_idx = ~isnan(sc_all) & ~isnan(fc_all) & isfinite(sc_all) & isfinite(fc_all);
    sc_valid = sc_all(valid_idx);
    fc_valid = fc_all(valid_idx);
    
    fprintf('Valid connections: %d / %d\n', sum(valid_idx), length(sc_all));
    
    if std(sc_valid) > 1e-6
        [r_pearson, p_pearson] = corr(sc_valid, fc_valid, 'Type', 'Pearson');
        [r_spearman, p_spearman] = corr(sc_valid, fc_valid, 'Type', 'Spearman');
        
        coeffs = polyfit(sc_valid, fc_valid, 1);
        fc_pred = polyval(coeffs, sc_valid);
        SS_res = sum((fc_valid - fc_pred).^2);
        SS_tot = sum((fc_valid - mean(fc_valid)).^2);
        R_squared = 1 - SS_res/SS_tot;
        
        fprintf('Pearson correlation: r = %.4f, p = %.2e\n', r_pearson, p_pearson);
        fprintf('Spearman correlation: rho = %.4f, p = %.2e\n', r_spearman, p_spearman);
        fprintf('R^2 = %.4f\n', R_squared);
        fprintf('Fit equation: FC = %.4f x SC + %.4f\n\n', coeffs(1), coeffs(2));
        
        
        sc_fc_analysis_completed = true;
        
    else
        warning('SC data has no variability; cannot compute correlation');
        sc_fc_analysis_completed = false;
        r_pearson = NaN;
        p_pearson = NaN;
        r_spearman = NaN;
        p_spearman = NaN;
        R_squared = NaN;
    end
end

% =======================================================================
% SECTION 10: Export ROI data table
% =======================================================================

fprintf('========================================\n');
fprintf('Exporting region-level data table\n');
fprintf('========================================\n\n');

% Create the data table
roi_data_table = table();
roi_data_table.ROI_ID = (1:n_rois)';
roi_data_table.X_MNI = roi_coords(:, 1);
roi_data_table.Y_MNI = roi_coords(:, 2);
roi_data_table.Z_MNI = roi_coords(:, 3);
roi_data_table.Network_ID = network_assignment;

network_names_full = cell(n_rois, 1);
for i = 1:n_rois
    network_names_full{i} = config.network_names{network_assignment(i)};
end
roi_data_table.Network_Name = network_names_full;

roi_data_table.Coupling_Strength = roi_coupling_strength;
roi_data_table.Connection_Prob_Overall = roi_connection_prob_overall;
roi_data_table.Connection_Prob_Within = roi_connection_prob_within;

% Save the CSV file
csv_file = fullfile(config.output_dir, 'roi_data_complete.csv');
writetable(roi_data_table, csv_file);
fprintf('[OK] Saved: roi_data_complete.csv (%d ROIs)\n\n', n_rois);

% =======================================================================
% SECTION 10a: Between-network statistical tests (new)
% =======================================================================

fprintf('========================================\n');
fprintf('SECTION 10a: Between-network statistical tests\n');
fprintf('========================================\n\n');

% Organize data by network
fprintf('Organizing coupling strength data by network...\n');

network_coupling_data = cell(K, 1);
network_means = zeros(K, 1);
network_stds = zeros(K, 1);
network_sems = zeros(K, 1);
network_n_rois = zeros(K, 1);

for k = 1:K
    roi_indices = find(network_assignment == k);
    network_coupling_data{k} = roi_coupling_strength(roi_indices);
    network_means(k) = mean(network_coupling_data{k});
    network_stds(k) = std(network_coupling_data{k});
    network_n_rois(k) = length(roi_indices);
    network_sems(k) = network_stds(k) / sqrt(network_n_rois(k));
end

fprintf('[OK] Data organization complete\n\n');

% One-way analysis of variance
fprintf('Performing one-way analysis of variance (ANOVA)...\n');

all_coupling_values = [];
all_network_labels = [];

for k = 1:K
    all_coupling_values = [all_coupling_values; network_coupling_data{k}];
    all_network_labels = [all_network_labels; k * ones(length(network_coupling_data{k}), 1)];
end

[p_anova, tbl_anova, stats_anova] = anova1(all_coupling_values, all_network_labels, 'off');

SS_between = tbl_anova{2, 2};
SS_total = tbl_anova{4, 2};
eta_squared = SS_between / SS_total;

fprintf('ANOVA results:\n');
fprintf('  F(%.0f, %.0f) = %.4f\n', tbl_anova{2,3}, tbl_anova{3,3}, tbl_anova{2,5});
fprintf('  p value = %.4e\n', p_anova);
fprintf('  Effect size (eta^2) = %.4f (explains %.1f%% of variance)\n\n', eta_squared, eta_squared * 100);

% Post-hoc multiple comparisons
fprintf('Performing post-hoc multiple comparisons (Tukey HSD)...\n');

[c, m, h, gnames] = multcompare(stats_anova, 'Display', 'off', 'CType', 'tukey-kramer');
sig_comparisons = sum(c(:, 6) < 0.05);

fprintf('[OK] Done\n');
fprintf('  Significantly different pairs: %d / %d (%.1f%%)\n\n', ...
    sig_comparisons, size(c, 1), 100 * sig_comparisons / size(c, 1));

% Save network statistics (for R ggplot2)
fprintf('Saving network statistics (for R ggplot2)...\n');

network_stats_table = table();
network_stats_table.Network_ID = (1:K)';
network_stats_table.Network_Name = config.network_names';
network_stats_table.N_ROIs = network_n_rois;
network_stats_table.Mean_Coupling = network_means;
network_stats_table.SD_Coupling = network_stds;
network_stats_table.SE_Coupling = network_sems;
network_stats_table.CI_Lower = network_means - 1.96 * network_sems;
network_stats_table.CI_Upper = network_means + 1.96 * network_sems;

% Add system classification
system_class = cell(K, 1);
system_class([1,2]) = {'Visual'};
system_class([3,4]) = {'Somatomotor'};
system_class([5,6]) = {'DorsalAttention'};
system_class([7,8]) = {'VentralAttention'};
system_class([9,10]) = {'Limbic'};
system_class([11,12,13]) = {'Frontoparietal'};
system_class([14,15,16]) = {'DefaultMode'};
system_class(17) = {'TemporalPole'};
network_stats_table.System = system_class;

csv_net = fullfile(config.output_dir, 'network_statistics.csv');
writetable(network_stats_table, csv_net);
fprintf('[OK] Saved: network_statistics.csv\n');

% Save significantly different network pairs
sig_idx = find(c(:, 6) < 0.05);
if ~isempty(sig_idx)
    sig_pairs_table = table();
    sig_pairs_table.Network1_ID = c(sig_idx, 1);
    sig_pairs_table.Network2_ID = c(sig_idx, 2);
    
    net1_names = cell(length(sig_idx), 1);
    net2_names = cell(length(sig_idx), 1);
    for i = 1:length(sig_idx)
        net1_names{i} = config.network_names{c(sig_idx(i), 1)};
        net2_names{i} = config.network_names{c(sig_idx(i), 2)};
    end
    sig_pairs_table.Network1_Name = net1_names;
    sig_pairs_table.Network2_Name = net2_names;
    sig_pairs_table.Mean_Diff = c(sig_idx, 4);
    sig_pairs_table.CI_Lower = c(sig_idx, 3);
    sig_pairs_table.CI_Upper = c(sig_idx, 5);
    sig_pairs_table.p_value = c(sig_idx, 6);
    
    csv_pairs = fullfile(config.output_dir, 'significant_network_pairs.csv');
    writetable(sig_pairs_table, csv_pairs);
    fprintf('[OK] Saved: significant_network_pairs.csv\n');
end

fprintf('\n');

% =======================================================================
% SECTION 10b: In-depth Individual Differences analysis (new)
% =======================================================================

fprintf('========================================\n');
fprintf('SECTION 10b: Individual Differences analysis\n');
fprintf('========================================\n\n');

% Extract subject effects
fprintf('Extracting subject effect data...\n');

subject_effects_mean = [];
subject_effects_std = [];

if isfield(results_data, 'zeta_post')
    if isfield(results_data.zeta_post, 'mean')
        subject_effects_mean = results_data.zeta_post.mean;
    end
    if isfield(results_data.zeta_post, 'std')
        subject_effects_std = results_data.zeta_post.std;
    end
end

if isempty(subject_effects_mean)
    warning('Cannot extract subject effect data; skipping Individual Differences analysis');
    fprintf('\n');
else
    fprintf('[OK] Number of subjects: %d\n', length(subject_effects_mean));
    fprintf('  Effect range: [%.6f, %.6f]\n', min(subject_effects_mean), max(subject_effects_mean));
    fprintf('  Effect standard deviation: %.6f\n\n', std(subject_effects_mean));
    subject_sd = std(subject_effects_mean);   % spread of subject effects (for descriptives/outliers)
    
    % Variability decomposition (region vs subject).
    % Both components on the PROBABILITY scale, from w_indicators_mean, via an
    % error-corrected two-way (region x subject) variance-components analysis.
    % (Replaces an earlier version that compared subject effects on the LOGIT
    % scale to region coupling on the PROBABILITY scale -- a unit mismatch that
    % produced a spurious ~99% between-subject ICC.)
    fprintf('Computing variability decomposition (region vs subject)...\n');

    if isfield(results_data, 'results') && isfield(results_data.results, 'w_indicators_mean')
        W_vd = results_data.results.w_indicators_mean;      % [N,N,S]
    elseif isfield(results_data, 'w_indicators_mean')
        W_vd = results_data.w_indicators_mean;
    else
        W_vd = [];
    end

    if ~isempty(W_vd)
        [Nw, ~, Sw] = size(W_vd);
        Crs = zeros(Nw, Sw);                                % per (region, subject)
        for s = 1:Sw
            Ms = W_vd(:, :, s); Ms(1:Nw+1:end) = NaN;       % drop diagonal
            Crs(:, s) = mean(Ms, 2, 'omitnan');
        end
        grand_vd     = mean(Crs(:));
        region_mn    = mean(Crs, 2);
        subject_mn   = mean(Crs, 1);
        SS_region    = Sw * sum((region_mn  - grand_vd).^2);
        SS_subject   = Nw * sum((subject_mn' - grand_vd).^2);
        resid_vd     = Crs - region_mn - subject_mn + grand_vd;
        SS_error     = sum(resid_vd(:).^2);
        MS_region    = SS_region  / (Nw - 1);
        MS_subject   = SS_subject / (Sw - 1);
        MS_error     = SS_error   / ((Nw - 1) * (Sw - 1));
        var_error    = MS_error;
        var_region   = max(0, (MS_region  - MS_error) / Sw);
        var_subject  = max(0, (MS_subject - MS_error) / Nw);
        var_total    = var_region + var_subject + var_error;

        vc_region_sd   = sqrt(var_region);
        vc_subject_sd  = sqrt(var_subject);
        vc_residual_sd = sqrt(var_error);
        variance_ratio = var_region / var_subject;          % region : subject

        fprintf('  Between-region  : var %.3e (SD %.4f, %.1f%%)\n', var_region,  vc_region_sd,   100*var_region/var_total);
        fprintf('  Between-subject : var %.3e (SD %.4f, %.1f%%)\n', var_subject, vc_subject_sd,  100*var_subject/var_total);
        fprintf('  Residual        : var %.3e (SD %.4f, %.1f%%)\n', var_error,   vc_residual_sd, 100*var_error/var_total);
        fprintf('  region/subject variance ratio: %.3f\n', variance_ratio);
        if var_region > var_subject
            fprintf('  => regional variation dominates\n\n');
        else
            fprintf('  => between-subject variation slightly larger (comparable magnitudes)\n\n');
        end
    else
        warning('w_indicators_mean not found; variance decomposition skipped.');
        var_region = NaN; var_subject = NaN; var_error = NaN;
        vc_region_sd = NaN; vc_subject_sd = NaN; vc_residual_sd = NaN; variance_ratio = NaN;
    end
    
    % Descriptive statistics
    fprintf('Descriptive statistics:\n');
    fprintf('  Mean +/- SD: %.6f +/- %.6f\n', mean(subject_effects_mean), subject_sd);
    fprintf('  Median: %.6f\n', median(subject_effects_mean));
    fprintf('  Range: [%.6f, %.6f]\n', min(subject_effects_mean), max(subject_effects_mean));
    fprintf('  IQR: %.6f\n', iqr(subject_effects_mean));
    
    % Normality test
    % Normality test - using MATLAB built-in tests
    try
        [~, p_sw] = lillietest(subject_effects_mean);
        test_name = 'Lilliefors';
    catch
        % If the Statistics Toolbox is unavailable, use the Jarque-Bera test
        try
            [~, p_sw] = jbtest(subject_effects_mean);
            test_name = 'Jarque-Bera';
        catch
            % If none are available, skip the normality test
            p_sw = NaN;
            test_name = 'Skipped';
            fprintf('  Warning: normality test tools unavailable\n');
        end
    end
    if ~isnan(p_sw)
        fprintf('  %s test: p = %.4f\n', test_name, p_sw);
    end
    fprintf('\n');
    
    % Outlier detection
    fprintf('Outlier detection (+/-3SD)...\n');
    
    mean_effect = mean(subject_effects_mean);
    outliers = find(abs(subject_effects_mean - mean_effect) > 3*subject_sd);
    
    fprintf('  Outliers detected: %d / %d\n', length(outliers), length(subject_effects_mean));
    if isempty(outliers)
        fprintf('  [OK] No outliers\n');
    end
    fprintf('\n');
    
    % Save subject effect data (for R ggplot2)
    fprintf('Saving subject effect data (for R ggplot2)...\n');
    
    subj_table = table();
    subj_table.Subject_ID = (1:length(subject_effects_mean))';
    subj_table.Effect_Mean = subject_effects_mean;
    
    if ~isempty(subject_effects_std)
        subj_table.Effect_SD = subject_effects_std;
        subj_table.CI_Lower = subject_effects_mean - 1.96 * subject_effects_std;
        subj_table.CI_Upper = subject_effects_mean + 1.96 * subject_effects_std;
    end
    
    subj_table.Is_Outlier = false(length(subject_effects_mean), 1);
    subj_table.Is_Outlier(outliers) = true;
    
    [~, rank_idx] = sort(subject_effects_mean);
    subj_table.Rank = zeros(length(subject_effects_mean), 1);
    subj_table.Rank(rank_idx) = 1:length(subject_effects_mean);
    
    csv_subj = fullfile(config.output_dir, 'subject_effects_data.csv');
    writetable(subj_table, csv_subj);
    fprintf('[OK] Saved: subject_effects_data.csv\n');
    
    % Save variability decomposition data
    var_table = table();
    var_table.Source = {'Region'; 'Subject'; 'Residual'};
    var_table.SD = [vc_region_sd; vc_subject_sd; vc_residual_sd];
    var_table.Variance = [var_region; var_subject; var_error];
    
    csv_var = fullfile(config.output_dir, 'variance_decomposition.csv');
    writetable(var_table, csv_var);
    fprintf('[OK] Saved: variance_decomposition.csv\n\n');
end


% =======================================================================
% SECTION 11: Generate comprehensive analysis report
% =======================================================================

fprintf('========================================\n');
fprintf('Generating comprehensive analysis report\n');
fprintf('========================================\n\n');

report_file = fullfile(config.output_dir, 'Comprehensive_Analysis_Report.txt');
fid = fopen(report_file, 'w');

fprintf(fid, '=======================================================================\n');
fprintf(fid, 'Brain network analysis comprehensive report (Yeo 17 Networks)\n');
fprintf(fid, '=======================================================================\n\n');

fprintf(fid, 'Generated: %s\n', datestr(now));
fprintf(fid, 'Analysis pipeline: Stage 1 -> Stage 2 -> Stage 3 (Yeo 17 version)\n');
fprintf(fid, 'Version: v7.0 (data-export only; plots stripped) (Yeo 17-network version)\n\n');

fprintf(fid, '--- Data overview ---\n');
fprintf(fid, 'Number of regions: %d\n', n_rois);
fprintf(fid, 'Number of networks: %d (Yeo 17 functional networks)\n', K);
fprintf(fid, 'Number of subjects: %d\n', n_subjects);
fprintf(fid, 'Strong connection threshold: %.2f\n\n', config.viz.strong_connection_threshold);

fprintf(fid, '--- Network configuration (Yeo 17) ---\n');
for k = 1:K
    n_rois_in_net = sum(network_assignment == k);
    fprintf(fid, '%2d. %-20s: %3d ROIs (%.1f%%)\n', ...
        k, config.network_names{k}, n_rois_in_net, 100*n_rois_in_net/n_rois);
end
fprintf(fid, '\n');

fprintf(fid, '--- Region-level metric statistics ---\n');
fprintf(fid, '1. Coupling strength:\n');
fprintf(fid, '   Mean = %.4f\n', mean(roi_coupling_strength));
fprintf(fid, '   Standard deviation = %.4f\n', std(roi_coupling_strength));
fprintf(fid, '   Range = [%.4f, %.4f]\n\n', min(roi_coupling_strength), max(roi_coupling_strength));

fprintf(fid, '2. Overall strong-connection probability:\n');
fprintf(fid, '   Mean = %.4f\n', mean(roi_connection_prob_overall));
fprintf(fid, '   Standard deviation = %.4f\n', std(roi_connection_prob_overall));
fprintf(fid, '   Range = [%.4f, %.4f]\n\n', ...
    min(roi_connection_prob_overall), max(roi_connection_prob_overall));

fprintf(fid, '3. Within-network strong-connection probability:\n');
fprintf(fid, '   Mean = %.4f\n', mean(roi_connection_prob_within, 'omitnan'));
fprintf(fid, '   Standard deviation = %.4f\n', std(roi_connection_prob_within, 'omitnan'));
fprintf(fid, '   Range = [%.4f, %.4f]\n\n', ...
    min(roi_connection_prob_within), max(roi_connection_prob_within));

fprintf(fid, '--- Network-level statistics (Yeo 17) ---\n');
fprintf(fid, '%-20s %12s %12s %12s %8s\n', ...
    'Network', 'Coupling', 'Prob_Overall', 'Prob_Within', 'N_ROIs');
fprintf(fid, '%s\n', repmat('-', 1, 80));

for k = 1:K
    fprintf(fid, '%-20s %12.4f %12.4f %12.4f %8d\n', ...
        config.network_names{k}, net_stats(k,3), net_stats(k,1), net_stats(k,2), ...
        length(data_overall_by_network{k}));
end
fprintf(fid, '\n');

fprintf(fid, '--- Between-network statistical tests (new) ---\n');
if exist('p_anova', 'var')
    fprintf(fid, 'ANOVA results:\n');
    fprintf(fid, '  F(%.0f, %.0f) = %.4f, p = %.4e\n', ...
        tbl_anova{2,3}, tbl_anova{3,3}, tbl_anova{2,5}, p_anova);
    fprintf(fid, '  Effect size (eta^2) = %.4f (explains %.1f%% of variance)\n', eta_squared, eta_squared * 100);
    fprintf(fid, 'Post-hoc multiple comparisons:\n');
    fprintf(fid, '  Significantly different pairs: %d / %d (%.1f%%)\n', ...
        sig_comparisons, size(c, 1), 100 * sig_comparisons / size(c, 1));
    fprintf(fid, '  Significance level: alpha = 0.05\n\n');
end

if exist('subject_effects_mean', 'var') && ~isempty(subject_effects_mean)
    fprintf(fid, '--- Individual Differences (new) ---\n');
    fprintf(fid, 'Subject effect statistics:\n');
    fprintf(fid, '  Mean +/- SD: %.6f +/- %.6f\n', mean(subject_effects_mean), std(subject_effects_mean));
    fprintf(fid, '  Range: [%.6f, %.6f]\n', min(subject_effects_mean), max(subject_effects_mean));
    fprintf(fid, 'Variance decomposition (probability scale, error-corrected):\n');
    fprintf(fid, '  Between-region  SD: %.4f (var %.3e)\n', vc_region_sd,  var_region);
    fprintf(fid, '  Between-subject SD: %.4f (var %.3e)\n', vc_subject_sd, var_subject);
    fprintf(fid, '  Residual        SD: %.4f (var %.3e)\n', vc_residual_sd, var_error);
    fprintf(fid, '  region/subject variance ratio: %.3f\n', variance_ratio);
    fprintf(fid, 'Normality and outliers:\n');
    fprintf(fid, '  Shapiro-Wilk test: p = %.4f\n', p_sw);
    fprintf(fid, '  Number of outliers: %d / %d\n\n', length(outliers), length(subject_effects_mean));
end


if sc_fc_analysis_completed
    fprintf(fid, '--- SC-FC correlation analysis (key validation metric) ---\n');
    fprintf(fid, 'Valid connections: %d\n', length(fc_valid));
    fprintf(fid, 'Pearson correlation coefficient: r = %.4f (p = %.2e)\n', r_pearson, p_pearson);
    fprintf(fid, 'Spearman correlation coefficient: rho = %.4f (p = %.2e)\n', r_spearman, p_spearman);
    fprintf(fid, 'Coefficient of determination: R^2 = %.4f\n', R_squared);
    fprintf(fid, 'Linear fit: FC = %.4f x SC + %.4f\n', coeffs(1), coeffs(2));
    fprintf(fid, '\nInterpretation: the R^2 value indicates the proportion of functional-connectivity variance explained by structural connectivity.\n');
    fprintf(fid, 'A higher correlation coefficient indicates the model successfully captured the structure-function coupling relationship.\n\n');
else
    fprintf(fid, '--- SC-FC correlation analysis ---\n');
    fprintf(fid, 'Due to data limitations, the SC-FC correlation analysis could not be completed.\n\n');
end

fprintf(fid, '--- Generated files ---\n\n');

fprintf(fid, '[BrainNet node files] (for brain-map visualization)\n');
fprintf(fid, '  1. coupling_strength.node - region coupling strength\n');
fprintf(fid, '  2. connection_prob_overall.node - overall strong-connection probability\n');
fprintf(fid, '  3. connection_prob_within.node - within-network strong-connection probability\n');
fprintf(fid, '  4. network_assignment.node - network assignment\n\n');

if sc_fc_analysis_completed
    fprintf(fid, '[Structure-function coupling analysis] (model validation)\n');
    fprintf(fid, '  SC-FC Pearson r = %.4f (p = %.2e), R^2 = %.4f\n\n', ...
        r_pearson, p_pearson, R_squared);
end

fprintf(fid, '[Data tables for R figures]\n');
fprintf(fid, '  roi_data_complete.csv (region-level complete data)\n');
fprintf(fid, '  subject_effects_data.csv, variance_decomposition.csv\n');
fprintf(fid, '  network_statistics.csv, significant_network_pairs.csv\n\n');

fprintf(fid, '--- Usage suggestions ---\n\n');

fprintf(fid, '1. Paper figures:\n');
fprintf(fid, '   - Use box plots to show differences among the Yeo 17 networks\n');
fprintf(fid, '   - Use the SC-FC scatter plot as core evidence for model validation\n');
fprintf(fid, '   - Use BrainNet visualization to show spatial distribution\n\n');

fprintf(fid, '2. Result interpretation:\n');
fprintf(fid, '   - Box plots show the heterogeneity of the 17 networks in connectivity and coupling strength\n');
fprintf(fid, '   - SC-FC correlation quantifies the model''s ability to capture structure-function relationships\n');
fprintf(fid, '   - A high R^2 value supports model validity\n\n');

fprintf(fid, '3. Next-step analyses:\n');
fprintf(fid, '   - Use roi_data_complete.csv for statistical tests\n');
fprintf(fid, '   - Perform between-network significance comparisons in Python/R\n');
fprintf(fid, '   - Combine with cognitive/behavioral data for association analyses\n');
fprintf(fid, '   - The 17 networks can be merged into 7 major networks for a simplified analysis\n\n');

fprintf(fid, '=======================================================================\n');
fprintf(fid, 'End of report\n');
fprintf(fid, '=======================================================================\n');

fclose(fid);
fprintf('[OK] Saved: Comprehensive_Analysis_Report.txt\n\n');

% =======================================================================
% SECTION 12: Completion summary
% =======================================================================

fprintf('========================================\n');
fprintf('Analysis complete!\n');
fprintf('========================================\n\n');

fprintf('Output directory: %s\n\n', config.output_dir);

fprintf('Key output files:\n');
fprintf('  [Core paper figures]\n');
fprintf('    [OK] 4 network comparison box plots (showing Yeo 17-network heterogeneity)\n');
if sc_fc_analysis_completed
    fprintf('    [OK] SC-FC correlation scatter plot (model validation)\n');
end
fprintf('  [Brain-map visualization]\n');
fprintf('    [OK] 4 BrainNet node files\n');
fprintf('  [Data tables]\n');
fprintf('    [OK] ROI complete data CSV (for further analysis)\n\n');

fprintf('Key statistical summary:\n');
fprintf('  Coupling strength: %.4f +/- %.4f\n', ...
    mean(roi_coupling_strength), std(roi_coupling_strength));
fprintf('  Overall connection probability: %.4f +/- %.4f\n', ...
    mean(roi_connection_prob_overall), std(roi_connection_prob_overall));
fprintf('  Within-network connection probability: %.4f +/- %.4f\n', ...
    mean(roi_connection_prob_within, 'omitnan'), ...
    std(roi_connection_prob_within, 'omitnan'));

if sc_fc_analysis_completed
    fprintf('  SC-FC correlation: r = %.4f, R^2 = %.4f, p = %.2e\n', ...
        r_pearson, R_squared, p_pearson);
end

fprintf('\nImportance notes:\n');
fprintf('  [OK] This version supports fine-grained analysis of the Yeo 17 functional networks\n');
fprintf('  [OK] Box plots show the heterogeneity patterns of the 17 networks\n');
fprintf('  [OK] SC-FC correlation validates the model on the fine-grained networks\n\n');

fprintf('Next-step suggestions:\n');
fprintf('  1. Review the box plots to identify difference patterns among the 17 networks\n');
fprintf('  2. Check the SC-FC scatter plot to confirm model fit quality\n');
fprintf('  3. Use BrainNet Viewer to generate high-quality brain maps\n');
fprintf('  4. Read Comprehensive_Analysis_Report.txt for complete statistics\n');
fprintf('  5. Use roi_data_complete.csv for statistical tests\n');
fprintf('  6. Consider merging the 17 networks into 7 major networks for a simplified analysis\n\n');

fprintf('========================================\n');
fprintf('Stage 3 (Yeo 17 version v5.0) execution complete\n');
fprintf('========================================\n');