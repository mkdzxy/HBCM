% =======================================================================
% Configuration file template (Config Template)
% =======================================================================
% This file contains all configuration parameters for the three-stage analysis pipeline
% Usage:
%   1. Copy this file and rename it (e.g. config_myproject.m)
%   2. Modify the relevant parameters for your data
%   3. Load this configuration file at the start of each stage script
%
% Creation date: 2024

function config = analysis_config()
% Return the complete configuration struct

config = struct();

% =======================================================================
% Part 1: Data path configuration
% =======================================================================

% Raw data paths
% Please change to your actual data path
config.paths = struct();
config.paths.data_root = '/path/to/your/data';  % data root directory

% Functional and structural connectivity data directories
config.paths.fc_dir = fullfile(config.paths.data_root, 'fc');
config.paths.sc_dir = fullfile(config.paths.data_root, 'sc');

% ROI information and Atlas files
config.paths.roi_info_file = fullfile(config.paths.data_root, 'roi_info.csv');
config.paths.roi_atlas = fullfile(config.paths.data_root, 'roi_atlas.nii');
config.paths.network_atlas = '/path/to/network_atlas.nii';  % functional network atlas

% Output paths
config.paths.stage1_output = './processed_data';  % preprocessing output directory
config.paths.stage2_output = './results_bayesian_model';  % model results output directory
config.paths.stage3_output = './visualization_results';  % visualization output directory

% =======================================================================
% Part 2: Data file naming rules
% =======================================================================

% File naming patterns (regular expressions)
config.file_patterns = struct();

% FC file naming pattern
% Example: fc_sub-001234.csv
config.file_patterns.fc = 'fc_sub-(\d+)\.csv';

% SC file naming pattern
% Example: sub-001234_SC.csv
config.file_patterns.sc = 'sub-(\d+)_SC\.csv';

% =======================================================================
% Part 3: Network partition configuration
% =======================================================================

config.networks = struct();

% Number and names of networks
% Yeo 7-network example
config.networks.K = 7;  % total number of networks
config.networks.names = {
    'Visual', ...
    'Somatomotor', ...
    'DorsalAttention', ...
    'VentralAttention', ...
    'Limbic', ...
    'Frontoparietal', ...
    'Default'
};

% If using a different partition scheme, modify accordingly
% e.g. Yeo 17 networks, Schaefer partition, etc.

% Network filtering parameters
config.networks.min_rois_per_network = 5;  % minimum number of ROIs per network

% =======================================================================
% Part 4: Subject selection configuration
% =======================================================================

config.subjects = struct();

% Stage 1 (preprocessing) subject selection
config.subjects.stage1_process_all = true;  % true: process all subjects
config.subjects.stage1_max_subjects = 200;  % maximum used when false

% Stage 2 (model estimation) subject selection
config.subjects.stage2_use_all = true;  % true: use all preprocessed subjects
config.subjects.stage2_n_subjects = 50;  % number of subjects used when false (for testing)

% =======================================================================
% Part 5: Data preprocessing parameters
% =======================================================================

config.preprocessing = struct();

% FC data processing
config.preprocessing.fc_fisher_z = true;  % whether to apply the Fisher Z transform

% SC data processing
config.preprocessing.sc_normalize = true;  % whether to normalize
config.preprocessing.sc_normalize_method = 'max';  % normalization method: 'max', 'sum', 'none'
config.preprocessing.sc_log_transform = true;  % whether to apply the log transform
config.preprocessing.sc_log_epsilon = 1e-10;  % small constant for the log transform
config.preprocessing.sc_zero_value = -20;  % substitute value for zero connections

% =======================================================================
% Part 6: MCMC sampling parameters
% =======================================================================

config.mcmc = struct();

% Basic MCMC parameters
config.mcmc.n_iterations = 20000;  % total number of iterations
config.mcmc.burn_in = 15000;  % burn-in
config.mcmc.thin = 10;  % thinning interval
config.mcmc.n_effective = (config.mcmc.n_iterations - config.mcmc.burn_in) / config.mcmc.thin;

% Fast test mode (for debugging)
config.mcmc.test_mode = false;  % whether to enable test mode
config.mcmc.test_iterations = 1000;  % number of iterations in test mode
config.mcmc.test_burn_in = 500;  % burn-in in test mode
config.mcmc.test_thin = 5;  % thinning in test mode

% =======================================================================
% Part 7: Model hyperparameters
% =======================================================================

config.hyperparams = struct();

% Spike-and-Slab prior parameters
config.hyperparams.a_pi = 1;  % a parameter of the Beta prior
config.hyperparams.b_pi = 1;  % b parameter of the Beta prior
config.hyperparams.nu_gamma = 3;  % degrees of freedom of the Gamma prior
config.hyperparams.nu_tau = 3;  % degrees of freedom of the Tau prior

% Variance-component priors
config.hyperparams.sigma_zeta2_shape = 2;  % shape parameter of the subject-effect variance
config.hyperparams.sigma_zeta2_scale = 1;  % scale parameter of the subject-effect variance

% =======================================================================
% Part 8: Visualization configuration
% =======================================================================

config.visualization = struct();

% Figure output parameters
config.visualization.dpi = 300;  % resolution
config.visualization.format = 'png';  % format: 'png', 'pdf', 'svg', 'fig'
config.visualization.save_high_res = true;  % whether to save a high-resolution version

% Connection thresholds
config.visualization.connection_threshold = 0.5;  % probability threshold for significant connections
config.visualization.strong_connection_threshold = 0.7;  % strong connection threshold

% Color configuration
% Network colors (RGB values, 0-1 range)
% For Yeo 7 networks; adjust accordingly for other partitions
config.visualization.network_colors = [
    0.47 0.06 0.53;  % Visual - purple
    0.28 0.65 0.71;  % Somatomotor - cyan
    0.00 0.46 0.23;  % Dorsal Attention - green
    0.77 0.36 0.89;  % Ventral Attention - purple-red
    0.86 0.86 0.47;  % Limbic - yellow
    0.90 0.58 0.13;  % Frontoparietal - orange
    0.77 0.13 0.08   % Default - red
];

% Heatmap configuration
config.visualization.colormap_connection = 'hot';  % colormap for the connection-strength heatmap
config.visualization.colormap_network = 'jet';  % colormap for network-level analysis

% =======================================================================
% Part 9: BrainNet Viewer configuration
% =======================================================================

config.brainnet = struct();

% BrainNet file generation
config.brainnet.generate_files = true;  % whether to generate BrainNet files
config.brainnet.edge_threshold = 0.7;  % connection threshold for the edge file
config.brainnet.node_size_range = [3, 10];  % node size range

% BrainNet visualization parameters
config.brainnet.surface_template = 'BrainMesh_ICBM152.nv';  % surface template
config.brainnet.edge_color = [0.2 0.4 0.8];  % default edge color
config.brainnet.edge_size_range = [0.5, 3];  % edge thickness range

% =======================================================================
% Part 10: Convergence diagnostic configuration
% =======================================================================

config.diagnostics = struct();

% Diagnostic options
config.diagnostics.compute_rhat = true;  % compute the R-hat statistic
config.diagnostics.compute_ess = true;  % compute the effective sample size
config.diagnostics.compute_geweke = true;  % compute the Geweke diagnostic

% Trace plot parameters
config.diagnostics.trace_plot_params = {'gamma', 'pi', 'sigma_zeta2'};  % parameters to trace-plot
config.diagnostics.trace_plot_samples = 1000;  % maximum samples shown in the trace plot

% Convergence criteria
config.diagnostics.rhat_threshold = 1.1;  % R-hat threshold
config.diagnostics.ess_threshold = 100;  % minimum effective sample size
config.diagnostics.geweke_threshold = 1.96;  % Geweke z-statistic threshold (corresponds to the 95% confidence level)

% =======================================================================
% Part 11: Output file naming
% =======================================================================

config.filenames = struct();

% Stage 1 output file names
config.filenames.preprocessed_data = 'processed_data.mat';
config.filenames.quality_report = 'data_quality_report.txt';
config.filenames.roi_mapping = 'roi_reordering_map.txt';

% Stage 2 output file names
config.filenames.mcmc_results = 'mcmc_results.mat';
config.filenames.analysis_summary = 'analysis_summary.txt';
config.filenames.diagnostics_fig = 'mcmc_diagnostics.png';

% Stage 3 output file names
config.filenames.complete_report = 'Complete_Analysis_Report.txt';
config.filenames.node_file = 'brain_nodes.node';
config.filenames.edge_file = 'brain_edges.edge';

% =======================================================================
% Part 12: Advanced options
% =======================================================================

config.advanced = struct();

% Parallel computing
config.advanced.use_parallel = false;  % whether to use parallel computing (requires the Parallel Computing Toolbox)
config.advanced.n_workers = 4;  % number of parallel workers

% Memory management
config.advanced.max_memory_gb = 32;  % maximum memory usage (GB)
config.advanced.save_intermediate = true;  % whether to save intermediate results

% Logging
config.advanced.verbose = true;  % whether to show verbose output
config.advanced.log_file = 'analysis_log.txt';  % log file name
config.advanced.save_log = true;  % whether to save the log to a file

% Random number seed (for reproducibility)
config.advanced.random_seed = 42;  % set to [] to use a random seed
config.advanced.set_seed = true;  % whether to set the random seed

% =======================================================================
% Part 13: Quality control parameters
% =======================================================================

config.quality_control = struct();

% Data quality thresholds
config.quality_control.min_fc_correlation = -1;  % minimum FC correlation coefficient
config.quality_control.max_fc_correlation = 1;  % maximum FC correlation coefficient
config.quality_control.min_sc_density = 0.01;  % minimum SC connection density (percent)
config.quality_control.max_sc_sparsity = 99.9;  % maximum SC sparsity (percent)

% Outlier detection
config.quality_control.outlier_detection = true;  % whether to detect outliers
config.quality_control.outlier_threshold = 3;  % outlier threshold (in standard deviations)

% Subject exclusion criteria
config.quality_control.exclude_subjects = [];  % list of manually excluded subject IDs
config.quality_control.auto_exclude = false;  % whether to automatically exclude poor-quality subjects

% =======================================================================
% Part 14: Special analysis options
% =======================================================================

config.special_analyses = struct();

% Sensitivity analysis
config.special_analyses.sensitivity_analysis = false;  % whether to run a sensitivity analysis
config.special_analyses.threshold_range = [0.3, 0.5, 0.7, 0.9];  % range of thresholds to test

% Subnetwork analysis
config.special_analyses.subnetwork_analysis = false;  % whether to run a subnetwork analysis
config.special_analyses.target_networks = [1, 7];  % network IDs of interest

% Time series analysis
config.special_analyses.temporal_analysis = false;  % whether to run a temporal-dynamics analysis
config.special_analyses.sliding_window = false;  % whether to use a sliding window

% =======================================================================
% Configuration validation
% =======================================================================

% Verify that key paths are set
if strcmp(config.paths.data_root, '/path/to/your/data')
    warning('Configuration warning: the data path has not been set! Please modify config.paths.data_root');
end

% Verify that network count matches the number of colors
if size(config.visualization.network_colors, 1) < config.networks.K
    warning('Configuration warning: number of network colors (%d) is fewer than the number of networks (%d)', ...
        size(config.visualization.network_colors, 1), config.networks.K);
end

% Verify that the MCMC parameters are reasonable
if config.mcmc.burn_in >= config.mcmc.n_iterations
    warning('Configuration warning: burn-in (%d) should be less than the total number of iterations (%d)', ...
        config.mcmc.burn_in, config.mcmc.n_iterations);
end

% Set the random seed (if needed)
if config.advanced.set_seed && ~isempty(config.advanced.random_seed)
    rng(config.advanced.random_seed);
end

% =======================================================================
% Return the configuration
% =======================================================================

fprintf('\nConfiguration file loaded\n');
fprintf('Data root directory: %s\n', config.paths.data_root);
fprintf('Network configuration: %d networks\n', config.networks.K);
fprintf('MCMC configuration: %d iterations, burn-in %d, thinning %d\n', ...
    config.mcmc.n_iterations, config.mcmc.burn_in, config.mcmc.thin);

if config.mcmc.test_mode
    fprintf('\n*** Test mode enabled ***\n');
    fprintf('Test iterations: %d\n', config.mcmc.test_iterations);
end

fprintf('\n');

end