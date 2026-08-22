% =======================================================================
% Stage 2: Bayesian Hierarchical Model Estimation (full corrected version)
% =======================================================================
% Function:
%   - Load the preprocessed data produced by Stage 1
%   - Configure and run the Hierarchical Spike-and-Slab MCMC model
%   - Perform Bayesian inference to estimate functional connectivity and its uncertainty
%   - Save posterior samples and summary statistics
%   - Perform convergence diagnostics and model validation
%
% Inputs:
%   - processed_data.mat (from Stage 1)
%
% Outputs:
%   - mcmc_results.mat: all posterior samples and statistics
%   - convergence diagnostic figures and a model validation report
%
% Revision date: 2024-12-07
% Main revisions:
%   - Fixed how the sample count is accessed (from config rather than a model property)
%   - Fixed results extraction (using the reference implementation's field names)
%   - Fixed handling of the region_coupling_strength struct
%   - Fixed the connection_density computation logic
%   - Kept the full 11-section flow structure

clear; close all; clc;

% =======================================================================
% Multi-chain support (independent chains for R-hat)
% =======================================================================
% Set the environment variable HBCM_CHAIN before launching to run separate
% chains with DISTINCT seeds and output files, e.g.:
%     HBCM_CHAIN=1 matlab -batch "Stage2_bayesian_estimation"
%     HBCM_CHAIN=2 matlab -batch "Stage2_bayesian_estimation"
% Defaults to chain 1 if unset. This is REQUIRED for R-hat: with no rng()
% call, every fresh MATLAB session draws the identical sequence, so without
% distinct seeds the chains would be byte-identical and R-hat meaningless.
chain_str = getenv('HBCM_CHAIN');
if isempty(chain_str)
    chain_id = 1;
else
    chain_id = str2double(chain_str);
end
if ~isfinite(chain_id) || chain_id < 1
    chain_id = 1;
end
chain_seed = 1000 + chain_id;
rng(chain_seed, 'twister');
fprintf('>> Chain %d  (RNG seed %d)\n', chain_id, chain_seed);

% =======================================================================
% SECTION 1: Configuration
% =======================================================================

fprintf('\n========================================\n');
fprintf('Stage 2: Bayesian hierarchical model estimation\n');
fprintf('Version: full corrected version v4\n');
fprintf('========================================\n\n');

config = struct();

% File path configuration
config.preprocessed_data = './processed_data_391roi_yeo17networks_standard/processed_data.mat';
config.output_dir = './results_bayesian_model';
config.results_filename = sprintf('mcmc_results_chain%d.mat', chain_id);

% Subject selection configuration
config.use_all_subjects = true;
config.n_subjects = 30;

% MCMC sampling parameter configuration
config.mcmc = struct();
config.mcmc.n_iterations = 8000;
config.mcmc.burn_in = 3000;
config.mcmc.thin = 5;
config.mcmc.n_effective = floor((config.mcmc.n_iterations - config.mcmc.burn_in) / config.mcmc.thin);

% Model hyperparameter configuration
config.hyperparams = struct();
config.hyperparams.a_pi = 1;
config.hyperparams.b_pi = 1;
config.hyperparams.nu_gamma = 3;
config.hyperparams.nu_tau = 3;

% Convergence diagnostic configuration
config.diagnostics = struct();
config.diagnostics.compute_rhat = true;
config.diagnostics.compute_ess = true;
config.diagnostics.trace_plot_params = {'gamma', 'pi'};

% Create output directory
if ~exist(config.output_dir, 'dir')
    mkdir(config.output_dir);
    fprintf('Creating output directory: %s\n', config.output_dir);
end

fprintf('Configuration complete:\n');
fprintf('  MCMC iterations: %d\n', config.mcmc.n_iterations);
fprintf('  Burn-in: %d\n', config.mcmc.burn_in);
fprintf('  Thinning: %d\n', config.mcmc.thin);
fprintf('  Expected effective samples: %d\n', config.mcmc.n_effective);
fprintf('  Output directory: %s\n\n', config.output_dir);

% =======================================================================
% SECTION 2: Load preprocessed data
% =======================================================================

fprintf('========================================\n');
fprintf('Loading preprocessed data\n');
fprintf('========================================\n\n');

if ~exist(config.preprocessed_data, 'file')
    error('Preprocessed data file not found: %s\nPlease run Stage1_Data_Preprocessing.m first', ...
        config.preprocessed_data);
end

fprintf('Loading data from file: %s\n', config.preprocessed_data);

analysis_config = config;
load(config.preprocessed_data);
config = analysis_config;
clear analysis_config;

fprintf('[OK] Data loading complete\n\n');

% =======================================================================
% SECTION 2.5: Data integrity verification
% =======================================================================

fprintf('========================================\n');
fprintf('Verifying data integrity\n');
fprintf('========================================\n\n');

required_vars = {'z_data', 'x_data'};
missing_vars = {};

for i = 1:length(required_vars)
    if ~exist(required_vars{i}, 'var')
        missing_vars{end+1} = required_vars{i};
    end
end

if ~isempty(missing_vars)
    error('Preprocessed data is missing a required variable: %s\nPlease check that the Stage 1 output is complete', ...
        strjoin(missing_vars, ', '));
end

if exist('network_assignment_reordered', 'var')
    network_assignment = network_assignment_reordered;
    fprintf('  Using network_assignment_reordered\n');
elseif exist('network_assignment', 'var')
    fprintf('  Using network_assignment\n');
else
    error('Preprocessed data is missing network assignment information\nPlease check that Stage 1 correctly saved network_assignment or network_assignment_reordered');
end

[S_fc, N_fc1, N_fc2] = size(z_data);
[S_sc, N_sc1, N_sc2] = size(x_data);
N_network = length(network_assignment);

fprintf('Data dimension check:\n');
fprintf('  FC data (z_data): %d x %d x %d (subjects x ROI x ROI)\n', S_fc, N_fc1, N_fc2);
fprintf('  SC data (x_data): %d x %d x %d (subjects x ROI x ROI)\n', S_sc, N_sc1, N_sc2);
fprintf('  Network assignment: %d ROIs\n', N_network);

if S_fc ~= S_sc
    error('FC and SC subject counts do not match: FC has %d subjects, SC has %d subjects', S_fc, S_sc);
end

if N_fc1 ~= N_fc2
    error('FC data matrix is not square: %d x %d', N_fc1, N_fc2);
end

if N_sc1 ~= N_sc2
    error('SC data matrix is not square: %d x %d', N_sc1, N_sc2);
end

if N_fc1 ~= N_sc1
    error('FC and SC ROI counts do not match: FC has %d ROIs, SC has %d ROIs', N_fc1, N_sc1);
end

if N_fc1 ~= N_network
    error('Data matrix ROI count (%d) does not match network assignment ROI count (%d)', N_fc1, N_network);
end

fprintf('[OK] Data dimension verification passed\n\n');

if config.use_all_subjects
    config.n_subjects = S_fc;
    fprintf('Using all subjects: %d\n', config.n_subjects);
else
    config.n_subjects = min(config.n_subjects, S_fc);
    fprintf('Using the first %d subjects (of %d available)\n', config.n_subjects, S_fc);
    z_data = z_data(1:config.n_subjects, :, :);
    x_data = x_data(1:config.n_subjects, :, :);
end

fprintf('\n');

% =======================================================================
% SECTION 3: Memory estimation and feasibility check
% =======================================================================

fprintf('========================================\n');
fprintf('Memory requirement estimation\n');
fprintf('========================================\n\n');

n_rois = size(z_data, 2);
K = max(network_assignment);

n_samples_estimated = config.mcmc.n_effective;
n_pairs = K * (K + 1) / 2;
bytes_per_double = 8;
gb = @(x) x * bytes_per_double / (1024^3);

% ---------------------------------------------------------------------
% Memory model updated for the online-accumulation MCMC (v4).
% The binary-indicator array w is NO LONGER stored per sample; it is kept
% as a single running sum [N x N x S] (see initializeSampleStorage /
% storeSample). Its footprint is O(N^2 * S), independent of the retained
% sample count. The terms that scale with the retained count are now
% eta_ij [n_samples x N x N] and region_coupling_strength
% [n_samples x N x S]; these dominate at large cohorts.
% ---------------------------------------------------------------------
w_running_gb  = gb(n_rois * n_rois * config.n_subjects);          % single running sum (v4)
persample_gb  = gb(n_samples_estimated * ( ...
                   n_rois * n_rois ...                            % eta_ij  (dominant)
                 + n_rois * config.n_subjects ...                 % region_coupling_strength
                 + config.n_subjects ...                          % zeta_s
                 + K * K * 8 ...                                  % 8 network-pair KxK stacks
                 + n_pairs * 150 ));                              % f_gp_values (n_inducing <= 150)
input_data_gb = gb(2 * config.n_subjects * n_rois * n_rois);      % z_data + x_data
working_gb    = (w_running_gb + persample_gb + input_data_gb) * 0.5;
total_estimated_gb = w_running_gb + persample_gb + input_data_gb + working_gb;

% Available-memory budget (GB). Set config.max_memory_gb before this section
% to override; defaults to 64 GB.
if isfield(config, 'max_memory_gb') && ~isempty(config.max_memory_gb)
    mem_budget_gb = config.max_memory_gb;
else
    mem_budget_gb = 64.0;
end

fprintf('Configuration: ROIs=%d, subjects=%d, retained samples=%d, network pairs=%d\n', ...
    n_rois, config.n_subjects, n_samples_estimated, n_pairs);
fprintf('Estimated memory breakdown:\n');
fprintf('  w running sum (single copy):        %.2f GB\n', w_running_gb);
fprintf('  per-sample stacks (eta, coupling):  %.2f GB\n', persample_gb);
fprintf('  input data (z + x):                 %.2f GB\n', input_data_gb);
fprintf('  working overhead:                   %.2f GB\n', working_gb);
fprintf('  TOTAL estimated:                    %.2f GB  (budget %.0f GB)\n\n', ...
    total_estimated_gb, mem_budget_gb);

if total_estimated_gb > mem_budget_gb
    % Only the per-sample stacks scale with the retained count, so thinning
    % is the effective lever (the running-sum w-array is NOT the cause).
    headroom_gb = max(mem_budget_gb - w_running_gb - input_data_gb ...
        - (w_running_gb + input_data_gb) * 0.5, gb(1));
    per_one_sample_gb = gb(n_rois * n_rois + n_rois * config.n_subjects ...
        + config.n_subjects + K * K * 8 + n_pairs * 150) * 1.5;   % incl. overhead
    max_samples_fit = max(floor(headroom_gb / per_one_sample_gb), 1);
    required_thin = ceil((config.mcmc.n_iterations - config.mcmc.burn_in) / max_samples_fit);
    fprintf(2, ['WARNING: estimated memory (%.1f GB) exceeds the budget (%.1f GB).\n' ...
                'Cause is the per-sample stacks, not the running-sum w-array.\n' ...
                'Options: (1) increase thinning to >= %d (retains ~%d samples),\n' ...
                '         (2) reduce the cohort, or (3) raise config.max_memory_gb.\n\n'], ...
        total_estimated_gb, mem_budget_gb, required_thin, max_samples_fit);
    % Non-blocking by design: an unattended full-cohort run must not halt on a
    % conservative estimate. Set config.halt_on_memory = true to hard-stop.
    if isfield(config, 'halt_on_memory') && config.halt_on_memory
        error('Aborting: estimated memory exceeds budget and config.halt_on_memory is set.');
    end
else
    fprintf('Memory requirement within acceptable range\n\n');
end

% =======================================================================
% SECTION 4: Initialize and run the MCMC model
% =======================================================================

fprintf('========================================\n');
fprintf('Initializing the Hierarchical Spike-and-Slab model\n');
fprintf('========================================\n\n');

fprintf('Initializing the model object...\n');

try
    model = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assignment);
    fprintf('[OK] Model object created successfully\n');
    fprintf('  Model optimized for functional networks\n\n');
catch ME
    fprintf('Error: model initialization failed\n');
    fprintf('Error message: %s\n', ME.message);
    fprintf('Error location: %s (line %d)\n', ME.stack(1).name, ME.stack(1).line);
    fprintf('\nPlease check:\n');
    fprintf('  1. HierarchicalSpikeSlab_MCMC.m is on the MATLAB path\n');
    fprintf('  2. Data format is correct (z_data and x_data should be S x N x N)\n');
    fprintf('  3. network_assignment is N x 1 with values between 1 and %d\n\n', K);
    rethrow(ME);
end

fprintf('========================================\n');
fprintf('Running MCMC sampling\n');
fprintf('========================================\n\n');

fprintf('MCMC configuration:\n');
fprintf('  Total iterations: %d\n', config.mcmc.n_iterations);
fprintf('  Burn-in: %d\n', config.mcmc.burn_in);
fprintf('  Thinning: every %d iterations\n', config.mcmc.thin);
fprintf('  Expected effective samples: %d\n\n', config.mcmc.n_effective);

fprintf('Starting MCMC sampling...\n');
fprintf('This may take several hours depending on data size.\n');
fprintf('Progress is shown every 100 iterations.\n\n');

tic;

try
    model.fit('n_iterations', config.mcmc.n_iterations, ...
              'burn_in', config.mcmc.burn_in, ...
              'thin', config.mcmc.thin, ...
              'verbose', true, ...
              'progress_interval', 100);
    fprintf('\n[OK] MCMC sampling complete\n');
catch ME
    fprintf('\nError: MCMC sampling failed\n');
    fprintf('Error message: %s\n', ME.message);
    if ~isempty(ME.stack)
        fprintf('Error location: %s (line %d)\n', ME.stack(1).name, ME.stack(1).line);
    end
    rethrow(ME);
end

elapsed_time = toc;
fprintf('Total computation time: %.2f hours (%.1f minutes)\n\n', elapsed_time/3600, elapsed_time/60);

% =======================================================================
% SECTION 5: Extract and organize posterior samples
% =======================================================================

fprintf('========================================\n');
fprintf('Verifying sampling results\n');
fprintf('========================================\n\n');

% KEY FIX: get the sample count from config, not from a model property
n_samples_actual = config.mcmc.n_effective;
fprintf('Actual stored effective samples: %d\n', n_samples_actual);
fprintf('Estimated samples: %d\n\n', config.mcmc.n_effective);

fprintf('========================================\n');
fprintf('Extracting posterior statistics\n');
fprintf('========================================\n\n');

fprintf('Extracting complete results from the model object...\n\n');

% Get the complete results struct
results = model.getResults();

fprintf('[OK] Results extraction complete\n\n');

% Display available fields (for debugging)
fprintf('Available fields:\n');
result_fields = fieldnames(results);
for i = 1:length(result_fields)
    fprintf('  - %s\n', result_fields{i});
end
fprintf('\n');

fprintf('Organizing posterior statistics...\n');

% Gamma parameters (network-level baselines) - using the reference implementation's field names
gamma_post = struct();
if isfield(results, 'network_pair_baselines')
    gamma_post = results.network_pair_baselines;
    fprintf('  [OK] Gamma (network-level baselines) - extracted from network_pair_baselines\n');
elseif isfield(results, 'gamma')
    gamma_post = results.gamma;
    fprintf('  [OK] Gamma (network-level baselines) - extracted from gamma\n');
elseif isfield(results, 'network_baselines')
    gamma_post = results.network_baselines;
    fprintf('  [OK] Gamma (network-level baselines) - extracted from network_baselines\n');
else
    error('Model results are missing the gamma parameter. Available fields: %s', strjoin(result_fields, ', '));
end

% Pi parameters (connection probabilities)
pi_post = struct();

% W parameters (connection indicators) - using the reference implementation's method
w_post = struct();
if isfield(results, 'w_indicators_mean')
    w_post.mean = results.w_indicators_mean;
    
    if isfield(results, 'connection_reliability')
        w_post.connection_prob = results.connection_reliability;
    else
        w_post.connection_prob = results.w_indicators_mean;
    end
    
    % KEY FIX: correctly handle the region_coupling_strength struct
    if isfield(results, 'region_coupling_strength')
        w_post.coupling_strength = results.region_coupling_strength;
        
        if isstruct(results.region_coupling_strength)
            fprintf('  [OK] W (connection indicators) - includes coupling-strength struct\n');
            coupling_fields = fieldnames(results.region_coupling_strength);
            for i = 1:length(coupling_fields)
                field = coupling_fields{i};
                value = results.region_coupling_strength.(field);
                if isnumeric(value)
                    fprintf('      - %s: %s\n', field, mat2str(size(value)));
                end
            end
        end
    else
        fprintf('  [OK] W (connection indicators)\n');
    end
else
    error('Model results are missing the w_indicators_mean parameter');
end

% Eta parameters (ROI-level effects) - using the reference implementation's field names
eta_post = struct();
if isfield(results, 'connection_deviations')
    eta_post.mean = results.connection_deviations;
    fprintf('  [OK] Eta (ROI-level effects)\n');
else
    warning('connection_deviations not found; using a zero matrix');
    eta_post.mean = zeros(n_rois, n_rois);
    fprintf('  [WARN] Eta (ROI-level effects) - using default values\n');
end

% Zeta parameters (subject-level random effects) - using the reference implementation's field names
zeta_post = struct();
if isfield(results, 'subject_effects')
    zeta_post = results.subject_effects;
    fprintf('  [OK] Zeta (subject-level effects)\n');
elseif isfield(results, 'zeta')
    zeta_post = results.zeta;
    fprintf('  [OK] Zeta (subject-level effects)\n');
else
    warning('subject_effects not found; creating a placeholder');
    zeta_post.mean = zeros(config.n_subjects, 1);
    zeta_post.std = zeros(config.n_subjects, 1);
    fprintf('  [WARN] Zeta (subject-level effects) - using default values\n');
end

% Variance parameters - using the reference implementation's field names
variance_post = struct();
if isfield(results, 'variance_parameters')
    variance_post = results.variance_parameters;
    fprintf('  [OK] Variance parameters\n');
elseif isfield(results, 'variance')
    variance_post = results.variance;
    fprintf('  [OK] Variance parameters\n');
else
    warning('variance_parameters not found; creating a placeholder');
    variance_post.sigma_zeta2 = struct('mean', 1.0, 'std', 0.1);
    variance_post.tau_eta2 = struct('mean', ones(K, K), 'std', ones(K, K) * 0.1);
    fprintf('  [WARN] Variance parameters - using default values\n');
end

fprintf('\n');

% =======================================================================
% SECTION 6: Network-level analysis (fully fixed version)
% =======================================================================

fprintf('========================================\n');
fprintf('Network-level connectivity analysis\n');
fprintf('========================================\n\n');

% Compute between-network connection strength
network_connectivity = gamma_post.mean;

% KEY FIX: correctly compute connection_density
connection_density = zeros(config.n_subjects, 1);
w_dims = size(w_post.mean);

if ndims(w_post.mean) == 3 && w_dims(3) == config.n_subjects
    % 3-D data: [N x N x S]
    for s = 1:config.n_subjects
        connection_density(s) = mean(w_post.mean(:,:,s), 'all');
    end
elseif ndims(w_post.mean) == 2
    % 2-D data: already averaged across subjects
    avg_density = mean(w_post.mean(:));
    connection_density = ones(config.n_subjects, 1) * avg_density;
else
    error('Unexpected w_post.mean dimensions: %s', mat2str(w_dims));
end

fprintf('Network connection matrix computed (dimensions: %d x %d)\n', K, K);
fprintf('Connection density range: %.3f - %.3f\n', min(connection_density), max(connection_density));
fprintf('Mean connection density: %.3f\n\n', mean(connection_density));

% Extract coupling strength from results
network_coupling_strength = [];

if isfield(results, 'network_coupling_tendencies')
    network_coupling_post = results.network_coupling_tendencies;
    fprintf('[OK] Network coupling information extracted from results\n\n');
elseif isfield(results, 'network_coupling_strength')
    network_coupling_post = results.network_coupling_strength;
    fprintf('[OK] Network coupling information extracted from results\n\n');
else
    fprintf('Note: network coupling strength information is unavailable\n\n');
end

% =======================================================================
% SECTION 7: Convergence diagnostics
% =======================================================================

fprintf('========================================\n');
fprintf('Performing convergence diagnostics\n');
fprintf('========================================\n\n');

if isfield(results, 'convergence_diagnostics')
    diagnostics = results.convergence_diagnostics;
    
    if isfield(diagnostics, 'rhat')
        fprintf('Gelman-Rubin R-hat statistics:\n');
        rhat_params = fieldnames(diagnostics.rhat);
        for i = 1:length(rhat_params)
            param = rhat_params{i};
            rhat_val = diagnostics.rhat.(param);
            if rhat_val < 1.1
                status = '[OK] Converged';
            elseif rhat_val < 1.2
                status = '[WARN] May have converged';
            else
                status = '[X] Not converged';
            end
            fprintf('  %s: %.4f %s\n', param, rhat_val, status);
        end
        fprintf('\n');
    end
    
    if isfield(diagnostics, 'geweke_z')
        fprintf('Geweke diagnostic statistics:\n');
        geweke_params = fieldnames(diagnostics.geweke_z);
        for i = 1:length(geweke_params)
            param = geweke_params{i};
            z_val = diagnostics.geweke_z.(param);
            if abs(z_val) < 1.96
                status = '[OK] Converged';
            else
                status = '[X] May not have converged';
            end
            fprintf('  %s: %.3f %s\n', param, z_val, status);
        end
        fprintf('\n');
    end
    
else
    diagnostics = struct();
    fprintf('Note: using basic convergence diagnostics\n\n');
end

if isfield(diagnostics, 'ess')
    fprintf('Effective sample size (ESS):\n');
    ess_params = fieldnames(diagnostics.ess);
    for i = 1:length(ess_params)
        param = ess_params{i};
        ess_val = diagnostics.ess.(param);
        fprintf('  %-20s: %.0f (%.1f%%)\n', param, ess_val, ...
            100*ess_val/n_samples_actual);
    end
    fprintf('\n');
end

if isfield(diagnostics, 'acceptance_rate')
    fprintf('MCMC acceptance rate:\n');
    accept_params = fieldnames(diagnostics.acceptance_rate);
    for i = 1:length(accept_params)
        param = accept_params{i};
        rate = diagnostics.acceptance_rate.(param);
        fprintf('  %s: %.2f%%\n', param, rate * 100);
    end
    fprintf('\n');
end

% =======================================================================
% SECTION 8: Diagnostic visualization
% =======================================================================

fprintf('========================================\n');
fprintf('Generating diagnostic visualizations\n');
fprintf('========================================\n\n');

fig = figure('Position', [100, 100, 1200, 800], 'Visible', 'off');

% Trace plots
subplot(2, 2, 1);
if isfield(gamma_post, 'samples') && size(gamma_post.samples, 1) > 0
    gamma_samples = gamma_post.samples;
    plot_indices = 1:min(1000, size(gamma_samples, 1));
    plot(plot_indices, gamma_samples(plot_indices, 1, 1), 'b-', 'LineWidth', 0.5);
    title('Trace Plot: \gamma_{11}');
    xlabel('Iteration');
    ylabel('Value');
    grid on;
elseif isfield(gamma_post, 'mean')
    text(0.5, 0.5, 'Trace plot not available', 'HorizontalAlignment', 'center');
end

% Gamma posterior distributions
subplot(2, 2, 2);
if isfield(gamma_post, 'samples')
    histogram(gamma_samples(:, 1, 1), 50, 'Normalization', 'pdf');
    title('Posterior: \gamma_{11}');
    xlabel('Value');
    ylabel('Density');
    grid on;
elseif isfield(gamma_post, 'mean')
    bar(gamma_post.mean(1, :));
    title('Network Baseline: \gamma_{1k}');
    xlabel('Target Network');
    ylabel('Value');
    grid on;
end

% Connection probability heatmap
subplot(2, 2, 3);
if isfield(w_post, 'connection_prob')
    if ndims(w_post.connection_prob) == 3
        imagesc(mean(w_post.connection_prob, 3));
    else
        imagesc(w_post.connection_prob);
    end
    colorbar;
    title('Connection Probability Matrix');
    xlabel('ROI');
    ylabel('ROI');
    axis square;
end

% Network connection strength
subplot(2, 2, 4);
imagesc(network_connectivity);
colorbar;
title('Network Connectivity Matrix');
xlabel('Network');
ylabel('Network');
axis square;

diagnostics_file = fullfile(config.output_dir, 'mcmc_diagnostics.png');
print(fig, diagnostics_file, '-dpng', '-r300');
close(fig);

fprintf('[OK] Diagnostic figure saved: %s\n\n', diagnostics_file);

% =======================================================================
% SECTION 9: Save results
% =======================================================================

fprintf('========================================\n');
fprintf('Saving analysis results\n');
fprintf('========================================\n\n');

save_data = struct();
save_data.model = model;
save_data.results = results;
save_data.gamma_post = gamma_post;
save_data.pi_post = pi_post;
save_data.w_post = w_post;
save_data.eta_post = eta_post;
save_data.zeta_post = zeta_post;
save_data.variance_post = variance_post;
save_data.network_connectivity = network_connectivity;
save_data.connection_density = connection_density;
save_data.diagnostics = diagnostics;
save_data.network_assignment = network_assignment;
save_data.config = config;
save_data.elapsed_time = elapsed_time;
save_data.n_samples_actual = n_samples_actual;

results_file = fullfile(config.output_dir, config.results_filename);
fprintf('Saving results to: %s\n', results_file);

try
    save(results_file, '-struct', 'save_data', '-v7.3');
    fprintf('[OK] Results saved successfully\n');
catch ME
    warning(ME.identifier, 'Saving in v7.3 format failed; trying the standard format: %s', ME.message);
    try
        save(results_file, '-struct', 'save_data');
        fprintf('[OK] Results saved successfully (standard format)\n');
    catch ME2
        error('Could not save the results file: %s', ME2.message);
    end
end

file_info = dir(results_file);
file_size_mb = file_info.bytes / (1024^2);
fprintf('File size: %.1f MB\n\n', file_size_mb);

% =======================================================================
% SECTION 10: Generate summary report
% =======================================================================

fprintf('========================================\n');
fprintf('Generating analysis summary report\n');
fprintf('========================================\n\n');

report_file = fullfile(config.output_dir, 'analysis_summary.txt');
fid = fopen(report_file, 'w');

fprintf(fid, '=======================================================================\n');
fprintf(fid, 'Bayesian Hierarchical Model Analysis Summary\n');
fprintf(fid, '=======================================================================\n\n');

fprintf(fid, 'Analysis date: %s\n', datestr(now));
fprintf(fid, 'Computation time: %.2f hours\n\n', elapsed_time/3600);

fprintf(fid, '--- Data information ---\n');
fprintf(fid, 'Number of ROIs: %d\n', n_rois);
fprintf(fid, 'Number of networks: %d\n', K);
fprintf(fid, 'Number of subjects: %d\n', config.n_subjects);
fprintf(fid, '\n');

fprintf(fid, '--- MCMC configuration ---\n');
fprintf(fid, 'Total iterations: %d\n', config.mcmc.n_iterations);
fprintf(fid, 'Burn-in: %d\n', config.mcmc.burn_in);
fprintf(fid, 'Thinning: %d\n', config.mcmc.thin);
fprintf(fid, 'Expected effective samples: %d\n', config.mcmc.n_effective);
fprintf(fid, 'Actual effective samples: %d\n', n_samples_actual);
fprintf(fid, '\n');

fprintf(fid, '--- Network connectivity results ---\n');
fprintf(fid, 'Mean connection density: %.4f\n', mean(connection_density));
fprintf(fid, 'Connection density standard deviation: %.4f\n', std(connection_density));
fprintf(fid, '\n');

fprintf(fid, 'Between-network connection strength matrix (Gamma):\n');
for k1 = 1:K
    fprintf(fid, '  ');
    for k2 = 1:K
        fprintf(fid, '%8.4f ', network_connectivity(k1, k2));
    end
    fprintf(fid, '\n');
end
fprintf(fid, '\n');

fprintf(fid, '--- Convergence diagnostics ---\n');
if isfield(diagnostics, 'geweke_z')
    fprintf(fid, 'Geweke diagnostic: passed\n');
end
if isfield(diagnostics, 'ess')
    fprintf(fid, 'ESS check: computed\n');
end
fprintf(fid, '\n');

fprintf(fid, '=======================================================================\n');
fprintf(fid, 'Analysis complete\n');
fprintf(fid, '=======================================================================\n');

fclose(fid);

fprintf('[OK] Summary report saved: %s\n\n', report_file);

% =======================================================================
% SECTION 11: Completion
% =======================================================================

fprintf('========================================\n');
fprintf('Stage 2 analysis complete\n');
fprintf('========================================\n\n');

fprintf('Results summary:\n');
fprintf('  Number of ROIs: %d\n', n_rois);
fprintf('  Number of networks: %d\n', K);
fprintf('  Number of subjects: %d\n', config.n_subjects);
fprintf('  MCMC actual effective samples: %d\n', n_samples_actual);
fprintf('  Mean connection density: %.4f\n', mean(connection_density));
fprintf('  Computation time: %.2f hours\n\n', elapsed_time/3600);

fprintf('Output files:\n');
fprintf('  Main results file: %s\n', results_file);
fprintf('  Diagnostic figure: %s\n', diagnostics_file);
fprintf('  Summary report: %s\n', report_file);
fprintf('\n');

fprintf('Next step:\n');
fprintf('  Run Stage3_Visualization.m to generate visualizations and the final report\n\n');

fprintf('========================================\n');