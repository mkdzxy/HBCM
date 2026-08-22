%% run_all_tests.m
% Complete physiological model test suite
% Test hierarchical spike-and-slab model on BOLD-simulated data

clear; close all; clc;

fprintf('========================================\n');
fprintf('Physiological model test suite\n');
fprintf('========================================\n\n');

%% globalparameter settings
config = struct();

% datadimension
config.n_subjects = 30;
config.n_regions = 50;
config.n_networks = 4;

% BOLDsimulationparameter
config.T_simulation = 400;    % simulationduration(s)
config.TR = 2;                % samplingperiod(s)
config.noise_std = 0.08;      % base noise level

% MCMCparameter
config.n_iterations = 2000;
config.burn_in = 1000;
config.thin = 2;

% figure output
% MATLAB figures here are diagnostic only - the paper's physiological figures are
% drawn in R from the CSVs written by convert_mat_to_csv. Set true to re-enable.
config.save_figures = false;

% Headless-safe graphics: never open an on-screen window. This is what prevents
% the macOS print/saveas handshake timeout that stalls the suite under -batch.
set(0, 'DefaultFigureVisible', 'off');

% savepath
config.save_dir = 'test_results';
if ~exist(config.save_dir, 'dir')
    mkdir(config.save_dir);
end

% randomseed
rng(42);

fprintf('config parameters:\n');
fprintf('  number of subjects: %d\n', config.n_subjects);
fprintf('  number of regions: %d\n', config.n_regions);
fprintf('  networkcount: %d\n', config.n_networks);
fprintf('  MCMCiteration: %d\n', config.n_iterations);
fprintf('\n');

%% generatefixedstructural connectivity matrix
fprintf('Generate modular structural connectivity matrix...\n');
SC = TestUtils.generateModularSC(config.n_regions, config.n_networks, ...
    'normalize_method', 'eigenvalue', ...
    'distance_decay', true, ...
    'hub_nodes', true); % useeigenvaluenormalize
network_assign = TestUtils.generateNetworkLabels(config.n_regions, config.n_networks);

% visualizeSCmatrix
if config.save_figures
    fig_sc = figure('Position', [100, 100, 600, 500], 'Visible', 'off');
    imagesc(SC);
    colorbar;
    title('structural connectivity matrix (SC)');
    xlabel('brain region');
    ylabel('brain region');
    axis square;
    TestUtils.saveFigureSafe(fig_sc, fullfile(config.save_dir, 'SC_matrix.png'));
    if ishandle(fig_sc), close(fig_sc); end
end

fprintf('SCmatrixstatistics:\n');
fprintf('  mean: %.3f\n', mean(SC(:)));
fprintf('  std: %.3f\n', std(SC(:)));
fprintf('  nonzero elementsproportion: %.2f%%\n', 100*sum(SC(:)>0)/numel(SC));
fprintf('\n');

%% test1: monotonicity test
fprintf('========================================\n');
fprintf('test1: monotonicity test\n');
fprintf('========================================\n');
test_monotonicity(SC, network_assign, config);

%% test2: separation test

config.noise_std = 0.04;      % base noise level

fprintf('\n========================================\n');
fprintf('test2: separation test\n');
fprintf('========================================\n');
test_separation(SC, network_assign, config);

%% test3: sensitivity test
fprintf('\n========================================\n');
fprintf('test3: sensitivity test\n');
fprintf('========================================\n');
test_sensitivity(SC, network_assign, config)

%% test4: heterogeneity test
fprintf('\n========================================\n');
fprintf('test4: heterogeneity test\n');
fprintf('========================================\n');
test_heterogeneity(SC, network_assign, config)


%% summary
fprintf('\n========================================\n');
fprintf('alltestdone!\n');
fprintf('resultsave: %s\n', config.save_dir);
fprintf('========================================\n');