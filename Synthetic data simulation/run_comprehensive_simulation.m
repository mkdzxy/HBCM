%% Comprehensive Simulation Study for Subject-Specific Strong Coupling Identification
% Compare Proposed method with CompetingMethods
% Test different data scales, SNR levels, and SC-FC relationship types

clear; clc; close all;

%% ======================== Simulation Parameter Settings ========================

% Data scale parameters (flexible configuration)
scale_configs = struct();
scale_configs.small = struct('N', 30, 'S', 20, 'K', 3);
scale_configs.medium = struct('N', 40, 'S', 30, 'K', 4);
scale_configs.large = struct('N', 60, 'S', 50, 'K', 5);

% Select scales to test (can choose multiple)
scales_to_test = {'medium'};

% SNR levels
snr_levels = 0.3:0.1:0.8;
% snr_levels = 0.5;

% SC-FC relationship types
relationship_types = {'linear', 'sigmoid', 'quadratic', 'sinusoidal', 'mixed', 'random'};
% relationship_types = {'linear'};


% Subject variability
subject_variability = 0.3;

% Methods to compare
methods_to_run = {
    'Proposed',                      
    'Method1_HierarchicalLinear',    
    'Method2_EmpiricalBayes',        
    'Method3_NetworkPermutation',    
    'Method4_Communicability'        
};

% Random seed (ensure reproducibility)
base_seed = 12345;

% Results save path
results_dir = 'simulation_results';
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

%% ======================== Main Simulation Loop ========================

fprintf('\n');
fprintf('╔═══════════════════════════════════════════════════════════╗\n');
fprintf('║  Subject-Specific Strong Coupling - Comprehensive Study  ║\n');
fprintf('╚═══════════════════════════════════════════════════════════╝\n');
fprintf('\n');

% Initialize result storage
all_results = struct();
result_counter = 1;

% Loop: Data scale
for scale_idx = 1:length(scales_to_test)
    scale_name = scales_to_test{scale_idx};
    scale_config = scale_configs.(scale_name);
    
    N = scale_config.N;
    S = scale_config.S;
    K = scale_config.K;
    
    fprintf('\n┌─────────────────────────────────────────────────────────┐\n');
    fprintf('│ Data Scale: %s (N=%d, S=%d, K=%d)\n', scale_name, N, S, K);
    fprintf('└─────────────────────────────────────────────────────────┘\n');
    
    % Loop: Relationship type
    for rel_idx = 1:length(relationship_types)
        rel_type = relationship_types{rel_idx};
        
        fprintf('\n▶ Relationship Type: %s\n', rel_type);
        fprintf('─────────────────────────────────────────────────────────\n');
        
        % Loop: SNR level
        for snr_idx = 1:length(snr_levels)
            snr = snr_levels(snr_idx);
            
            fprintf('\n  ● SNR = %.2f\n', snr);
            
            current_seed = base_seed + result_counter;
            
            try
                fprintf('  Generating synthetic data...\n');
                [z_data, x_data, w_true, ground_truth] = ...
                    SubjectSpecificDataGenerator.generate(...
                        'N', N, 'S', S, 'K', K, ...
                        'snr', snr, ...
                        'relationship_type', rel_type, ...
                        'subject_variability', subject_variability, ...
                        'seed', current_seed);
                
                comparison = SimulationEvaluator.compareAllMethods(...
                    z_data, x_data, w_true, ground_truth.network_assign, ...
                    methods_to_run);
                
                result_entry = struct();
                result_entry.scale = scale_name;
                result_entry.N = N;
                result_entry.S = S;
                result_entry.K = K;
                result_entry.snr = snr;
                result_entry.relationship_type = rel_type;
                result_entry.subject_variability = subject_variability;
                result_entry.seed = current_seed;
                result_entry.comparison = comparison;
                result_entry.ground_truth = ground_truth;
                
                all_results.(sprintf('result_%03d', result_counter)) = result_entry;
                
                fprintf('\n  ▸ Current Configuration Performance Summary:\n');
                disp(comparison.summary);
                
                result_counter = result_counter + 1;
                
            catch ME
                fprintf('\n  ✗ Error: %s\n', ME.message);
                fprintf('  Skipping current configuration...\n');
                continue;
            end
            
            fprintf('\n');
        end
    end
end

%% ======================== Save All Results ========================

fprintf('\nSaving simulation results...\n');
timestamp = datestr(now, 'yyyymmdd_HHMMSS');
save_filename = fullfile(results_dir, sprintf('simulation_results_%s.mat', timestamp));
save(save_filename, 'all_results', 'scale_configs', 'scales_to_test', ...
    'snr_levels', 'relationship_types', 'methods_to_run', 'subject_variability');
fprintf('Results saved to: %s\n', save_filename);
