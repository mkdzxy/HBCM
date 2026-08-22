%% export_all_tests_to_csv.m
% export all test results to CSV, compatible with R visualization scripts
% supportsTest 1 (monotonicity), Test 2 (separation), Test 3 (sensitivity), Test 4 (heterogeneity)

clear; clc;

fprintf('========================================\n');
fprintf('testresultbatch export tool\n');
fprintf('========================================\n\n');

%% config parameters
results_dir = 'test_results';
output_dir = fullfile(results_dir, 'exported_data');

% create output dir (if missing)
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
    fprintf('create output directory: %s\n\n', output_dir);
end

%% ========================================================================
%% Test 1: monotonicity test (Monotonicity Test)
%% ========================================================================

fprintf('========================================\n');
fprintf('Test 1: monotonicity test\n');
fprintf('========================================\n');

test1_file = fullfile(results_dir, 'test1_monotonicity_results.mat');

if exist(test1_file, 'file')
    fprintf('processing Test 1...\n');
    
    try
        load(test1_file);
        
        if ~exist('monotonicity_results', 'var')
            warning('Test 1: monotonicity_results variable not found');
        else
            % extractdata
            n_G = length(monotonicity_results.G_values);
            
            % create main data table
            T_test1_data = table();
            T_test1_data.G = monotonicity_results.G_values(:);
            T_test1_data.mean_coupling = monotonicity_results.mean_coupling(:);
            T_test1_data.std_coupling = monotonicity_results.std_coupling(:);
            T_test1_data.prop_strong = monotonicity_results.prop_strong(:);
            T_test1_data.sc_fc_corr = monotonicity_results.sc_fc_corr(:);
            
            % savemaindata
            test1_data_csv = fullfile(output_dir, 'test1_monotonicity_data.csv');
            writetable(T_test1_data, test1_data_csv);
            fprintf('  ✓ save: test1_monotonicity_data.csv\n');
            
            % create statistics summary table
            T_test1_stats = table();
            T_test1_stats.spearman_rho = monotonicity_results.spearman_rho;
            T_test1_stats.spearman_p = monotonicity_results.spearman_p;
            T_test1_stats.r_squared = monotonicity_results.r_squared;
            
            % extract slope and intercept from linear_fit_coeffs (coeffs = [slope, intercept])
            if isfield(monotonicity_results, 'linear_fit_coeffs')
                coeffs = monotonicity_results.linear_fit_coeffs;
                T_test1_stats.slope = coeffs(1);
                T_test1_stats.intercept = coeffs(2);
            end
            
            % addMann-Kendalltestresult
            if isfield(monotonicity_results, 'mk_stat')
                T_test1_stats.mk_stat = monotonicity_results.mk_stat;
            end
            if isfield(monotonicity_results, 'mk_p')
                T_test1_stats.mk_p = monotonicity_results.mk_p;
            end
            
            T_test1_stats.test_passed = double(monotonicity_results.test_passed);
            T_test1_stats.n_criteria_passed = monotonicity_results.n_criteria_passed;
            
            % optional field - ESS statistics
            if isfield(monotonicity_results, 'ess')
                T_test1_stats.min_ess = min(monotonicity_results.ess);
                T_test1_stats.mean_ess = mean(monotonicity_results.ess);
            end
            
            % save statistics summary
            test1_stats_csv = fullfile(output_dir, 'test1_monotonicity_stats.csv');
            writetable(T_test1_stats, test1_stats_csv);
            fprintf('  ✓ save: test1_monotonicity_stats.csv\n');
            
            fprintf('  Test 1 export complete: %dGvaluedata\n\n', n_G);
        end
        
    catch ME
        warning(ME.identifier, 'Test 1 export failed: %s', ME.message);
        fprintf('\n');
    end
    
else
    fprintf('  skip Test 1 (result file not found)\n\n');
end

%% ========================================================================
%% Test 2: separation test (Separation Test)
%% ========================================================================

fprintf('========================================\n');
fprintf('Test 2: separation test\n');
fprintf('========================================\n');

test2_file = fullfile(results_dir, 'test2_separation_results.mat');

if exist(test2_file, 'file')
    fprintf('processing Test 2...\n');
    
    try
        load(test2_file);
        
        if ~exist('separation_results', 'var')
            warning('Test 2: separation_results variable not found');
        else
            % create connection-level data table
            within_coupling = separation_results.within_coupling(:);
            between_coupling = separation_results.between_coupling(:);
            
            n_within = length(within_coupling);
            n_between = length(between_coupling);
            
            T_test2_connections = table();
            T_test2_connections.coupling_strength = [within_coupling; between_coupling];
            T_test2_connections.connection_type = [repmat({'within'}, n_within, 1); ...
                                                   repmat({'between'}, n_between, 1)];
            
            % saveconnectiondata
            test2_connections_csv = fullfile(output_dir, 'test2_separation_connections.csv');
            writetable(T_test2_connections, test2_connections_csv);
            fprintf('  ✓ save: test2_separation_connections.csv\n');
            
            % create statistics summary table
            T_test2_stats = table();
            T_test2_stats.mean_within = separation_results.mean_within;
            T_test2_stats.mean_between = separation_results.mean_between;
            T_test2_stats.std_within = separation_results.std_within;
            T_test2_stats.std_between = separation_results.std_between;
            T_test2_stats.difference = separation_results.mean_within - separation_results.mean_between;
            T_test2_stats.cohens_d = separation_results.cohens_d;
            T_test2_stats.p_ttest = separation_results.p_ttest;
            T_test2_stats.p_ranksum = separation_results.p_ranksum;
            T_test2_stats.t_statistic = separation_results.tstat;
            T_test2_stats.n_within = n_within;
            T_test2_stats.n_between = n_between;
            T_test2_stats.G = separation_results.G;
            
            % save statistics summary
            test2_stats_csv = fullfile(output_dir, 'test2_separation_stats.csv');
            writetable(T_test2_stats, test2_stats_csv);
            fprintf('  ✓ save: test2_separation_stats.csv\n');
            
            fprintf('  Test 2 export complete: %dwithin-network connection, %dbetween-network connection\n\n', ...
                n_within, n_between);
        end
        
    catch ME
        warning(ME.identifier, 'Test 2 export failed: %s', ME.message);
        fprintf('\n');
    end
    
else
    fprintf('  skip Test 2 (result file not found)\n\n');
end

%% ========================================================================
%% Test 3: sensitivity test (Sensitivity Test)
%% ========================================================================

fprintf('========================================\n');
fprintf('Test 3: sensitivity test\n');
fprintf('========================================\n');

test3_file = fullfile(results_dir, 'test3_sensitivity_results.mat');

if exist(test3_file, 'file')
    fprintf('processing Test 3...\n');
    
    try
        loaded_data = load(test3_file);
        
        % checkvariable name
        if isfield(loaded_data, 'sensitivity_results')
            sensitivity_results = loaded_data.sensitivity_results;
        elseif isfield(loaded_data, 'results')
            sensitivity_results = loaded_data.results;
        else
            error('sensitivity_results or results variable not found');
        end
        
        if ~isfield(sensitivity_results, 'metrics')
            warning('Test 3: metrics field missing');
        else
            metrics = sensitivity_results.metrics;
            n_configs = length(metrics.config_id);
            
            % create metrics table
            T_test3_metrics = table();
            T_test3_metrics.config_id = metrics.config_id(:);
            T_test3_metrics.mean_coupling = metrics.mean_coupling(:);
            T_test3_metrics.std_coupling = metrics.std_coupling(:);
            T_test3_metrics.cv_coupling = metrics.cv_coupling(:);
            T_test3_metrics.strong_connection_prop = metrics.strong_connection_prop(:);
            T_test3_metrics.model_sc_fc_corr = metrics.model_sc_fc_corr(:);
            T_test3_metrics.ess_weak = metrics.ess_weak(:);
            T_test3_metrics.ess_strong = metrics.ess_strong(:);
            T_test3_metrics.time_mcmc = metrics.time_mcmc(:);
            
            % add hyperparameter info
            if isfield(sensitivity_results, 'hyperparams')
                hyperparams = sensitivity_results.hyperparams;
                
                config_names = cell(n_configs, 1);
                a_w_vals = zeros(n_configs, 1);
                b_w_vals = zeros(n_configs, 1);
                a_s_vals = zeros(n_configs, 1);
                b_s_vals = zeros(n_configs, 1);
                
                for i = 1:n_configs
                    if i <= length(hyperparams)
                        config_names{i} = hyperparams(i).name;
                        a_w_vals(i) = hyperparams(i).a_w;
                        b_w_vals(i) = hyperparams(i).b_w;
                        a_s_vals(i) = hyperparams(i).a_s;
                        b_s_vals(i) = hyperparams(i).b_s;
                    else
                        config_names{i} = sprintf('config%d', i);
                        a_w_vals(i) = NaN;
                        b_w_vals(i) = NaN;
                        a_s_vals(i) = NaN;
                        b_s_vals(i) = NaN;
                    end
                end
                
                T_test3_metrics.config_name = config_names;
                T_test3_metrics.a_w = a_w_vals;
                T_test3_metrics.b_w = b_w_vals;
                T_test3_metrics.a_s = a_s_vals;
                T_test3_metrics.b_s = b_s_vals;
            end
            
            % savemetricdata
            test3_metrics_csv = fullfile(output_dir, 'test3_sensitivity_metrics.csv');
            writetable(T_test3_metrics, test3_metrics_csv);
            fprintf('  ✓ save: test3_sensitivity_metrics.csv\n');
            
            % createstabilitystatistics summary
            valid_coupling = metrics.mean_coupling(~isnan(metrics.mean_coupling));
            valid_strong_prop = metrics.strong_connection_prop(~isnan(metrics.strong_connection_prop));
            valid_sc_fc = metrics.model_sc_fc_corr(~isnan(metrics.model_sc_fc_corr));
            valid_ess_weak = metrics.ess_weak(~isnan(metrics.ess_weak));
            valid_ess_strong = metrics.ess_strong(~isnan(metrics.ess_strong));
            
            T_test3_stability = table();
            
            if ~isempty(valid_coupling)
                T_test3_stability.coupling_mean = mean(valid_coupling);
                T_test3_stability.coupling_std = std(valid_coupling);
                T_test3_stability.coupling_cv = std(valid_coupling) / mean(valid_coupling);
                T_test3_stability.coupling_min = min(valid_coupling);
                T_test3_stability.coupling_max = max(valid_coupling);
            else
                T_test3_stability.coupling_mean = NaN;
                T_test3_stability.coupling_std = NaN;
                T_test3_stability.coupling_cv = NaN;
                T_test3_stability.coupling_min = NaN;
                T_test3_stability.coupling_max = NaN;
            end
            
            if ~isempty(valid_strong_prop)
                T_test3_stability.strong_prop_mean = mean(valid_strong_prop);
                T_test3_stability.strong_prop_std = std(valid_strong_prop);
                T_test3_stability.strong_prop_cv = std(valid_strong_prop) / (mean(valid_strong_prop) + 1e-10);
                T_test3_stability.strong_prop_min = min(valid_strong_prop);
                T_test3_stability.strong_prop_max = max(valid_strong_prop);
            else
                T_test3_stability.strong_prop_mean = NaN;
                T_test3_stability.strong_prop_std = NaN;
                T_test3_stability.strong_prop_cv = NaN;
                T_test3_stability.strong_prop_min = NaN;
                T_test3_stability.strong_prop_max = NaN;
            end
            
            if ~isempty(valid_sc_fc)
                T_test3_stability.sc_fc_mean = mean(valid_sc_fc);
                T_test3_stability.sc_fc_std = std(valid_sc_fc);
                T_test3_stability.sc_fc_min = min(valid_sc_fc);
                T_test3_stability.sc_fc_max = max(valid_sc_fc);
            else
                T_test3_stability.sc_fc_mean = NaN;
                T_test3_stability.sc_fc_std = NaN;
                T_test3_stability.sc_fc_min = NaN;
                T_test3_stability.sc_fc_max = NaN;
            end
            
            if ~isempty(valid_ess_weak)
                T_test3_stability.ess_weak_mean = mean(valid_ess_weak);
                T_test3_stability.ess_weak_min = min(valid_ess_weak);
            else
                T_test3_stability.ess_weak_mean = NaN;
                T_test3_stability.ess_weak_min = NaN;
            end
            
            if ~isempty(valid_ess_strong)
                T_test3_stability.ess_strong_mean = mean(valid_ess_strong);
                T_test3_stability.ess_strong_min = min(valid_ess_strong);
            else
                T_test3_stability.ess_strong_mean = NaN;
                T_test3_stability.ess_strong_min = NaN;
            end
            
            T_test3_stability.n_configs = n_configs;
            T_test3_stability.n_valid = sum(~isnan(metrics.mean_coupling));
            T_test3_stability.success_rate = T_test3_stability.n_valid / n_configs;
            
            % savestabilitysummary
            test3_stability_csv = fullfile(output_dir, 'test3_sensitivity_stability.csv');
            writetable(T_test3_stability, test3_stability_csv);
            fprintf('  ✓ save: test3_sensitivity_stability.csv\n');
            
            fprintf('  Test 3 export complete: %dconfig, success rate %.1f%%\n\n', ...
                n_configs, T_test3_stability.success_rate * 100);
        end
        
    catch ME
        warning(ME.identifier, 'Test 3 export failed: %s', ME.message);
        fprintf('\n');
    end
    
else
    fprintf('  skip Test 3 (result file not found)\n\n');
end

%% ========================================================================
%% Test 4: heterogeneity test (Heterogeneity Test)
%% ========================================================================

fprintf('========================================\n');
fprintf('Test 4: heterogeneity test\n');
fprintf('========================================\n');

test4_file = fullfile(results_dir, 'test4_heterogeneity_results.mat');

if exist(test4_file, 'file')
    fprintf('processing Test 4...\n');
    
    try
        load(test4_file);
        
        if ~exist('heterogeneity_results', 'var')
            warning('Test 4: heterogeneity_results variable not found');
        else
            results = heterogeneity_results;
            
            % extractsubjectleveldata
            n_subjects = size(results.subject_coupling, 1);
            subject_ids = (1:n_subjects)';
            
            % compute mean coupling strength per subject
            mean_coupling_per_subject = mean(results.subject_coupling, 2);
            
            % create subjects data table
            T_test4_subjects = table();
            T_test4_subjects.subject_id = subject_ids;
            T_test4_subjects.mean_coupling = mean_coupling_per_subject;
            T_test4_subjects.true_group = results.true_labels;
            T_test4_subjects.cluster_label = results.cluster_labels;
            
            % add grouplabel
            group_names = cell(n_subjects, 1);
            for i = 1:n_subjects
                if results.true_labels(i) == 1
                    group_names{i} = sprintf('Weak (G=%.2f)', results.G_weak);
                else
                    group_names{i} = sprintf('Strong (G=%.2f)', results.G_strong);
                end
            end
            T_test4_subjects.group_name = group_names;
            T_test4_subjects.correctly_classified = (results.true_labels == results.cluster_labels);
            
            % savenumber of subjectsdata
            test4_subjects_csv = fullfile(output_dir, 'test4_heterogeneity_subjects.csv');
            writetable(T_test4_subjects, test4_subjects_csv);
            fprintf('  ✓ save: test4_heterogeneity_subjects.csv\n');
            
            % createstatistics summary
            weak_subjects = results.true_labels == 1;
            strong_subjects = results.true_labels == 2;
            
            T_test4_stats = table();
            T_test4_stats.n_subjects_total = n_subjects;
            T_test4_stats.n_subjects_per_group = n_subjects / 2;
            T_test4_stats.G_weak = results.G_weak;
            T_test4_stats.G_strong = results.G_strong;
            T_test4_stats.mean_corr_weak = results.mean_corr_weak;
            T_test4_stats.mean_corr_strong = results.mean_corr_strong;
            T_test4_stats.mean_corr_between = results.mean_corr_between;
            T_test4_stats.cohens_d = results.cohens_d;
            T_test4_stats.p_ttest = results.p_ttest;
            T_test4_stats.clustering_accuracy = results.clustering_accuracy;
            T_test4_stats.ari = results.ari;
            T_test4_stats.test_passed = double(results.test_passed);
            T_test4_stats.n_criteria_passed = results.n_criteria_passed;
            T_test4_stats.mean_coupling_weak = mean(mean_coupling_per_subject(weak_subjects));
            T_test4_stats.mean_coupling_strong = mean(mean_coupling_per_subject(strong_subjects));
            T_test4_stats.std_coupling_weak = std(mean_coupling_per_subject(weak_subjects));
            T_test4_stats.std_coupling_strong = std(mean_coupling_per_subject(strong_subjects));
            
            % save statistics summary
            test4_stats_csv = fullfile(output_dir, 'test4_heterogeneity_stats.csv');
            writetable(T_test4_stats, test4_stats_csv);
            fprintf('  ✓ save: test4_heterogeneity_stats.csv\n');
            
            % create confusionmatrix
            confusion = zeros(2, 2);
            for i = 1:n_subjects
                true_label = results.true_labels(i);
                pred_label = results.cluster_labels(i);
                confusion(true_label, pred_label) = confusion(true_label, pred_label) + 1;
            end
            
            T_test4_confusion = table();
            T_test4_confusion.true_label = [1; 1; 2; 2];
            T_test4_confusion.predicted_label = [1; 2; 1; 2];
            T_test4_confusion.count = [confusion(1,1); confusion(1,2); ...
                                       confusion(2,1); confusion(2,2)];
            T_test4_confusion.true_group = {'Weak'; 'Weak'; 'Strong'; 'Strong'};
            T_test4_confusion.predicted_group = {'Weak'; 'Strong'; 'Weak'; 'Strong'};
            
            total_per_group = [sum(confusion(1,:)); sum(confusion(1,:)); ...
                               sum(confusion(2,:)); sum(confusion(2,:))];
            T_test4_confusion.percentage = (T_test4_confusion.count ./ total_per_group) * 100;
            
            % saveconfusionmatrix
            test4_confusion_csv = fullfile(output_dir, 'test4_heterogeneity_confusion.csv');
            writetable(T_test4_confusion, test4_confusion_csv);
            fprintf('  ✓ save: test4_heterogeneity_confusion.csv\n');
            
            fprintf('  Test 4 export complete: %d subjects, accuracy %.1f%%\n\n', ...
                n_subjects, results.clustering_accuracy * 100);
        end
        
    catch ME
        warning(ME.identifier, 'Test 4 export failed: %s', ME.message);
        fprintf('\n');
    end
    
else
    fprintf('  skip Test 4 (result file not found)\n\n');
end

%% ========================================================================
%% summaryreport
%% ========================================================================

fprintf('========================================\n');
fprintf('export completesummary\n');
fprintf('========================================\n');

% checkall exported files
csv_files = dir(fullfile(output_dir, '*.csv'));
fprintf('exported %d CSV files total:\n', length(csv_files));
for i = 1:length(csv_files)
    fprintf('  %d. %s\n', i, csv_files(i).name);
end

fprintf('\nall files saved in: %s\n', output_dir);
fprintf('========================================\n');