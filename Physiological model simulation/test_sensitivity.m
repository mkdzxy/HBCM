function test_sensitivity(SC, network_assign, config)
    %TEST_SENSITIVITY exceedsparametersensitivity test
    %   verifymodelsensitivity and robustness to hyperparameter settings
    %   testeffect of different prior parameter configs onestimateresultchance
    %
    % input:
    %   SC - structural connectivity matrix (N x N)
    %   network_assign - network labels (N x 1)
    %   config - config struct with simulation and MCMC parameters
    
    fprintf('========================================\n');
    fprintf('test3: exceedsparametersensitivity test\n');
    fprintf('========================================\n\n');
    
    %% parameter settings
    G_fixed = 1.0;  % fixedglobal coupling strength
    
    % define configsexceedsparameterconfig
    % per the HierarchicalSpikeSlab_MCMC interface, set: 
    % - a_w, b_w: controls sigma_weak2 inverse-Gamma prior
    % - a_s, b_s: controls sigma_strong2 inverse-Gamma prior
    % 
    % for inverse-Gamma(a, b)distribution, mean = b/(a-1) (whena>1), variance ∝ b²/((a-1)²(a-2))
    % larger b raises prior variance expectation, smaller b lowers itvalue
    
    hyperparams = struct();
    
    % config1: baselineconfig(default)
    hyperparams(1).name = 'Config 1: baseline';
    hyperparams(1).a_w = 1.0;  % default
    hyperparams(1).b_w = 1.0;  % default
    hyperparams(1).a_s = 1.0;  % default
    hyperparams(1).b_s = 1.0;  % default
    hyperparams(1).description = 'default prior';
    
    % config2: weakconnectionlooser (larger b_w lets sigma_weak be larger)
    hyperparams(2).name = 'Config 2: loose weak';
    hyperparams(2).a_w = 1.0;
    hyperparams(2).b_w = 2.0;  % increase prior expectation
    hyperparams(2).a_s = 1.0;
    hyperparams(2).b_s = 1.0;
    hyperparams(2).description = 'b_w × 2';
    
    % config3: weakconnectionstricter (smaller b_w makes sigma_weak smaller)
    hyperparams(3).name = 'Config 3: strict weak';
    hyperparams(3).a_w = 1.0;
    hyperparams(3).b_w = 0.5;  % decrease prior expectation
    hyperparams(3).a_s = 1.0;
    hyperparams(3).b_s = 1.0;
    hyperparams(3).description = 'b_w × 0.5';
    
    % config4: strongconnectionlooser (larger b_s lets sigma_strong be larger)
    hyperparams(4).name = 'Config 4: loose strong';
    hyperparams(4).a_w = 1.0;
    hyperparams(4).b_w = 1.0;
    hyperparams(4).a_s = 1.0;
    hyperparams(4).b_s = 2.0;  % increase prior expectation
    hyperparams(4).description = 'b_s × 2';
    
    % config5: strongconnectionstricter (smaller b_s makes sigma_strong smaller)
    hyperparams(5).name = 'Config 5: strict strong';
    hyperparams(5).a_w = 1.0;
    hyperparams(5).b_w = 1.0;
    hyperparams(5).a_s = 1.0;
    hyperparams(5).b_s = 0.5;  % decrease prior expectation
    hyperparams(5).description = 'b_s × 0.5';
    
    % config6: both loose
    hyperparams(6).name = 'Config 6: both loose';
    hyperparams(6).a_w = 1.0;
    hyperparams(6).b_w = 1.5;
    hyperparams(6).a_s = 1.0;
    hyperparams(6).b_s = 1.5;
    hyperparams(6).description = 'b_w × 1.5, b_s × 1.5';
    
    % config7: both strict
    hyperparams(7).name = 'Config 7: both strict';
    hyperparams(7).a_w = 1.0;
    hyperparams(7).b_w = 0.7;
    hyperparams(7).a_s = 1.0;
    hyperparams(7).b_s = 0.7;
    hyperparams(7).description = 'b_w × 0.7, b_s × 0.7';
    
    % config8: extreme contrast
    hyperparams(8).name = 'Config 8: extreme';
    hyperparams(8).a_w = 1.0;
    hyperparams(8).b_w = 0.3;
    hyperparams(8).a_s = 1.0;
    hyperparams(8).b_s = 3.0;
    hyperparams(8).description = 'b_w × 0.3, b_s × 3';
    
    n_configs = length(hyperparams);
    
    fprintf('test config:\n');
    fprintf('  fixed G = %.2f\n', G_fixed);
    fprintf('  exceedsparameterconfigcountamount: %d\n', n_configs);
    fprintf('  number of subjects: %d\n', config.n_subjects);
    fprintf('  number of regions: %d\n\n', config.n_regions);
    
    for i = 1:n_configs
        fprintf('  config%d: %s (%s)\n', i, hyperparams(i).name, hyperparams(i).description);
    end
    fprintf('\n');
    
    %% step1: generateone set of fixed BOLD data (all configs use the samedata)
    fprintf('--------------------------------------\n');
    fprintf('step1: generate BOLD data(fixeddataset)\n');
    fprintf('--------------------------------------\n');
    fprintf('  usefixed G = %.2f generatedata once, forallconfiguse...\n', G_fixed);
    
    tic;
    [z_data, x_data, fc_empirical] = TestUtils.generateMultiSubjectBOLD(...
        SC, G_fixed, config.n_subjects, config);
    time_simulation = toc;
    
    % data cleaning
    z_data = max(min(z_data, 5), -5);
    z_data(~isfinite(z_data)) = 0;
    x_data(~isfinite(x_data)) = 0;
    
    % data quality check
    fc_mean = squeeze(mean(fc_empirical, 1));
    sc_fc_corr = TestUtils.computeSCFCCorrelation(SC, fc_mean);
    
    fprintf('  done (elapsed: %.1fs)\n', time_simulation);
    fprintf('  empiricalSC-FCcorrelation: %.3f\n', sc_fc_corr);
    fprintf('  datarange: z ∈ [%.2f, %.2f], x ∈ [%.2f, %.2f]\n\n', ...
        min(z_data(:)), max(z_data(:)), min(x_data(:)), max(x_data(:)));
    
    %% step2: for eachconfigfit model
    fprintf('--------------------------------------\n');
    fprintf('step2: exceedsparameterconfigscan andmodelfit\n');
    fprintf('--------------------------------------\n\n');
    
    % initialize metric storage
    metrics = struct();
    metrics.config_id = zeros(n_configs, 1);
    metrics.mean_coupling = zeros(n_configs, 1);
    metrics.std_coupling = zeros(n_configs, 1);
    metrics.cv_coupling = zeros(n_configs, 1);
    metrics.strong_connection_prop = zeros(n_configs, 1);
    metrics.model_sc_fc_corr = zeros(n_configs, 1);
    metrics.ess_weak = zeros(n_configs, 1);
    metrics.ess_strong = zeros(n_configs, 1);
    metrics.time_mcmc = zeros(n_configs, 1);
    
    for cfg_idx = 1:n_configs
        fprintf('[%d/%d] test %s\n', cfg_idx, n_configs, hyperparams(cfg_idx).name);
        fprintf('  parameter: %s\n', hyperparams(cfg_idx).description);
        
        % fit model
        fprintf('  fit hierarchicalspike-and-slabmodel...\n');
        tic;
        
        try
            % step1: create model object first (withoutexceedsparameter)
            model = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assign);
            
            % step2: usesetHyperparametersmethod to setexceedsparameter
            model.setHyperparameters(...
                'a_w', hyperparams(cfg_idx).a_w, ...
                'b_w', hyperparams(cfg_idx).b_w, ...
                'a_s', hyperparams(cfg_idx).a_s, ...
                'b_s', hyperparams(cfg_idx).b_s);
            
            % step3: runrowMCMCsampling
            model.fit('n_iterations', config.n_iterations, ...
                      'burn_in', config.burn_in, ...
                      'thin', config.thin, ...
                      'verbose', false);
            
            metrics.time_mcmc(cfg_idx) = toc;
            
            % extract results
            results = model.getResults();
            
            % store metrics
            metrics.config_id(cfg_idx) = cfg_idx;
            
            % fix1: correctly extractcoupling strength - usew_indicators_mean
            if isfield(results, 'w_indicators_mean')
                w_indicators = results.w_indicators_mean;
                
                % check dimension and reduce over subject dimension if neededmean
                if ndims(w_indicators) == 3
                    % if 3D array (N x N x S), reduce over subject dimensionmean
                    w_indicators = squeeze(mean(w_indicators, 3));
                end
                
                % extract values from coupling strength matrix (excluding diagonal)
                N = config.n_regions;
                coupling_values = [];
                for i = 1:N
                    for j = (i+1):N
                        coupling_values = [coupling_values; w_indicators(i, j)];
                    end
                end
                
                metrics.mean_coupling(cfg_idx) = mean(coupling_values);
                metrics.std_coupling(cfg_idx) = std(coupling_values);
                
                % computeCVadd divide-by-zero guard
                if metrics.mean_coupling(cfg_idx) > 1e-10
                    metrics.cv_coupling(cfg_idx) = metrics.std_coupling(cfg_idx) / metrics.mean_coupling(cfg_idx);
                else
                    metrics.cv_coupling(cfg_idx) = NaN;
                end
            else
                warning('config%d: cannot findtow_indicators_meanfield', cfg_idx);
                metrics.mean_coupling(cfg_idx) = NaN;
                metrics.std_coupling(cfg_idx) = NaN;
                metrics.cv_coupling(cfg_idx) = NaN;
            end
            
            % fix2: correctly extractstrong connection proportion
            if isfield(results, 'w_indicators_mean')
                w_indicators = results.w_indicators_mean;
                if ndims(w_indicators) == 3
                    w_indicators = squeeze(mean(w_indicators, 3));
                end
                
                % usethreshold 0.5 determines strong connection (other thresholds possiblevalue)
                N = config.n_regions;
                strong_connections = 0;
                total_connections = 0;
                for i = 1:N
                    for j = (i+1):N
                        total_connections = total_connections + 1;
                        if w_indicators(i, j) > 0.5
                            strong_connections = strong_connections + 1;
                        end
                    end
                end
                metrics.strong_connection_prop(cfg_idx) = strong_connections / total_connections;
            else
                metrics.strong_connection_prop(cfg_idx) = NaN;
            end
            
            % fix3: correctcomputeSC-FCcorrelation
            % usew_indicatorsas model predictionfunctionalconnection
            if isfield(results, 'w_indicators_mean')
                w_indicators = results.w_indicators_mean;
                if ndims(w_indicators) == 3
                    w_indicators = squeeze(mean(w_indicators, 3));
                end
                
                % symmetrizematrixforSC-FCcorrelationcompute
                fc_model = w_indicators + w_indicators';
                metrics.model_sc_fc_corr(cfg_idx) = TestUtils.computeSCFCCorrelation(SC, fc_model);
            else
                metrics.model_sc_fc_corr(cfg_idx) = NaN;
            end
            
            % ESScompute
            samples = model.getSamples();
            if isfield(samples, 'sigma_weak2') && ~isempty(samples.sigma_weak2)
                sigma_weak_samples = samples.sigma_weak2(1:samples.n_stored);
                metrics.ess_weak(cfg_idx) = computeESS(sigma_weak_samples);
            else
                metrics.ess_weak(cfg_idx) = NaN;
            end
            
            if isfield(samples, 'sigma_strong2') && ~isempty(samples.sigma_strong2)
                sigma_strong_samples = samples.sigma_strong2(1:samples.n_stored, :, :);
                metrics.ess_strong(cfg_idx) = computeESS(sigma_strong_samples(:));
            else
                metrics.ess_strong(cfg_idx) = NaN;
            end
            
            % outputsimplemetric
            fprintf('  mean coupling strength: %.4f\n', metrics.mean_coupling(cfg_idx));
            fprintf('  coefficient of variation: %.3f\n', metrics.cv_coupling(cfg_idx));
            fprintf('  strong connection proportion: %.3f\n', metrics.strong_connection_prop(cfg_idx));
            fprintf('  modelSC-FCcorrelation: %.3f\n', metrics.model_sc_fc_corr(cfg_idx));
            fprintf('  ESS (weak): %.0f, ESS (strong): %.0f\n', ...
                metrics.ess_weak(cfg_idx), metrics.ess_strong(cfg_idx));
            fprintf('  fitelapsed: %.1fs\n\n', metrics.time_mcmc(cfg_idx));
            
        catch ME
            % if an error occurs, log and continue
            fprintf('  error: %s\n', ME.message);
            fprintf('  skip thisconfig\n\n');
            
            % set toNaN
            metrics.config_id(cfg_idx) = cfg_idx;
            metrics.mean_coupling(cfg_idx) = NaN;
            metrics.std_coupling(cfg_idx) = NaN;
            metrics.cv_coupling(cfg_idx) = NaN;
            metrics.strong_connection_prop(cfg_idx) = NaN;
            metrics.model_sc_fc_corr(cfg_idx) = NaN;
            metrics.ess_weak(cfg_idx) = NaN;
            metrics.ess_strong(cfg_idx) = NaN;
            metrics.time_mcmc(cfg_idx) = toc;
        end
    end
    
    %% step3: analysisandvisualize
    fprintf('--------------------------------------\n');
    fprintf('step3: resultanalysisandvisualize\n');
    fprintf('--------------------------------------\n');
    
    % createresulttable
    T = table(metrics.config_id, ...
              arrayfun(@(i) hyperparams(i).name, 1:n_configs, 'UniformOutput', false)', ...
              metrics.mean_coupling, ...
              metrics.cv_coupling, ...
              metrics.strong_connection_prop, ...
              metrics.model_sc_fc_corr, ...
              metrics.ess_weak, ...
              metrics.ess_strong, ...
              metrics.time_mcmc, ...
              'VariableNames', {'ConfigID', 'Name', 'MeanCoupling', 'CV', ...
                                'StrongProp', 'SC_FC_Corr', 'ESS_Weak', ...
                                'ESS_Strong', 'Time_sec'});
    
    fprintf('\nresultsummarytable:\n');
    disp(T);
    
    % visualize1: keymetriccomparison
    fig1 = figure('Position', [100, 100, 1400, 800]);
    
    subplot(2, 3, 1);
    bar(1:n_configs, metrics.mean_coupling, 'FaceColor', [0.3, 0.6, 0.8]);
    ylabel('mean coupling strength', 'FontSize', 11);
    xlabel('config number', 'FontSize', 11);
    title('mean coupling strength', 'FontSize', 12, 'FontWeight', 'bold');
    xticks(1:n_configs);
    grid on;
    
    subplot(2, 3, 2);
    bar(1:n_configs, metrics.cv_coupling, 'FaceColor', [0.6, 0.4, 0.7]);
    ylabel('coefficient of variation', 'FontSize', 11);
    xlabel('config number', 'FontSize', 11);
    title('coupling strengthcoefficient of variation', 'FontSize', 12, 'FontWeight', 'bold');
    xticks(1:n_configs);
    grid on;
    
    subplot(2, 3, 3);
    bar(1:n_configs, metrics.strong_connection_prop, 'FaceColor', [0.8, 0.5, 0.3]);
    ylabel('proportion', 'FontSize', 11);
    xlabel('config number', 'FontSize', 11);
    title('strong connection proportion', 'FontSize', 12, 'FontWeight', 'bold');
    ylim([0, 1]);
    xticks(1:n_configs);
    grid on;
    
    subplot(2, 3, 4);
    bar(1:n_configs, metrics.model_sc_fc_corr, 'FaceColor', [0.4, 0.7, 0.5]);
    ylabel('correlation coefficient', 'FontSize', 11);
    xlabel('config number', 'FontSize', 11);
    title('modelSC-FCcorrelation', 'FontSize', 12, 'FontWeight', 'bold');
    xticks(1:n_configs);
    grid on;
    
    subplot(2, 3, 5);
    bar(1:n_configs, [metrics.ess_weak, metrics.ess_strong]);
    ylabel('ESS', 'FontSize', 11);
    xlabel('config number', 'FontSize', 11);
    legend({'Weak', 'Strong'}, 'Location', 'best');
    title('effective sample size', 'FontSize', 12, 'FontWeight', 'bold');
    xticks(1:n_configs);
    grid on;
    
    subplot(2, 3, 6);
    bar(1:n_configs, metrics.time_mcmc / 60, 'FaceColor', [0.5, 0.5, 0.5]);
    ylabel('time (min)', 'FontSize', 11);
    xlabel('config number', 'FontSize', 11);
    title('MCMCfittime', 'FontSize', 12, 'FontWeight', 'bold');
    xticks(1:n_configs);
    grid on;
    
    sgtitle('test3: exceedsparameterconfigsensitivityanalysis', 'FontSize', 16, 'FontWeight', 'bold');
    
    % ensure figure rendering complete
    drawnow;
    
    % save figure (headless-safe; .fig dropped - not used by the paper)
    if isfield(config, 'save_figures') && config.save_figures
        TestUtils.saveFigureSafe(fig1, fullfile(config.save_dir, 'test3_sensitivity_comparison.png'));
    end
    if ishandle(fig1), close(fig1); end
    
    % visualize2: stabilityanalysis
    fig2 = figure('Position', [100, 100, 1400, 600]);
    
    % filter outNaNvalue
    valid_idx = ~isnan(metrics.mean_coupling);
    
    subplot(1, 3, 1);
    if any(valid_idx)
        plot(find(valid_idx), metrics.mean_coupling(valid_idx), 'o-', ...
            'LineWidth', 2, 'MarkerSize', 10, 'Color', [0.3, 0.6, 0.8], ...
            'MarkerFaceColor', [0.3, 0.6, 0.8]);
        hold on;
        yline(mean(metrics.mean_coupling(valid_idx)), '--r', 'LineWidth', 2, ...
            'Label', sprintf('mean=%.4f', mean(metrics.mean_coupling(valid_idx))));
        hold off;
        xlabel('config number', 'FontSize', 11);
        ylabel('coupling strength', 'FontSize', 11);
        title('coupling strengthacrossconfigstability', 'FontSize', 12, 'FontWeight', 'bold');
        grid on;
        xticks(find(valid_idx));
    end
    
    subplot(1, 3, 2);
    valid_idx2 = ~isnan(metrics.strong_connection_prop);
    if any(valid_idx2)
        plot(find(valid_idx2), metrics.strong_connection_prop(valid_idx2), 's-', ...
            'LineWidth', 2, 'MarkerSize', 10, 'Color', [0.8, 0.5, 0.3], ...
            'MarkerFaceColor', [0.8, 0.5, 0.3]);
        hold on;
        yline(mean(metrics.strong_connection_prop(valid_idx2)), '--r', 'LineWidth', 2, ...
            'Label', sprintf('mean=%.3f', mean(metrics.strong_connection_prop(valid_idx2))));
        hold off;
        xlabel('config number', 'FontSize', 11);
        ylabel('proportion', 'FontSize', 11);
        title('strong connection proportionstability', 'FontSize', 12, 'FontWeight', 'bold');
        ylim([0, 1]);
        grid on;
        xticks(find(valid_idx2));
    end
    
    subplot(1, 3, 3);
    valid_idx3 = ~isnan(metrics.model_sc_fc_corr);
    if any(valid_idx3)
        plot(find(valid_idx3), metrics.model_sc_fc_corr(valid_idx3), 'd-', ...
            'LineWidth', 2, 'MarkerSize', 10, 'Color', [0.4, 0.7, 0.5], ...
            'MarkerFaceColor', [0.4, 0.7, 0.5]);
        hold on;
        yline(mean(metrics.model_sc_fc_corr(valid_idx3)), '--r', 'LineWidth', 2, ...
            'Label', sprintf('mean=%.3f', mean(metrics.model_sc_fc_corr(valid_idx3))));
        hold off;
        xlabel('config number', 'FontSize', 11);
        ylabel('correlation coefficient', 'FontSize', 11);
        title('SC-FCcorrelationstability', 'FontSize', 12, 'FontWeight', 'bold');
        grid on;
        xticks(find(valid_idx3));
    end
    
    sgtitle('test3: modelestimateacrossconfigstability', 'FontSize', 16, 'FontWeight', 'bold');
    
    % ensure figure rendering complete
    drawnow;
    
    % save figure (headless-safe; .fig dropped - not used by the paper)
    if isfield(config, 'save_figures') && config.save_figures
        TestUtils.saveFigureSafe(fig2, fullfile(config.save_dir, 'test3_sensitivity_stability.png'));
    end
    if ishandle(fig2), close(fig2); end
    
    % save results
    sensitivity_results = struct();
    sensitivity_results.G = G_fixed;
    sensitivity_results.metrics = metrics;
    sensitivity_results.hyperparams = hyperparams;
    sensitivity_results.table = T;
    sensitivity_results.sc_fc_corr = sc_fc_corr;
    sensitivity_results.time_simulation = time_simulation;
    
    save(fullfile(config.save_dir, 'test3_sensitivity_results.mat'), 'sensitivity_results');
    writetable(T, fullfile(config.save_dir, 'test3_sensitivity_results.csv'));
    
    fprintf('  results saved to: %s/test3_sensitivity_results.mat\n', config.save_dir);
    fprintf('  results saved to: %s/test3_sensitivity_results.csv\n', config.save_dir);
    
    % computestabilitystatistic(filterNaN)
    fprintf('\n');
    valid_coupling = metrics.mean_coupling(~isnan(metrics.mean_coupling));
    valid_strong_prop = metrics.strong_connection_prop(~isnan(metrics.strong_connection_prop));
    valid_sc_fc = metrics.model_sc_fc_corr(~isnan(metrics.model_sc_fc_corr));
    valid_ess_weak = metrics.ess_weak(~isnan(metrics.ess_weak));
    valid_ess_strong = metrics.ess_strong(~isnan(metrics.ess_strong));
    
    if ~isempty(valid_coupling)
        coupling_cv = std(valid_coupling) / mean(valid_coupling);
        fprintf('  mean coupling strength: mean=%.4f, CV=%.3f\n', mean(valid_coupling), coupling_cv);
    end
    if ~isempty(valid_strong_prop)
        strong_cv = std(valid_strong_prop) / (mean(valid_strong_prop) + 1e-10);
        fprintf('  strong connection proportion: mean=%.3f, CV=%.3f\n', mean(valid_strong_prop), strong_cv);
    end
    if ~isempty(valid_sc_fc)
        fprintf('  SC-FCcorrelation: mean=%.3f, std=%.3f\n', mean(valid_sc_fc), std(valid_sc_fc));
    end
    if ~isempty(valid_ess_weak)
        fprintf('  meanESS (weak): %.0f\n', mean(valid_ess_weak));
    end
    if ~isempty(valid_ess_strong)
        fprintf('  meanESS (strong): %.0f\n', mean(valid_ess_strong));
    end
    
    %% determine whether test passes
    fprintf('\n========================================\n');
    fprintf('test result determination\n');
    fprintf('========================================\n');
    
    % criteria: 
    % 1. mean coupling strengthCV should be small(< 0.2indicatesstable)
    % 2. strong connection proportionCV should be small(< 0.3indicatesstable)
    % 3. SC-FCcorrelationshouldcomparestable(std < 0.1)
    % 4. at least 75% of configs ranrow
    
    test_passed = false;
    n_passed_criteria = 0;
    
    success_rate = sum(~isnan(metrics.mean_coupling)) / n_configs;
    fprintf('success rate: %.1f%% (%d/%dconfig)\n', success_rate*100, ...
        sum(~isnan(metrics.mean_coupling)), n_configs);
    
    if success_rate >= 0.75
        fprintf('✓ Criterion 1 passed: at least 75%% of configs ranrow\n');
        n_passed_criteria = n_passed_criteria + 1;
    else
        fprintf('✗ standard1failed: success rate below 75%%\n');
    end
    
    if ~isempty(valid_coupling) && coupling_cv < 0.2
        fprintf('✓ Criterion 2 passed: mean coupling strengthCV=%.3f < 0.2 (stable)\n', coupling_cv);
        n_passed_criteria = n_passed_criteria + 1;
    elseif ~isempty(valid_coupling)
        fprintf('⚠ Criterion 2 partially passed: mean coupling strengthCV=%.3f slightly higher\n', coupling_cv);
    else
        fprintf('✗ standard2failed: no valid data\n');
    end
    
    if ~isempty(valid_strong_prop) && strong_cv < 0.3
        fprintf('✓ Criterion 3 passed: strong connection proportionCV=%.3f < 0.3 (stable)\n', strong_cv);
        n_passed_criteria = n_passed_criteria + 1;
    elseif ~isempty(valid_strong_prop)
        fprintf('⚠ Criterion 3 partially passed: strong connection proportionCV=%.3f slightly higher\n', strong_cv);
    else
        fprintf('✗ standard3failed: no valid data\n');
    end
    
    if ~isempty(valid_sc_fc) && std(valid_sc_fc) < 0.1
        fprintf('✓ Criterion 4 passed: SC-FCcorrelationstd=%.3f < 0.1 (stable)\n', std(valid_sc_fc));
        n_passed_criteria = n_passed_criteria + 1;
    elseif ~isempty(valid_sc_fc)
        fprintf('⚠ Criterion 4 partially passed: SC-FCcorrelationstd=%.3f slightly higher\n', std(valid_sc_fc));
    else
        fprintf('✗ standard4failed: no valid data\n');
    end
    
    fprintf('\n');
    if n_passed_criteria >= 3
        fprintf('✓ Test passed (%d/4 criteria)\n', n_passed_criteria);
        fprintf('  modelshows good robustness to hyperparameter settings\n');
        test_passed = true;
    elseif n_passed_criteria >= 2
        fprintf('⚠ Test partially passed (%d/4 criteria)\n', n_passed_criteria);
        fprintf('  modelsomewhat sensitive to some hyperparameter settings\n');
    else
        fprintf('✗ Test failed (only%d/4 criteria)\n', n_passed_criteria);
        fprintf('  modeltoo sensitive to hyperparameter settings\n');
    end
    
    fprintf('========================================\n');
    
end

function ess = computeESS(samples)
    % simple ESS (autocorrelation-basedcorrelation)
    if isempty(samples) || all(isnan(samples))
        ess = NaN;
        return;
    end
    
    samples = samples(:);
    n = length(samples);
    
    % removeNaN
    samples = samples(~isnan(samples));
    if length(samples) < 10
        ess = NaN;
        return;
    end
    
    % standardize
    if std(samples) < 1e-10
        ess = length(samples);  % if variance is 0, ESS equals the sample sizecount
        return;
    end
    
    samples = (samples - mean(samples)) / std(samples);
    
    % computeautocorrelation
    max_lag = min(100, floor(length(samples) / 2));
    acf = zeros(max_lag + 1, 1);
    
    for lag = 0:max_lag
        if lag == 0
            acf(lag + 1) = 1;
        else
            acf(lag + 1) = corr(samples(1:end-lag), samples(lag+1:end));
        end
        
        % stop when autocorrelation turns negative
        if lag > 0 && acf(lag + 1) < 0
            acf = acf(1:lag);
            break;
        end
    end
    
    % computeESS
    tau = 1 + 2 * sum(acf(2:end));
    ess = length(samples) / tau;
end