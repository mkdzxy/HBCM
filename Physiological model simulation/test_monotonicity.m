function test_monotonicity(SC, network_assign, config)
    %TEST_MONOTONICITY monotonicity test
    %   verify that as global coupling strength G increases, estimated coupling metrics increase monotonically
    %
    % testhypothesis:
    %   as G increases, brain network functional connectivity shouldstrengthen
    %   modelestimated coupling metrics should reflect this monotonic increase
    %
    % input:
    %   SC - structural connectivity matrix (N x N)
    %   network_assign - network labels (N x 1)
    %   config - config struct with simulation and MCMC parameters
    
    fprintf('========================================\n');
    fprintf('monotonicity test: Gvalue vs coupling strength\n');
    fprintf('========================================\n\n');
    
    %% parameter settings
    % recommend more test points for reliable statistical inference
    G_values = 0.8:0.025:1.2; 
    n_G = length(G_values);
    
    fprintf('test config:\n');
    fprintf('  Gvalue range: [%.1f, %.1f]\n', min(G_values), max(G_values));
    fprintf('  Gvaluecountamount: %d\n', n_G);
    fprintf('  number of subjects: %d\n', config.n_subjects);
    fprintf('  number of regions: %d\n\n', config.n_regions);
    
    %% step1: generateBOLD data under different G valuesfit model
    fprintf('step1: Gvaluescan andmodelfit\n');
    fprintf('----------------------------------------\n');
    
    % initialize result storage
    metrics = struct();
    metrics.G = zeros(n_G, 1);
    metrics.mean_coupling = zeros(n_G, 1);
    metrics.median_coupling = zeros(n_G, 1);
    metrics.std_coupling = zeros(n_G, 1);
    metrics.prop_strong = zeros(n_G, 1);
    metrics.sc_fc_corr = zeros(n_G, 1);
    metrics.ess = zeros(n_G, 1);
    metrics.time_simulation = zeros(n_G, 1);
    metrics.time_mcmc = zeros(n_G, 1);
    
    for g_idx = 1:n_G
        G_current = G_values(g_idx);
        fprintf('\n[%d/%d] test G = %.2f\n', g_idx, n_G, G_current);
        
        % generate BOLD data
        fprintf('  generate BOLD data...\n');
        tic;
        [z_data, x_data, fc_empirical] = TestUtils.generateMultiSubjectBOLD(...
            SC, G_current, config.n_subjects, config);
        metrics.time_simulation(g_idx) = toc;
        
        % data cleaning
        z_data = max(min(z_data, 5), -5);
        z_data(~isfinite(z_data)) = 0;
        x_data(~isfinite(x_data)) = 0;
        
        % computeempiricalSC-FCcorrelation
        fc_mean = squeeze(mean(fc_empirical, 1));
        metrics.sc_fc_corr(g_idx) = TestUtils.computeSCFCCorrelation(SC, fc_mean);
        
        fprintf('  empiricalSC-FCcorrelation: %.3f\n', metrics.sc_fc_corr(g_idx));
        
        % fit model
        fprintf('  fit hierarchicalspike-and-slabmodel...\n');
        tic;
        model = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assign);
        model.fit('n_iterations', config.n_iterations, ...
                  'burn_in', config.burn_in, ...
                  'thin', config.thin, ...
                  'verbose', false);
        metrics.time_mcmc(g_idx) = toc;
        
        % extract results
        results = model.getResults();
        
        % store metrics
        metrics.G(g_idx) = G_current;
        
        coupling_matrix = results.region_coupling_strength.coupling_strength;
        metrics.mean_coupling(g_idx) = mean(coupling_matrix(:));
        metrics.median_coupling(g_idx) = median(coupling_matrix(:));
        metrics.std_coupling(g_idx) = std(coupling_matrix(:));
        
        metrics.prop_strong(g_idx) = mean(results.w_indicators_mean(:));
        metrics.ess(g_idx) = results.convergence_diagnostics.sigma_weak2_ess;
        
        fprintf('  mean coupling strength: %.4f\n', metrics.mean_coupling(g_idx));
        fprintf('  strong connection proportion: %.3f\n', metrics.prop_strong(g_idx));
        fprintf('  ESS: %.0f\n', metrics.ess(g_idx));
    end
    
    fprintf('\ndatagenerateandmodelfitdone\n');
    
    %% step2: monotonicityanalysis
    fprintf('\n========================================\n');
    fprintf('step2: monotonicitystatisticsanalysis\n');
    fprintf('========================================\n');
    
    %% 2.1 Spearmanrank correlation test
    fprintf('\n(1) Spearmanrank correlation test:\n');
    fprintf('----------------------------------------\n');
    
    [rho_mean, p_mean_corr] = corr(metrics.G, metrics.mean_coupling, 'Type', 'Spearman');
    [rho_median, p_median_corr] = corr(metrics.G, metrics.median_coupling, 'Type', 'Spearman');
    [rho_prop, p_prop_corr] = corr(metrics.G, metrics.prop_strong, 'Type', 'Spearman');
    
    % ensure all correlation coefficients and p-values are scalars
    rho_mean = rho_mean(1);
    p_mean_corr = p_mean_corr(1);
    rho_median = rho_median(1);
    p_median_corr = p_median_corr(1);
    rho_prop = rho_prop(1);
    p_prop_corr = p_prop_corr(1);
    
    fprintf('  mean coupling strength: ρ = %.4f, p = %.4f %s\n', ...
        rho_mean, p_mean_corr, TestUtils.significanceString(p_mean_corr));
    fprintf('  medianstrongdegree:   ρ = %.4f, p = %.4f %s\n', ...
        rho_median, p_median_corr, TestUtils.significanceString(p_median_corr));
    fprintf('  strong connection proportion:   ρ = %.4f, p = %.4f %s\n', ...
        rho_prop, p_prop_corr, TestUtils.significanceString(p_prop_corr));
    
    %% 2.2 Mann-Kendalltrend test
    fprintf('\n(2) Mann-Kendalltrend test:\n');
    fprintf('----------------------------------------\n');
    
    [mk_stat_mean, mk_p_mean] = TestUtils.mannKendallTest(metrics.mean_coupling);
    [mk_stat_prop, mk_p_prop] = TestUtils.mannKendallTest(metrics.prop_strong);
    
    % ensure statistic and p-value are scalars
    mk_stat_mean = mk_stat_mean(1);
    mk_p_mean = mk_p_mean(1);
    mk_stat_prop = mk_stat_prop(1);
    mk_p_prop = mk_p_prop(1);
    
    fprintf('  mean coupling strength: statistic = %.2f, p = %.4f %s\n', ...
        mk_stat_mean, mk_p_mean, TestUtils.significanceString(mk_p_mean));
    fprintf('  strong connection proportion:   statistic = %.2f, p = %.4f %s\n', ...
        mk_stat_prop, mk_p_prop, TestUtils.significanceString(mk_p_prop));
    
    %% 2.3 linear fitand fitdegree
    fprintf('\n(3) linear fitanalysis:\n');
    fprintf('----------------------------------------\n');
    
    % mean coupling strengthlinear fit
    p_fit_mean = polyfit(metrics.G, metrics.mean_coupling, 1);
    y_pred_mean = polyval(p_fit_mean, metrics.G);
    ss_res_mean = sum((metrics.mean_coupling - y_pred_mean).^2);
    ss_tot_mean = sum((metrics.mean_coupling - mean(metrics.mean_coupling)).^2);
    r2_mean = 1 - ss_res_mean / ss_tot_mean;
    
    fprintf('  mean coupling strength:\n');
    fprintf('    fit equation: y = %.4f * G + %.4f\n', p_fit_mean(1), p_fit_mean(2));
    fprintf('    R² = %.4f\n', r2_mean);
    fprintf('    slope > 0: %s\n', TestUtils.boolString(p_fit_mean(1) > 0));
    
    % strong connection proportionlinear fit
    p_fit_prop = polyfit(metrics.G, metrics.prop_strong, 1);
    y_pred_prop = polyval(p_fit_prop, metrics.G);
    ss_res_prop = sum((metrics.prop_strong - y_pred_prop).^2);
    ss_tot_prop = sum((metrics.prop_strong - mean(metrics.prop_strong)).^2);
    r2_prop = 1 - ss_res_prop / ss_tot_prop;
    
    fprintf('  strong connection proportion:\n');
    fprintf('    fit equation: y = %.4f * G + %.4f\n', p_fit_prop(1), p_fit_prop(2));
    fprintf('    R² = %.4f\n', r2_prop);
    fprintf('    slope > 0: %s\n', TestUtils.boolString(p_fit_prop(1) > 0));
    
    %% 2.4 monotonicitycheck
    fprintf('\n(4) strictmonotonicitycheck:\n');
    fprintf('----------------------------------------\n');
    
    % checkwhether non-monotonic points exist
    diff_mean = diff(metrics.mean_coupling);
    diff_prop = diff(metrics.prop_strong);
    
    n_decreasing_mean = sum(diff_mean < 0);
    n_decreasing_prop = sum(diff_prop < 0);
    
    monotonic_mean = (n_decreasing_mean == 0);
    monotonic_prop = (n_decreasing_prop == 0);
    
    fprintf('  mean coupling strength:\n');
    fprintf('    strictly monotonically increasing: %s\n', TestUtils.boolString(monotonic_mean));
    fprintf('    number of decreasing points: %d/%d\n', n_decreasing_mean, n_G-1);
    
    fprintf('  strong connection proportion:\n');
    fprintf('    strictly monotonically increasing: %s\n', TestUtils.boolString(monotonic_prop));
    fprintf('    number of decreasing points: %d/%d\n', n_decreasing_prop, n_G-1);
    
    %% step3: test pass determination
    fprintf('\n========================================\n');
    fprintf('step3: test result determination\n');
    fprintf('========================================\n\n');
    
    % criteria
    % note: when there are few G values(n_G < 5), statistical testpower is low
    % in this case we relax criteria or skip sometest
    if n_G >= 5
        % when there are enough data pointsusestrictstandard
        pass_spearman_mean = (rho_mean > 0.80) && (p_mean_corr < 0.05);
        pass_spearman_prop = (rho_prop > 0.70) && (p_prop_corr < 0.05);
        pass_mk_mean = (mk_p_mean < 0.05) && (mk_stat_mean > 0);
    else
        % datawith few points, only check correlation direction
        warning('Gvaluefew (%d), statistical testlimited power, useloosecriteria', n_G);
        pass_spearman_mean = (rho_mean > 0);
        pass_spearman_prop = (rho_prop > 0);
        pass_mk_mean = (mk_stat_mean > 0);
    end
    
    pass_r2_mean = (r2_mean > 0.70);
    pass_positive_slope = (p_fit_mean(1) > 0) && (p_fit_prop(1) > 0);
    pass_convergence = all(metrics.ess > 100);
    
    fprintf('criteria:\n');
    fprintf('----------------------------------------\n');
    
    if n_G < 5
        fprintf('Warning: Gvaluefew (%d), statistical inference reliability limited\n\n', n_G);
    end
    
    if pass_spearman_mean
        fprintf('Mean coupling strength Spearman correlation significant (rho=%.3f, p=%.4f)\n', rho_mean, p_mean_corr);
    else
        fprintf('Mean coupling strength Spearman correlation insufficient (rho=%.3f, p=%.4f)\n', rho_mean, p_mean_corr);
    end
    
    if pass_spearman_prop
        fprintf('Strong connection proportion Spearman correlation significant (rho=%.3f, p=%.4f)\n', rho_prop, p_prop_corr);
    else
        fprintf('Strong connection proportion Spearman correlation insufficient (rho=%.3f, p=%.4f)\n', rho_prop, p_prop_corr);
    end
    
    if pass_mk_mean
        fprintf('Mann-Kendall trend test significant (statistic=%.2f, p=%.4f)\n', mk_stat_mean, mk_p_mean);
    else
        fprintf('Mann-Kendall trend test not significant (statistic=%.2f, p=%.4f)\n', mk_stat_mean, mk_p_mean);
    end
    
    if pass_r2_mean
        fprintf('Linear fit good (R2=%.3f > 0.70)\n', r2_mean);
    else
        fprintf('Linear fit insufficient (R2=%.3f)\n', r2_mean);
    end
    
    if pass_positive_slope
        fprintf('Fit slope positive\n');
    else
        fprintf('Fit slope insufficientreduce\n');
    end
    
    if pass_convergence
        fprintf('Model converged well for all G values (minESS=%.0f)\n', min(metrics.ess));
    else
        fprintf('✗ Some G values: model convergence insufficient (minESS=%.0f)\n', min(metrics.ess));
    end
    
    n_passed = sum([pass_spearman_mean, pass_spearman_prop, pass_mk_mean, ...
                    pass_r2_mean, pass_positive_slope, pass_convergence]);
    
    fprintf('\noverall conclusion:\n');
    fprintf('========================================\n');
    
    if n_passed >= 5
        fprintf('✓ Monotonicity test passed (%d/6  items)\n\n', n_passed);
        fprintf('modelestimatecoupling strengthmetricandglobalcouplingparameterGshows\n');
        fprintf('significantpositive monotonic relationship, as expected.\n');
    elseif n_passed >= 4
        fprintf('⚠ Monotonicity test partially passed (%d/6  items)\n\n', n_passed);
        fprintf('modelestimatecoupling strengthmetricgenerally increases with Gstrengthen, \n');
        fprintf('but some metric monotonicity is suboptimal.\n');
    else
        fprintf('✗ monotonicity testfailed (%d/6  items)\n\n', n_passed);
        fprintf('modelestimatecoupling strengthmetricandGmonotonicrelationshipnot obvious, \n');
        fprintf('may indicate model design or parameter issues.\n');
    end
    
    fprintf('========================================\n');
    
    %% step5: save results
    monotonicity_results = struct();
    monotonicity_results.G_values = metrics.G;
    monotonicity_results.mean_coupling = metrics.mean_coupling;
    monotonicity_results.median_coupling = metrics.median_coupling;
    monotonicity_results.std_coupling = metrics.std_coupling;
    monotonicity_results.prop_strong = metrics.prop_strong;
    monotonicity_results.sc_fc_corr = metrics.sc_fc_corr;
    monotonicity_results.ess = metrics.ess;
    monotonicity_results.spearman_rho = rho_mean;
    monotonicity_results.spearman_p = p_mean_corr;
    monotonicity_results.mk_stat = mk_stat_mean;
    monotonicity_results.mk_p = mk_p_mean;
    monotonicity_results.r_squared = r2_mean;
    monotonicity_results.linear_fit_coeffs = p_fit_mean;
    monotonicity_results.test_passed = (n_passed >= 5);
    monotonicity_results.n_criteria_passed = n_passed;
    
    save(fullfile(config.save_dir, 'test1_monotonicity_results.mat'), ...
        'monotonicity_results');
    fprintf('  resultsave\n');
    
    %% step4: visualization result
    fprintf('\nstep4: generate visualization\n');
    fprintf('----------------------------------------\n');
    
    fig = figure('Position', [50, 50, 1600, 1000]);
    
    % subplot1: mean coupling strength vs G
    subplot(2, 3, 1);
    plot(metrics.G, metrics.mean_coupling, 'o-', ...
        'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', [0.2, 0.4, 0.8]);
    hold on;
    plot(metrics.G, y_pred_mean, 'r--', 'LineWidth', 2);
    xlabel('global coupling strength G', 'FontSize', 11);
    ylabel('mean coupling strength', 'FontSize', 11);
    title(sprintf('mean coupling strength (R²=%.3f)', r2_mean), ...
        'FontSize', 12, 'FontWeight', 'bold');
    legend({'observed value', 'linear fit'}, 'Location', 'best');
    grid on;
    
    % subplot2: strong connection proportion vs G
    subplot(2, 3, 2);
    plot(metrics.G, metrics.prop_strong, 's-', ...
        'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', [0.8, 0.2, 0.2]);
    hold on;
    plot(metrics.G, y_pred_prop, 'r--', 'LineWidth', 2);
    xlabel('global coupling strength G', 'FontSize', 11);
    ylabel('strong connection proportion', 'FontSize', 11);
    title(sprintf('strong connection proportion (R²=%.3f)', r2_prop), ...
        'FontSize', 12, 'FontWeight', 'bold');
    legend({'observed value', 'linear fit'}, 'Location', 'best');
    grid on;
    ylim([0, 1]);
    
    % subplot3: median coupling strength vs G
    subplot(2, 3, 3);
    plot(metrics.G, metrics.median_coupling, '^-', ...
        'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', [0.3, 0.7, 0.3]);
    xlabel('global coupling strength G', 'FontSize', 11);
    ylabel('median coupling strength', 'FontSize', 11);
    title(sprintf('medianstrongdegree (ρ=%.3f)', rho_median), ...
        'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    
    % subplot4: SC-FCcorrelation vs G
    subplot(2, 3, 4);
    plot(metrics.G, metrics.sc_fc_corr, 'd-', ...
        'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', [0.7, 0.5, 0.8]);
    xlabel('global coupling strength G', 'FontSize', 11);
    ylabel('SC-FCcorrelation', 'FontSize', 11);
    title('dataqualitymetric', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    
    % subplot5: ESS vs G
    subplot(2, 3, 5);
    plot(metrics.G, metrics.ess, 'p-', ...
        'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', [0.9, 0.6, 0.2]);
    hold on;
    yline(100, 'r--', 'LineWidth', 2);
    xlabel('global coupling strength G', 'FontSize', 11);
    ylabel('effective sample size (ESS)', 'FontSize', 11);
    title('convergencediagnostics', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    
    % subplot6: statistical summary
    subplot(2, 3, 6);
    axis off;
    
    summary_text = {
        '\bfmonotonicity testsummary';
        '';
        sprintf('\\bfGvalue range: [%.1f, %.1f]', min(metrics.G), max(metrics.G));
        sprintf('\\bftestpointscount: %d', n_G);
        '';
        '\bfstatistical test:';
        sprintf('  Spearman ρ: %.3f', rho_mean);
        sprintf('  pvalue: %.4f', p_mean_corr);
        sprintf('  MKtest: p=%.4f', mk_p_mean);
        '';
        '\bffitquality:';
        sprintf('  R²: %.3f', r2_mean);
        sprintf('  slope: %.4f', p_fit_mean(1));
        '';
        '\bfconvergencestatus:';
        sprintf('  minESS: %.0f', min(metrics.ess));
        sprintf('  meanESS: %.0f', mean(metrics.ess));
        '';
        sprintf('\\bfpass criteria: %d/6', n_passed);
    };
    
    text(0.1, 0.9, summary_text, 'FontSize', 10, ...
        'VerticalAlignment', 'top', 'Interpreter', 'tex');
    
    sgtitle('test1: monotonicity testresult', 'FontSize', 16, 'FontWeight', 'bold');
    
    % save figure (headless-safe; .fig dropped - not used by the paper)
    if isfield(config, 'save_figures') && config.save_figures
        TestUtils.saveFigureSafe(fig, fullfile(config.save_dir, 'test1_monotonicity.png'));
    end
    if ishandle(fig), close(fig); end
    
    fprintf('\nmonotonicity testdone\n');
    fprintf('========================================\n');
end