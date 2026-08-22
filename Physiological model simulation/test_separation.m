function test_separation(SC, network_assign, config)
    %TEST_SEPARATION separation test: within-network vs between-networkcoupling strength
    %   verifymodelcan correctly identify modular structure, i.e.estimatecoupling strengthwithin-network
    %   significantly higher thanbetween-network
    %
    % input:
    %   SC - structural connectivity matrix (N x N), has modular features
    %   network_assign - network labels (N x 1), indicates each brain region assignmentnetwork
    %   config - config struct with simulation and MCMC parameters
    
    fprintf('parameter settings: G = 1.0 (fixed), number of subjects = %d\n\n', config.n_subjects);
    
    %% parameter settings
    G_fixed = 1.0;  % fixedglobal coupling strength
    
    %% 1. generate BOLD data
    fprintf('--------------------------------------\n');
    fprintf('step1: generate BOLD data\n');
    fprintf('--------------------------------------\n');
    fprintf('  usefixed G = %.2f generate %d  subjectsdata...\n', G_fixed, config.n_subjects);
    tic;
    
    [z_data, x_data, fc_empirical] = TestUtils.generateMultiSubjectBOLD(...
        SC, G_fixed, config.n_subjects, config);
    
    time_simulation = toc;
    fprintf('  done (elapsed: %.1fs)\n', time_simulation);
    
    % data quality check
    fc_mean = squeeze(mean(fc_empirical, 1));
    sc_fc_corr = TestUtils.computeSCFCCorrelation(SC, fc_mean);
    fprintf('  empiricalSC-FCcorrelation: %.3f\n', sc_fc_corr);
    
    % data cleaning
    z_data = max(min(z_data, 5), -5);
    z_data(~isfinite(z_data)) = 0;
    x_data(~isfinite(x_data)) = 0;
    
    fprintf('  datarange:\n');
    fprintf('    z_data: [%.3f, %.3f], mean=%.3f, std=%.3f\n', ...
        min(z_data(:)), max(z_data(:)), mean(z_data(:)), std(z_data(:)));
    fprintf('    x_data: [%.3f, %.3f], mean=%.3f, std=%.3f\n', ...
        min(x_data(:)), max(x_data(:)), mean(x_data(:)), std(x_data(:)));
    
    %% 2. fit hierarchicalspike-and-slabmodel
    fprintf('\n--------------------------------------\n');
    fprintf('step2: fit hierarchicalmodel\n');
    fprintf('--------------------------------------\n');
    tic;
    model = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assign);
    model.fit('n_iterations', config.n_iterations, ...
              'burn_in', config.burn_in, ...
              'thin', config.thin, ...
              'verbose', false);
    time_mcmc = toc;
    fprintf('  done (elapsed: %.1fs)\n', time_mcmc);
    
    %% 3. extract resultsand analyze within/between networkconnection
    fprintf('\n--------------------------------------\n');
    fprintf('step3: analysiswithin-networkbetweencoupling strengthdifference\n');
    fprintf('--------------------------------------\n');
    
    results = model.getResults();
    
    % getconnectionlevelcoupling strengthmetric
    % use w_indicators_mean (strongconnectionindicator posteriormean)
    w_indicators = results.w_indicators_mean;  % may be N x N x S countgroup
    
    % check dimension and reduce over subject dimension if neededmean
    if ndims(w_indicators) == 3
        % if 3D array (N x N x S), reduce over subject dimensionmean
        w_indicators = squeeze(mean(w_indicators, 3));  % getto N x N matrix
        fprintf('  for %d  subjectscoupling strengthmetricreducemean\n', size(results.w_indicators_mean, 3));
    end
    
    % identifywithin-networkandbetween-network connection
    N = config.n_regions;
    within_network_mask = false(N, N);
    between_network_mask = false(N, N);
    
    for i = 1:N
        for j = (i+1):N  % only upper triangle
            if network_assign(i) == network_assign(j)
                within_network_mask(i, j) = true;
            else
                between_network_mask(i, j) = true;
            end
        end
    end
    
    % extractwithin-networkandbetween-networkcoupling strength
    within_coupling = w_indicators(within_network_mask);
    between_coupling = w_indicators(between_network_mask);
    
    % computestatistic
    mean_within = mean(within_coupling);
    mean_between = mean(between_coupling);
    std_within = std(within_coupling);
    std_between = std(between_coupling);
    
    n_within = length(within_coupling);
    n_between = length(between_coupling);
    
    fprintf('  within-network connectioncount: %d\n', n_within);
    fprintf('  between-network connectioncount: %d\n', n_between);
    fprintf('\n');
    fprintf('  within-networkcoupling strength: mean = %.4f, std = %.4f\n', mean_within, std_within);
    fprintf('  between-networkcoupling strength: mean = %.4f, std = %.4f\n', mean_between, std_between);
    fprintf('  difference: %.4f\n', mean_within - mean_between);
    
    %% 4. statistical test
    fprintf('\n--------------------------------------\n');
    fprintf('step4: statistical test\n');
    fprintf('--------------------------------------\n');
    
    % ttest: within-network vs between-network
    [h, p_ttest, ci, stats] = ttest2(within_coupling, between_coupling);
    
    % Cohen's d effect size
    pooled_std = sqrt(((n_within-1)*var(within_coupling) + (n_between-1)*var(between_coupling)) / ...
                      (n_within + n_between - 2));
    cohens_d = (mean_within - mean_between) / pooled_std;
    
    % Wilcoxonrank-sum test (nonparametertest)
    p_ranksum = ranksum(within_coupling, between_coupling);
    
    fprintf('independent samplesttest:\n');
    fprintf('  tstatistic = %.3f\n', stats.tstat);
    fprintf('  degrees of freedom = %.0f\n', stats.df);
    fprintf('  pvalue = %.4e %s\n', p_ttest, TestUtils.significanceString(p_ttest));
    fprintf('  95%%confidence intervalbetween: [%.4f, %.4f]\n', ci(1), ci(2));
    fprintf('\n');
    fprintf('effect size:\n');
    fprintf('  Cohen''s d = %.3f %s\n', cohens_d, interpret_effect_size(cohens_d));
    fprintf('\n');
    fprintf('Wilcoxonrank-sum test (nonparameter):\n');
    fprintf('  pvalue = %.4e %s\n', p_ranksum, TestUtils.significanceString(p_ranksum));
    
    %% 5. partnetworkanalysis
    fprintf('\n--------------------------------------\n');
    fprintf('step5: per-network detailanalysis\n');
    fprintf('--------------------------------------\n');
    
    n_networks = config.n_networks;
    network_stats = struct();
    
    for net = 1:n_networks
        % currentwithin-networkconnection
        net_nodes = find(network_assign == net);
        net_mask = false(N, N);
        
        for i = 1:length(net_nodes)
            for j = (i+1):length(net_nodes)
                ni = net_nodes(i);
                nj = net_nodes(j);
                if ni < nj
                    net_mask(ni, nj) = true;
                else
                    net_mask(nj, ni) = true;
                end
            end
        end
        
        net_coupling = w_indicators(net_mask);
        
        network_stats(net).mean = mean(net_coupling);
        network_stats(net).std = std(net_coupling);
        network_stats(net).n_connections = length(net_coupling);
        
        fprintf('  network %d: mean = %.4f, std = %.4f, connectioncount = %d\n', ...
            net, network_stats(net).mean, network_stats(net).std, ...
            network_stats(net).n_connections);
    end
    
    %% 6. visualization result
    fprintf('\n--------------------------------------\n');
    fprintf('step6: generate visualization\n');
    fprintf('--------------------------------------\n');
    
    fig = figure('Position', [100, 100, 1400, 900]);
    
    % subplot1: coupling strengthmatrixheatmap
    subplot(2, 3, 1);
    imagesc(w_indicators);
    colorbar;
    title('estimatecoupling strengthmatrix (windicator, subjectmean)', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('brain region');
    ylabel('brain region');
    axis square;
    
    % subplot2: SCmatrix(reference)
    subplot(2, 3, 2);
    imagesc(SC);
    colorbar;
    title('structural connectivity matrix (SC)', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('brain region');
    ylabel('brain region');
    axis square;
    
    % subplot3: within-network vs between-networkdistributioncomparison (boxplot)
    subplot(2, 3, 3);
    boxplot_data = [within_coupling; between_coupling];
    boxplot_groups = [ones(n_within, 1); 2*ones(n_between, 1)];
    boxplot(boxplot_data, boxplot_groups, 'Labels', {'within-network', 'between-network'});
    ylabel('coupling strength (windicator)', 'FontSize', 11);
    title(sprintf('separation: d = %.3f, p = %.2e', cohens_d, p_ttest), ...
        'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    
    % subplot4: within-network vs between-networkdistributioncomparison (histogram)
    subplot(2, 3, 4);
    hold on;
    histogram(within_coupling, 30, 'FaceColor', [0.2, 0.6, 0.8], ...
        'FaceAlpha', 0.6, 'EdgeColor', 'none', 'Normalization', 'probability');
    histogram(between_coupling, 30, 'FaceColor', [0.8, 0.4, 0.2], ...
        'FaceAlpha', 0.6, 'EdgeColor', 'none', 'Normalization', 'probability');
    
    xline(mean_within, 'b--', 'LineWidth', 2.5, 'Label', 'within-networkmean');
    xline(mean_between, 'r--', 'LineWidth', 2.5, 'Label', 'between-networkmean');
    
    xlabel('coupling strength', 'FontSize', 11);
    ylabel('probability densitydegree', 'FontSize', 11);
    title('coupling strength distribution', 'FontSize', 12, 'FontWeight', 'bold');
    legend({'within-network', 'between-network'}, 'Location', 'best');
    grid on;
    hold off;
    
    % subplot5: within each networkcoupling strength
    subplot(2, 3, 5);
    network_means = [network_stats.mean];
    network_stds = [network_stats.std];
    
    bar(1:n_networks, network_means, 'FaceColor', [0.3, 0.7, 0.5]);
    hold on;
    errorbar(1:n_networks, network_means, network_stds, 'k.', 'LineWidth', 1.5);
    
    yline(mean_between, 'r--', 'LineWidth', 2, 'Label', 'between-networkmean');
    
    xlabel('networknumber', 'FontSize', 11);
    ylabel('mean coupling strength', 'FontSize', 11);
    title('within each networkcoupling strength', 'FontSize', 12, 'FontWeight', 'bold');
    xticks(1:n_networks);
    legend('Location', 'best');
    grid on;
    hold off;
    
    % subplot6: separationmetricsummary
    subplot(2, 3, 6);
    axis off;
    
    summary_text = {
        '\bfstatistical testresultsummary';
        '';
        sprintf('within-network connection: n = %d', n_within);
        sprintf('  mean = %.4f', mean_within);
        sprintf('  std = %.4f', std_within);
        '';
        sprintf('between-network connection: n = %d', n_between);
        sprintf('  mean = %.4f', mean_between);
        sprintf('  std = %.4f', std_between);
        '';
        sprintf('\\bfttest:');
        sprintf('  t(%.0f) = %.3f', stats.df, stats.tstat);
        sprintf('  p = %.2e %s', p_ttest, TestUtils.significanceString(p_ttest));
        '';
        sprintf('\\bfeffect size:');
        sprintf('  Cohen''s d = %.3f', cohens_d);
        sprintf('  %s', interpret_effect_size(cohens_d));
        '';
        sprintf('\\bfnonparametertest:');
        sprintf('  Wilcoxon p = %.2e', p_ranksum);
    };
    
    text(0.1, 0.9, summary_text, 'FontSize', 10, 'VerticalAlignment', 'top', ...
        'Interpreter', 'tex');
    
    sgtitle('test2: separation testresult (within-network vs between-network)', ...
        'FontSize', 16, 'FontWeight', 'bold');
    
    % ensure figure rendering complete
    drawnow;
    
    % save figure (headless-safe; .fig dropped - not used by the paper)
    if isfield(config, 'save_figures') && config.save_figures
        TestUtils.saveFigureSafe(fig, fullfile(config.save_dir, 'test2_separation.png'));
    end
    if ishandle(fig), close(fig); end
    
    %% 7. save results
    separation_results = struct();
    separation_results.G = G_fixed;
    separation_results.within_coupling = within_coupling;
    separation_results.between_coupling = between_coupling;
    separation_results.mean_within = mean_within;
    separation_results.mean_between = mean_between;
    separation_results.std_within = std_within;
    separation_results.std_between = std_between;
    separation_results.cohens_d = cohens_d;
    separation_results.p_ttest = p_ttest;
    separation_results.p_ranksum = p_ranksum;
    separation_results.tstat = stats.tstat;
    separation_results.network_stats = network_stats;
    separation_results.time_simulation = time_simulation;
    separation_results.time_mcmc = time_mcmc;
    
    save(fullfile(config.save_dir, 'test2_separation_results.mat'), 'separation_results');
    fprintf('  results saved to: %s/test2_separation_results.mat\n', config.save_dir);
    
    %% 8. determine whether test passes
    fprintf('\n========================================\n');
    fprintf('test result determination\n');
    fprintf('========================================\n');
    
    % criteria: 
    % 1. within-networkmeansignificantgreater thanbetween-networkmean (p < 0.05)
    % 2. effect sizelarge enough (Cohen's d > 0.5, best > 0.8)
    
    test_passed = false;
    
    if p_ttest < 0.05 && mean_within > mean_between
        if cohens_d > 0.8
            fprintf('✓ Test passed ()\n');
            fprintf('  modelsuccessfully identified network modular structure\n');
            fprintf('  within-networkcoupling strengthsignificantly higher thanbetween-network (p = %.2e)\n', p_ttest);
            fprintf('  effect sizelarge (d = %.3f), indicating very good separation\n', cohens_d);
            test_passed = true;
        elseif cohens_d > 0.5
            fprintf('✓ Test passed (good)\n');
            fprintf('  modelable to identify network modular structure\n');
            fprintf('  within-networkcoupling strengthsignificantly higher thanbetween-network (p = %.2e)\n', p_ttest);
            fprintf('  effect sizemedium (d = %.3f)\n', cohens_d);
            test_passed = true;
        else
            fprintf('⚠ Test partially passed\n');
            fprintf('  differencehasstatisticssignificant (p = %.2e)\n', p_ttest);
            fprintf('  buteffect sizesmaller (d = %.3f), separationsuboptimal\n', cohens_d);
        end
    else
        fprintf('✗ testfailed\n');
        if p_ttest >= 0.05
            fprintf('  within-networkbetween-group coupling difference notsignificant (p = %.3f)\n', p_ttest);
        end
        if mean_within <= mean_between
            fprintf('  within-networkcoupling strengthnot higher thanbetween-network\n');
            fprintf('  within-network: %.4f, between-network: %.4f\n', mean_within, mean_between);
        end
        fprintf('  modelfailed to identify network modular structure\n');
    end
    
    fprintf('========================================\n');
    
end

function effect_str = interpret_effect_size(d)
    %INTERPRET_EFFECT_SIZE explanationCohen's deffect size
    
    abs_d = abs(d);
    
    if abs_d < 0.2
        effect_str = '(negligible)';
    elseif abs_d < 0.5
        effect_str = '(smalleffect)';
    elseif abs_d < 0.8
        effect_str = '(mediumeffect)';
    else
        effect_str = '(largeeffect)';
    end
end