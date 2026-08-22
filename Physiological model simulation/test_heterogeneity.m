function test_heterogeneity(SC, network_assign, config)
    %TEST_HETEROGENEITY heterogeneity test
    %   verify the model can identify and quantify inter-subjectdifference
    %   generatetwo groups with different coupling strengthsubject, testmodelcan distinguish
    %
    % input:
    %   SC - structural connectivity matrix (N x N)
    %   network_assign - network labels (N x 1)
    %   config - config struct with simulation and MCMC parameters
    
    fprintf('========================================\n');
    fprintf('heterogeneity test: inter-subjectdifferenceidentify\n');
    fprintf('========================================\n\n');
    
    %% parameter settings
    G_weak = 0.5;    % weak coupling groupGvalue
    G_strong = 1.2;  % strong coupling groupGvalue
    
    % subjects per group (half of total)
    n_subjects_per_group = floor(config.n_subjects / 2);
    n_total = n_subjects_per_group * 2;
    
    fprintf('test config:\n');
    fprintf('  weak coupling group: %d  subjects, G = %.2f\n', n_subjects_per_group, G_weak);
    fprintf('  strong coupling group: %d  subjects, G = %.2f\n', n_subjects_per_group, G_strong);
    fprintf('  totalnumber of subjects: %d\n', n_total);
    fprintf('  number of regions: %d\n\n', config.n_regions);
    
    %% step1: generatetwo groups with different coupling strengthBOLDdata
    fprintf('step1: generateheterogeneitydata\n');
    fprintf('----------------------------------------\n');
    
    % first group: weakcoupling
    fprintf('  generateweak coupling group (G=%.2f)...\n', G_weak);
    tic;
    [z_weak, x_weak, fc_weak] = TestUtils.generateMultiSubjectBOLD(...
        SC, G_weak, n_subjects_per_group, config);
    time_weak = toc;
    fprintf('  done, elapsed %.1f s\n', time_weak);
    
    % second group: strongcoupling
    fprintf('  generatestrong coupling group (G=%.2f)...\n', G_strong);
    tic;
    [z_strong, x_strong, fc_strong] = TestUtils.generateMultiSubjectBOLD(...
        SC, G_strong, n_subjects_per_group, config);
    time_strong = toc;
    fprintf('  done, elapsed %.1f s\n', time_strong);
    
    % mergedata
    z_data = cat(1, z_weak, z_strong);  % [n_total x N x N]
    x_data = cat(1, x_weak, x_strong);  % [n_total x N x N]
    fc_empirical = cat(1, fc_weak, fc_strong);  % [n_total x N x N]
    
    % truegroup labels (unknown to model)
    true_labels = [ones(n_subjects_per_group, 1); 2*ones(n_subjects_per_group, 1)];
    
    % data cleaning
    z_data = max(min(z_data, 5), -5);
    z_data(~isfinite(z_data)) = 0;
    x_data(~isfinite(x_data)) = 0;
    
    % data quality check
    fc_mean_weak = squeeze(mean(fc_weak, 1));
    fc_mean_strong = squeeze(mean(fc_strong, 1));
    sc_fc_corr_weak = TestUtils.computeSCFCCorrelation(SC, fc_mean_weak);
    sc_fc_corr_strong = TestUtils.computeSCFCCorrelation(SC, fc_mean_strong);
    
    fprintf('  dataquality:\n');
    fprintf('    weak coupling group SC-FCcorrelation: %.3f\n', sc_fc_corr_weak);
    fprintf('    strong coupling group SC-FCcorrelation: %.3f\n', sc_fc_corr_strong);
    
    %% step2: fit hierarchicalspike-and-slabmodel
    fprintf('\nstep2: fit model(do not reveal grouping)\n');
    fprintf('----------------------------------------\n');
    
    tic;
    model = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assign);
    model.fit('n_iterations', config.n_iterations, ...
              'burn_in', config.burn_in, ...
              'thin', config.thin, ...
              'verbose', false);
    time_mcmc = toc;
    fprintf('  done, elapsed %.1f s\n', time_mcmc);
    
    %% step3: extractsubjectlevel coupling strength estimate
    fprintf('\nstep3: extractsubjectlevel estimate\n');
    fprintf('----------------------------------------\n');
    
    results = model.getResults();
    
    % extractper-subject regioncoupling strength [N x S]
    coupling_matrix = results.region_coupling_strength.coupling_strength;
    
    % transpose to [S x N] for later useanalysis
    subject_coupling = coupling_matrix';  % [n_total x N]
    
    fprintf('  extractgot %d subject coupling estimates\n', n_total);
    fprintf('  each subject has %d region estimatesvalue\n', config.n_regions);
    
    %% step4: analysisbetween-group difference
    fprintf('\nstep4: between-group difference analysis\n');
    fprintf('========================================\n');
    
    %% 4.0 degenerate-subject diagnostic
    % corr() returns NaN for any subject whose coupling vector has zero variance
    % across regions (the model placed that subject flat at the floor or ceiling).
    % Those subjects are a substantive finding, not a glitch, so count and report
    % them explicitly rather than letting a NaN propagate into the summary means.
    subject_sd = std(subject_coupling, 0, 2);
    degenerate_mask = ~isfinite(subject_sd) | (subject_sd < 1e-10);
    n_degenerate = sum(degenerate_mask);
    if n_degenerate > 0
        fprintf('\n  NOTE: %d/%d subjects have zero-variance coupling profiles\n', ...
            n_degenerate, numel(subject_sd));
        fprintf('        (subject indices: %s)\n', mat2str(find(degenerate_mask)'));
        fprintf('        correlations involving these subjects are undefined and are\n');
        fprintf('        excluded from the mean correlations reported below.\n');
    end
    
    %% 4.1 within-groupcorrelationanalysis
    fprintf('\n(1) within-groupconsistencyanalysis:\n');
    fprintf('----------------------------------------\n');
    
    % weak coupling groupwithincorrelation
    group1_coupling = subject_coupling(1:n_subjects_per_group, :);
    corr_within_weak = zeros(n_subjects_per_group);
    for i = 1:n_subjects_per_group
        for j = 1:n_subjects_per_group
            if i ~= j
                corr_within_weak(i,j) = corr(group1_coupling(i,:)', group1_coupling(j,:)');
            end
        end
    end
    offdiag = ~logical(eye(n_subjects_per_group));
    valid_corr_weak = corr_within_weak(offdiag & isfinite(corr_within_weak));
    if isempty(valid_corr_weak)
        mean_corr_weak = 0;
        warning('weak coupling grouphas no validcorrelationdata');
    else
        mean_corr_weak = mean(valid_corr_weak);
    end
    
    % strong coupling groupwithincorrelation
    group2_coupling = subject_coupling(n_subjects_per_group+1:end, :);
    corr_within_strong = zeros(n_subjects_per_group);
    for i = 1:n_subjects_per_group
        for j = 1:n_subjects_per_group
            if i ~= j
                corr_within_strong(i,j) = corr(group2_coupling(i,:)', group2_coupling(j,:)');
            end
        end
    end
    valid_corr_strong = corr_within_strong(offdiag & isfinite(corr_within_strong));
    if isempty(valid_corr_strong)
        mean_corr_strong = 0;
        warning('strong coupling grouphas no validcorrelationdata');
    else
        mean_corr_strong = mean(valid_corr_strong);
    end
    
    fprintf('  weak coupling groupwithinmeancorrelation: %.4f\n', mean_corr_weak);
    fprintf('  strong coupling groupwithinmeancorrelation: %.4f\n', mean_corr_strong);
    fprintf('  overallwithin-groupcorrelation: %.4f\n', mean([mean_corr_weak, mean_corr_strong]));
    
    %% 4.2 between-groupcorrelationanalysis
    fprintf('\n(2) between-group difference analysis:\n');
    fprintf('----------------------------------------\n');
    
    % between-groupcorrelation
    corr_between = zeros(n_subjects_per_group, n_subjects_per_group);
    for i = 1:n_subjects_per_group
        for j = 1:n_subjects_per_group
            corr_between(i,j) = corr(group1_coupling(i,:)', group2_coupling(j,:)');
        end
    end
    % NaN-aware, matching the within-group blocks above. Without this a single
    % zero-variance subject makes mean_corr_between NaN, and pass_between_separation
    % then compares against NaN and fails automatically.
    valid_corr_between = corr_between(isfinite(corr_between));
    n_between_total = numel(corr_between);
    n_between_dropped = n_between_total - numel(valid_corr_between);
    if isempty(valid_corr_between)
        mean_corr_between = NaN;
        warning('test_heterogeneity:noValidBetween', ...
            'no valid between-group correlations; separation criterion is undefined');
    else
        mean_corr_between = mean(valid_corr_between);
    end
    
    fprintf('  between-groupmeancorrelation: %.4f\n', mean_corr_between);
    if n_between_dropped > 0
        fprintf('    (%d/%d subject pairs undefined and excluded)\n', ...
            n_between_dropped, n_between_total);
    end
    fprintf('  within/between groupcorrelationdifference: %.4f\n', ...
        mean([mean_corr_weak, mean_corr_strong]) - mean_corr_between);
    
    %% 4.3 mean difference test
    fprintf('\n(3) mean difference test:\n');
    fprintf('----------------------------------------\n');
    
    % compute mean coupling strength per subject
    mean_coupling_per_subject = mean(subject_coupling, 2);
    
    mean_group1 = mean(mean_coupling_per_subject(1:n_subjects_per_group));
    mean_group2 = mean(mean_coupling_per_subject(n_subjects_per_group+1:end));
    
    % ttest
    [h, p_ttest, ci, stats] = ttest2(...
        mean_coupling_per_subject(1:n_subjects_per_group), ...
        mean_coupling_per_subject(n_subjects_per_group+1:end));
    
    % Cohen's d
    pooled_std = sqrt((var(mean_coupling_per_subject(1:n_subjects_per_group)) + ...
                       var(mean_coupling_per_subject(n_subjects_per_group+1:end))) / 2);
    cohens_d = (mean_group2 - mean_group1) / pooled_std;
    
    fprintf('  weak coupling groupmean: %.4f\n', mean_group1);
    fprintf('  strong coupling groupmean: %.4f\n', mean_group2);
    fprintf('  difference: %.4f\n', mean_group2 - mean_group1);
    fprintf('  ttest: t(%.0f) = %.3f, p = %.4f %s\n', ...
        stats.df, stats.tstat, p_ttest, TestUtils.significanceString(p_ttest));
    fprintf('  Cohen''s d = %.3f\n', cohens_d);
    
    %% 4.4 clusteringanalysis
    fprintf('\n(4) clusteringverify:\n');
    fprintf('----------------------------------------\n');
    
    % usek-meansclustering
    [cluster_labels, ~] = kmeans(subject_coupling, 2, 'Replicates', 10);
    
    % computeclusteringaccuracy (accounting for possible label flip)
    accuracy1 = sum(cluster_labels == true_labels) / n_total;
    accuracy2 = sum(cluster_labels == 3 - true_labels) / n_total;  % labelflip case
    clustering_accuracy = max(accuracy1, accuracy2);
    
    % adjusted Rand index
    ari = TestUtils.adjustedRandIndex(cluster_labels, true_labels);
    
    fprintf('  clusteringaccuracy: %.1f%%\n', clustering_accuracy * 100);
    fprintf('  adjusted Rand index(ARI): %.4f\n', ari);
    
    %% step5: test pass determination
    fprintf('\n========================================\n');
    fprintf('step5: test result determination\n');
    fprintf('========================================\n\n');
    
    % criteria
    pass_within_consistency = mean([mean_corr_weak, mean_corr_strong]) > 0.70;
    pass_between_separation = isfinite(mean_corr_between) && ...
        (mean_corr_between < mean([mean_corr_weak, mean_corr_strong]) - 0.10);
    pass_mean_difference = (p_ttest < 0.05 && abs(cohens_d) > 0.5);
    pass_clustering = clustering_accuracy > 0.75;
    pass_convergence = results.convergence_diagnostics.sigma_weak2_ess > 100;
    
    fprintf('criteria:\n');
    fprintf('----------------------------------------\n');
    
    if pass_within_consistency
        fprintf('Within-group consistency good (meancorrelation = %.3f > 0.70)\n', ...
            mean([mean_corr_weak, mean_corr_strong]));
    else
        fprintf('Within-group consistency insufficient (meancorrelation = %.3f)\n', ...
            mean([mean_corr_weak, mean_corr_strong]));
    end
    
    if pass_between_separation
        fprintf('Between-group separable (between-group correlation significantly lower than withinwithin)\n');
    elseif ~isfinite(mean_corr_between)
        fprintf('Between-group separability UNDEFINED (no valid subject pairs)\n');
    else
        fprintf('Between-group separability insufficient\n');
    end
    
    if pass_mean_difference
        fprintf('Mean difference significant (d=%.3f, p<0.05)\n', cohens_d);
    else
        fprintf('Mean difference not significant or effect size too small\n');
    end
    
    if pass_clustering
        fprintf('Clustering accuracy high (%.1f%% > 75%%)\n', clustering_accuracy * 100);
    else
        fprintf('Clustering accuracy low (%.1f%%)\n', clustering_accuracy * 100);
    end
    
    if pass_convergence
        fprintf('Model converged well (ESS = %.0f > 100)\n', ...
            results.convergence_diagnostics.sigma_weak2_ess);
    else
        fprintf('Model convergence insufficient (ESS = %.0f)\n', ...
            results.convergence_diagnostics.sigma_weak2_ess);
    end
    
    n_passed = sum([pass_within_consistency, pass_between_separation, ...
                    pass_mean_difference, pass_clustering, pass_convergence]);
    
    fprintf('\noverall conclusion:\n');
    fprintf('========================================\n');
    
    if n_passed >= 4
        fprintf('Heterogeneity test passed (%d/5  items)\n\n', n_passed);
        fprintf('modelsuccessfully identified inter-subject heterogeneity.\n');
        fprintf('estimated coupling strength effectively distinguishes subject groups with different coupling levels.\n');
    elseif n_passed >= 3
        fprintf('Heterogeneity test partially passed (%d/5  items)\n\n', n_passed);
        fprintf('modelpartially able to identifyinter-subject heterogeneity, \n');
        fprintf('but some metrics underperform.\n');
    else
        fprintf('✗ heterogeneity testfailed (%d/5  items)\n\n', n_passed);
        fprintf('modelfailed to identify inter-subject heterogeneity.\n');
        fprintf('may indicate over-shrinkage or hierarchical design issues.\n');
    end
    
    fprintf('========================================\n');
    
    %% step6: visualize
    fprintf('\nstep6: generate visualization\n');
    fprintf('----------------------------------------\n');
    
    fig = figure('Position', [50, 50, 1600, 1000]);
    
    % subplot1: inter-subject similarity matrix
    subplot(2, 3, 1);
    subject_corr_matrix = corr(subject_coupling');
    imagesc(subject_corr_matrix);
    colorbar;
    hold on;
    plot([n_subjects_per_group+0.5, n_subjects_per_group+0.5], [0.5, n_total+0.5], ...
        'r--', 'LineWidth', 2);
    plot([0.5, n_total+0.5], [n_subjects_per_group+0.5, n_subjects_per_group+0.5], ...
        'r--', 'LineWidth', 2);
    title('inter-subject similarity matrix', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('subject');
    ylabel('subject');
    axis square;
    
    % subplot2: within/between correlation comparison
    subplot(2, 3, 2);
    bar_data = [mean_corr_weak, mean_corr_strong, mean_corr_between];
    bar(bar_data, 'FaceColor', [0.3, 0.6, 0.8]);
    xticklabels({'weak coupling groupwithin', 'strong coupling groupwithin', 'between-group'});
    ylabel('meancorrelation coefficient', 'FontSize', 11);
    title('within/between correlation comparison', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    ylim([0, 1]);
    
    % subplot3: mean coupling strengthdistribution
    subplot(2, 3, 3);
    hold on;
    histogram(mean_coupling_per_subject(1:n_subjects_per_group), 15, ...
        'FaceColor', [0.2, 0.6, 0.8], 'FaceAlpha', 0.6, 'EdgeColor', 'none');
    histogram(mean_coupling_per_subject(n_subjects_per_group+1:end), 15, ...
        'FaceColor', [0.8, 0.4, 0.2], 'FaceAlpha', 0.6, 'EdgeColor', 'none');
    xline(mean_group1, 'b--', 'LineWidth', 2.5);
    xline(mean_group2, 'r--', 'LineWidth', 2.5);
    xlabel('mean coupling strength', 'FontSize', 11);
    ylabel('number of subjects', 'FontSize', 11);
    title(sprintf('coupling strength distribution (d=%.3f)', cohens_d), ...
        'FontSize', 12, 'FontWeight', 'bold');
    legend({'weak coupling group', 'strong coupling group'}, 'Location', 'best');
    grid on;
    
    % subplot4: clustering result
    subplot(2, 3, 4);
    % PCAreduce to 2Drowvisualize
    [coeff, score] = pca(subject_coupling);
    scatter(score(1:n_subjects_per_group, 1), score(1:n_subjects_per_group, 2), ...
        100, 'o', 'filled', 'MarkerFaceColor', [0.2, 0.6, 0.8]);
    hold on;
    scatter(score(n_subjects_per_group+1:end, 1), score(n_subjects_per_group+1:end, 2), ...
        100, 's', 'filled', 'MarkerFaceColor', [0.8, 0.4, 0.2]);
    xlabel('PC1', 'FontSize', 11);
    ylabel('PC2', 'FontSize', 11);
    title(sprintf('PCAvisualize (clusteringaccuracy=%.1f%%)', clustering_accuracy*100), ...
        'FontSize', 12, 'FontWeight', 'bold');
    legend({'trueweak coupling group', 'truestrong coupling group'}, 'Location', 'best');
    grid on;
    
    % subplot5: boxplot comparison
    subplot(2, 3, 5);
    boxplot_data = [mean_coupling_per_subject(1:n_subjects_per_group); ...
                    mean_coupling_per_subject(n_subjects_per_group+1:end)];
    boxplot_groups = [ones(n_subjects_per_group, 1); 2*ones(n_subjects_per_group, 1)];
    boxplot(boxplot_data, boxplot_groups, 'Labels', {'weak coupling group', 'strong coupling group'});
    ylabel('mean coupling strength', 'FontSize', 11);
    title(sprintf('between-group difference (p=%.4f)', p_ttest), ...
        'FontSize', 12, 'FontWeight', 'bold');
    grid on;
    
    % subplot6: statistical summary
    subplot(2, 3, 6);
    axis off;
    
    summary_text = {
        '\bfheterogeneity testsummary';
        '';
        sprintf('\\bfdataconfig:');
        sprintf('  weak coupling group: n=%d, G=%.2f', n_subjects_per_group, G_weak);
        sprintf('  strong coupling group: n=%d, G=%.2f', n_subjects_per_group, G_strong);
        '';
        '\bfwithin-groupconsistency:';
        sprintf('  weak coupling group: r=%.3f', mean_corr_weak);
        sprintf('  strong coupling group: r=%.3f', mean_corr_strong);
        '';
        '\bfbetween-group difference:';
        sprintf('  between-groupcorrelation: r=%.3f', mean_corr_between);
        sprintf('  ttest: p=%.4f', p_ttest);
        sprintf('  Cohen''s d: %.3f', cohens_d);
        '';
        '\bfclustering result:';
        sprintf('  accuracy: %.1f%%', clustering_accuracy*100);
        sprintf('  ARI: %.3f', ari);
        '';
        sprintf('\\bfpass criteria: %d/5', n_passed);
    };
    
    text(0.1, 0.9, summary_text, 'FontSize', 10, ...
        'VerticalAlignment', 'top', 'Interpreter', 'tex');
    
    sgtitle('test4: heterogeneity testresult', 'FontSize', 16, 'FontWeight', 'bold');
    
    % save figure - ensure directory exists first
    if ~exist(config.save_dir, 'dir')
        mkdir(config.save_dir);
        fprintf('  create save directory: %s\n', config.save_dir);
    end
    
    % save figure (headless-safe; .fig dropped - not used by the paper)
    if isfield(config, 'save_figures') && config.save_figures
        TestUtils.saveFigureSafe(fig, fullfile(config.save_dir, 'test4_heterogeneity.png'));
    end
    if ishandle(fig), close(fig); end
    
    %% step7: save results
    heterogeneity_results = struct();
    heterogeneity_results.G_weak = G_weak;
    heterogeneity_results.G_strong = G_strong;
    heterogeneity_results.subject_coupling = subject_coupling;
    heterogeneity_results.true_labels = true_labels;
    heterogeneity_results.cluster_labels = cluster_labels;
    heterogeneity_results.mean_corr_weak = mean_corr_weak;
    heterogeneity_results.mean_corr_strong = mean_corr_strong;
    heterogeneity_results.mean_corr_between = mean_corr_between;
    heterogeneity_results.n_degenerate_subjects = n_degenerate;
    heterogeneity_results.degenerate_mask = degenerate_mask;
    heterogeneity_results.n_between_pairs_dropped = n_between_dropped;
    heterogeneity_results.cohens_d = cohens_d;
    heterogeneity_results.p_ttest = p_ttest;
    heterogeneity_results.clustering_accuracy = clustering_accuracy;
    heterogeneity_results.ari = ari;
    heterogeneity_results.test_passed = (n_passed >= 4);
    heterogeneity_results.n_criteria_passed = n_passed;
    
    % ensure save directory exists
    if ~exist(config.save_dir, 'dir')
        mkdir(config.save_dir);
    end
    
    try
        save(fullfile(config.save_dir, 'test4_heterogeneity_results.mat'), ...
            'heterogeneity_results');
        fprintf('  resultsaveto: %s\n', config.save_dir);
    catch ME
        warning(ME.identifier, 'save resultserror while writing file: %s', ME.message);
        save('test4_heterogeneity_results.mat', 'heterogeneity_results');
        fprintf('  resultsavetocurrent directory\n');
    end
    
    fprintf('\nheterogeneity testdone\n');
    fprintf('========================================\n');
end