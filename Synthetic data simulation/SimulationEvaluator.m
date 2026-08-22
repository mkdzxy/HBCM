classdef SimulationEvaluator
    % Simulation Evaluator - Evaluate performance of subject-specific strong coupling identification methods
    
    methods (Static)
        function results = runSingleSimulation(z_data, x_data, w_true, network_assign, method_name)
            % Run simulation for a single method
            % Input:
            %   z_data: [S x N x N] Functional connectivity
            %   x_data: [S x N x N] Structural connectivity
            %   w_true: [N x N x S] True subject-specific strong coupling indicators
            %   network_assign: [N x 1] Network assignment
            %   method_name: Method name
            % Output:
            %   results: Structure containing prediction results and performance metrics
            
            fprintf('  Running method: %s...\n', method_name);
            tic;
            
            try
                switch method_name
                    case 'Proposed'
                        results = SimulationEvaluator.runHierarchicalSpikeSlab(...
                            z_data, x_data, network_assign);
                        
                    case 'Method1_HierarchicalLinear'
                        results = SimulationEvaluator.runCompetingMethod(...
                            z_data, x_data, network_assign, 'hierarchicalLinearModel');
                        
                    case 'Method2_EmpiricalBayes'
                        results = SimulationEvaluator.runCompetingMethod(...
                            z_data, x_data, network_assign, 'empiricalBayesShrinkage');
                        
                    case 'Method3_NetworkPermutation'
                        results = SimulationEvaluator.runCompetingMethod(...
                            z_data, x_data, network_assign, 'networkStratifiedPermutation');
                        
                    case 'Method4_Communicability'
                        results = SimulationEvaluator.runCompetingMethod(...
                            z_data, x_data, network_assign, 'networkCommunicability');
                        
                    otherwise
                        error('Unknown method: %s', method_name);
                end
                
                results.computation_time = toc;
                results.method_name = method_name;
                results.success = true;
                
                % Evaluate performance
                results.metrics = SimulationEvaluator.evaluateMethod(...
                    results.w_pred, w_true, results.probs);
                
                fprintf('    Completed! Time: %.2f sec\n', results.computation_time);
                
            catch ME
                warning('Method %s failed: %s', method_name, ME.message);
                [~, N, ~] = size(z_data);
                [S, ~, ~] = size(w_true);
                results = struct();
                results.w_pred = zeros(N, N, S);
                results.probs = zeros(N, N, S);
                results.method_name = method_name;
                results.success = false;
                results.error_message = ME.message;
                results.computation_time = toc;
                results.metrics = [];
            end
        end
        
        function results = runHierarchicalSpikeSlab(z_data, x_data, network_assign)
            % Run HierarchicalSpikeSlab_MCMC_fixed method with default hyperparameters
            
            % Create model (uses default hyperparameters from HierarchicalSpikeSlab_MCMC_fixed.m)
            model = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assign);
            
            % Note: Using model's default hyperparameters:
            % m_0=0.0, s_0=2.0, a_gamma=2.0, b_gamma=1.0
            % a_eta=5.0, b_eta=1.0, a_zeta=5.0, b_zeta=1.0
            % a_sigma_alpha=10.0, b_sigma_alpha=0.2
            % a_s=1, b_s=1, a_w=1, b_w=1
            % a_f=1, b_f=1, a_ell=1.5, b_ell=2.0
            fprintf('    Using default hyperparameters from HierarchicalSpikeSlab_MCMC_fixed\n');
            
            % Run MCMC with reduced iterations for speed
            model.fit('n_iterations', 4000, ...
                      'burn_in', 2000, ...
                      'thin', 2, ...
                      'verbose', true);
            
            % Get results
            model_results = model.getResults();
            
            % Use FIXED threshold to avoid data leakage
            w_probs = model_results.connection_reliability;
            
            % Fixed threshold at 0.5 (standard for binary classification)
            % This is the theoretically neutral point for posterior probabilities
            fixed_threshold = 0.5;
            
            fprintf('    Using fixed threshold: %.3f\n', fixed_threshold);
            
            % Extract subject-specific predictions with fixed threshold
            results = struct();
            results.w_pred = double(w_probs > fixed_threshold);
            results.probs = w_probs;
            results.full_results = model_results;
            results.threshold_used = fixed_threshold;
        end
        
        function results = runCompetingMethod(z_data, x_data, network_assign, method_func)
            % Run methods from CompetingMethods class
            
            switch method_func
                case 'hierarchicalLinearModel'
                    [w_pred, probs, ~] = CompetingMethods.hierarchicalLinearModel(...
                        z_data, x_data, network_assign);
                    
                case 'empiricalBayesShrinkage'
                    [w_pred, probs, ~] = CompetingMethods.empiricalBayesShrinkage(...
                        z_data, x_data);
                    
                case 'networkStratifiedPermutation'
                    [w_pred, probs, ~] = CompetingMethods.networkStratifiedPermutation(...
                        z_data, x_data, network_assign);
                    
                case 'networkCommunicability'
                    [w_pred, probs, ~] = CompetingMethods.networkCommunicability(...
                        z_data, x_data);
            end
            
            results = struct();
            results.w_pred = w_pred;
            results.probs = probs;
        end
        
        function metrics = evaluateMethod(w_pred, w_true, probs)
            % Evaluate method performance - subject-specific version
            % Input:
            %   w_pred: [N x N x S] Predicted strong coupling indicators
            %   w_true: [N x N x S] True strong coupling indicators
            %   probs: [N x N x S] Prediction probabilities/scores (optional)
            % Output:
            %   metrics: Performance metrics structure
            
            % Handle optional probs argument
            if nargin < 3
                probs = [];
            end
            
            [N, ~, S] = size(w_pred);
            
            % Extract upper triangular part (for each subject)
            mask = triu(true(N), 1);
            n_connections = sum(mask(:));
            
            % Flatten to vector
            pred_vec = zeros(n_connections * S, 1);
            true_vec = zeros(n_connections * S, 1);
            prob_vec = zeros(n_connections * S, 1);  % Add probability vector
            
            idx = 1;
            for s = 1:S
                pred_s = w_pred(:, :, s);
                true_s = w_true(:, :, s);
                
                pred_vec(idx:idx+n_connections-1) = pred_s(mask);
                true_vec(idx:idx+n_connections-1) = true_s(mask);
                
                % Extract probabilities if provided
                if ~isempty(probs)
                    prob_s = probs(:, :, s);
                    prob_vec(idx:idx+n_connections-1) = prob_s(mask);
                end
                
                idx = idx + n_connections;
            end
            
            % Calculate confusion matrix elements
            tp = sum(true_vec & pred_vec);
            fp = sum(~true_vec & pred_vec);
            tn = sum(~true_vec & ~pred_vec);
            fn = sum(true_vec & ~pred_vec);
            
            % Basic classification metrics
            metrics = struct();
            metrics.accuracy = (tp + tn) / (tp + tn + fp + fn);
            
            % TPR = Sensitivity = Recall
            metrics.sensitivity = tp / (tp + fn + eps);
            metrics.tpr = metrics.sensitivity;
            
            % TNR = Specificity
            metrics.specificity = tn / (tn + fp + eps);
            metrics.tnr = metrics.specificity;
            
            % Precision = PPV
            metrics.precision = tp / (tp + fp + eps);
            metrics.ppv = metrics.precision;
            
            % FDR = False Discovery Rate = 1 - Precision
            metrics.fdr = fp / (tp + fp + eps);
            
            % FPR = False Positive Rate = 1 - Specificity
            metrics.fpr = fp / (fp + tn + eps);
            
            % FNR = False Negative Rate = 1 - Sensitivity
            metrics.fnr = fn / (tp + fn + eps);
            
            % F1 Score
            metrics.f1_score = 2 * tp / (2*tp + fp + fn + eps);
            
            % Balanced Accuracy
            metrics.balanced_accuracy = (metrics.sensitivity + metrics.specificity) / 2;
            
            % Matthews correlation coefficient
            denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
            if denominator > 0
                metrics.mcc = (tp * tn - fp * fn) / denominator;
            else
                metrics.mcc = 0;
            end
            
            % AUC (using probability values if available, otherwise binary predictions)
            try
                if ~isempty(probs) && any(prob_vec > 0)
                    % Use probability scores for AUC calculation (CORRECT)
                    [~, ~, ~, auc] = perfcurve(true_vec, prob_vec, 1);
                else
                    % Fallback to binary predictions (will be less meaningful)
                    [~, ~, ~, auc] = perfcurve(true_vec, pred_vec, 1);
                end
                metrics.auc = auc;
            catch
                metrics.auc = NaN;
            end
            
            % Confusion matrix
            metrics.tp = tp;
            metrics.fp = fp;
            metrics.tn = tn;
            metrics.fn = fn;
            
            % Subject-level statistics
            metrics.subject_stats = SimulationEvaluator.computeSubjectLevelStats(...
                w_pred, w_true);
        end
        
        function subj_stats = computeSubjectLevelStats(w_pred, w_true)
            % Calculate subject-level statistics
            
            [N, ~, S] = size(w_pred);
            mask = triu(true(N), 1);
            n_conn = sum(mask(:));
            
            % Accuracy per subject
            accuracy_per_subject = zeros(S, 1);
            f1_per_subject = zeros(S, 1);
            
            for s = 1:S
                pred_s = w_pred(:, :, s);
                true_s = w_true(:, :, s);
                
                pred_vec = pred_s(mask);
                true_vec = true_s(mask);
                
                tp = sum(true_vec & pred_vec);
                fp = sum(~true_vec & pred_vec);
                tn = sum(~true_vec & ~pred_vec);
                fn = sum(true_vec & ~pred_vec);
                
                accuracy_per_subject(s) = (tp + tn) / n_conn;
                
                if (tp + fp + fn) > 0
                    f1_per_subject(s) = 2 * tp / (2*tp + fp + fn);
                else
                    f1_per_subject(s) = 0;
                end
            end
            
            subj_stats = struct();
            subj_stats.accuracy_mean = mean(accuracy_per_subject);
            subj_stats.accuracy_std = std(accuracy_per_subject);
            subj_stats.accuracy_range = [min(accuracy_per_subject), max(accuracy_per_subject)];
            
            subj_stats.f1_mean = mean(f1_per_subject);
            subj_stats.f1_std = std(f1_per_subject);
            subj_stats.f1_range = [min(f1_per_subject), max(f1_per_subject)];
            
            % Inter-subject correlation (true vs predicted strong connection proportion)
            true_props = squeeze(sum(sum(w_true, 1), 2)) / (2 * n_conn);
            pred_props = squeeze(sum(sum(w_pred, 1), 2)) / (2 * n_conn);
            
            if std(true_props) > 1e-6 && std(pred_props) > 1e-6
                subj_stats.proportion_corr = corr(true_props, pred_props);
            else
                subj_stats.proportion_corr = NaN;
            end
        end
        
        function comparison = compareAllMethods(z_data, x_data, w_true, network_assign, methods_to_run)
            % Compare performance of all methods
            % Input:
            %   z_data: [S x N x N] Functional connectivity
            %   x_data: [S x N x N] Structural connectivity
            %   w_true: [N x N x S] True indicators
            %   network_assign: [N x 1] Network assignment
            %   methods_to_run: List of method names to run
            % Output:
            %   comparison: Structure containing results for all methods
            
            n_methods = length(methods_to_run);
            comparison = struct();
            comparison.methods = methods_to_run;
            comparison.results = cell(n_methods, 1);
            
            fprintf('\nRunning %d methods for comparison...\n', n_methods);
            
            for i = 1:n_methods
                method_name = methods_to_run{i};
                comparison.results{i} = SimulationEvaluator.runSingleSimulation(...
                    z_data, x_data, w_true, network_assign, method_name);
            end
            
            % Summarize performance metrics
            comparison.summary = SimulationEvaluator.summarizeComparison(comparison.results);
            
            fprintf('\nMethod comparison completed!\n');
        end
        
        function summary = summarizeComparison(results)
            % Summarize comparison results
            
            n_methods = length(results);
            
            % Extract key metrics
            method_names = cell(n_methods, 1);
            auc_vals = zeros(n_methods, 1);
            f1_vals = zeros(n_methods, 1);
            sensitivity_vals = zeros(n_methods, 1);
            specificity_vals = zeros(n_methods, 1);
            precision_vals = zeros(n_methods, 1);
            fdr_vals = zeros(n_methods, 1);
            accuracy_vals = zeros(n_methods, 1);
            time_vals = zeros(n_methods, 1);
            
            for i = 1:n_methods
                method_names{i} = results{i}.method_name;
                time_vals(i) = results{i}.computation_time;
                
                if results{i}.success && ~isempty(results{i}.metrics)
                    m = results{i}.metrics;
                    auc_vals(i) = m.auc;
                    f1_vals(i) = m.f1_score;
                    sensitivity_vals(i) = m.sensitivity;
                    specificity_vals(i) = m.specificity;
                    precision_vals(i) = m.precision;
                    fdr_vals(i) = m.fdr;
                    accuracy_vals(i) = m.accuracy;
                else
                    auc_vals(i) = NaN;
                    f1_vals(i) = NaN;
                    sensitivity_vals(i) = NaN;
                    specificity_vals(i) = NaN;
                    precision_vals(i) = NaN;
                    fdr_vals(i) = NaN;
                    accuracy_vals(i) = NaN;
                end
            end
            
            % Create summary table
            summary = table(method_names, auc_vals, f1_vals, sensitivity_vals, ...
                specificity_vals, precision_vals, fdr_vals, accuracy_vals, time_vals, ...
                'VariableNames', {'Method', 'AUC', 'F1', 'Sensitivity', ...
                'Specificity', 'Precision', 'FDR', 'Accuracy', 'Time_sec'});
            
            % Display results
            fprintf('\n▸ Current Configuration Performance Summary:\n');
            disp(summary);
            
            % Display additional insights
            fprintf('\n▸ Key Observations:\n');
            
            % Find best methods for different metrics
            [~, best_auc_idx] = max(auc_vals);
            [~, best_f1_idx] = max(f1_vals);
            [~, lowest_fdr_idx] = min(fdr_vals);
            
            fprintf('  • Best AUC: %s (%.3f)\n', method_names{best_auc_idx}, auc_vals(best_auc_idx));
            fprintf('  • Best F1: %s (%.3f)\n', method_names{best_f1_idx}, f1_vals(best_f1_idx));
            fprintf('  • Lowest FDR: %s (%.3f)\n', method_names{lowest_fdr_idx}, fdr_vals(lowest_fdr_idx));
            
            % Check if any method has acceptable FDR
            acceptable_fdr = fdr_vals < 0.1;
            if any(acceptable_fdr)
                fprintf('  • Methods with FDR < 0.10: ');
                acceptable_methods = method_names(acceptable_fdr);
                for j = 1:length(acceptable_methods)
                    fprintf('%s ', acceptable_methods{j});
                end
                fprintf('\n');
            else
                fprintf('  ⚠ WARNING: All methods have FDR > 0.10 (high false discovery rate)\n');
            end
            
            % Verify Precision + FDR = 1.0
            precision_fdr_sum = precision_vals + fdr_vals;
            max_deviation = max(abs(precision_fdr_sum - 1.0));
            if max_deviation < 0.01
                fprintf('  ✓ Precision + FDR ≈ 1.0 verified (max deviation: %.4f)\n', max_deviation);
            end
        end
    end
end