classdef HierarchicalSpikeSlab_MCMC < handle
    % HierarchicalSpikeSlab_MCMC (Exponential Coupling Definition Version)
    % v4 = v3 (all correctness fixes retained) + two result-preserving speed
    % changes: dead GP-cache removal and a vectorised coupling-strength routine.
    % Class renamed to match the filename; numerical behaviour identical to v3.
    % Hierarchical Spike-and-Slab Model for Brain Structure-Function Connectivity
    % 
    % This version computes coupling strength using the exponential definition:
    % coupling_strength = exp(-avg_relative_error)
    % where avg_relative_error = weighted mean of |z_obs - z_pred| / |z_obs|
    %
    % This differs from the original SNR-based definition which used:
    % coupling_strength = SNR = |f(x)| / sigma_strong
    
    properties (Access = private)
        % Data
        z_data, x_data, network_assign
        
        % Dimensions
        N, S, K
        network_pairs, connection_map
        
        % Subject-specific indicators
        w_indicators
        
        % Hierarchical probability structure
        pi_ij, gamma_kl, mu_gamma_kl, sigma_gamma2_kl
        eta_ij, zeta_s
        
        % Shrinkage parameters
        tau_eta2_kl, sigma_zeta2
        
        % Network baselines
        alpha_kl, sigma_alpha2
        
        % GP components
        f_gp_values, inducing_points
        
        % Variance parameters
        sigma_strong2, sigma_weak2
        sigma_f2, lengthscale
        
        % Polya-Gamma variables
        omega_cs          % Polya-Gamma latents, connection-major [n_conn x S]

        % --- caches added in v3 (see precomputeConnectionStructures) ----------
        lin_u             % uint32 [n_conn x S] linear index of (i,j,s) into [N,N,S]
        lin_l             % uint32 [n_conn x S] linear index of (j,i,s) into [N,N,S]
        z_cs              % double  [n_conn x S] symmetrised FC, (z(s,i,j)+z(s,j,i))/2
        valid_cs          % logical [n_conn x S] valid-connection mask, connection-major
        gamma_lin         % [n_conn x 1] linear index of (k,l) into [K,K]
        eta_lin           % [n_conn x 1] linear index of (i,j) into [N,N]
        eta_lin_t         % [n_conn x 1] linear index of (j,i) into [N,N]
        pair_rows         % cell{n_pairs} row indices into the connection list
        gp_solve_failures % count of failed GP f_u Cholesky solves
        pg_trunc          % PG series truncation level (exact terms)
        pg_block          % column-block size for the PG sampler
        
        % Hyperparameters and sampling
        hyperparams, samples, current_iter, n_inducing
        
        % MH adaptation
        mh_accept_count, mh_proposal_var
        
        % Numerical stability
        numerical_jitter, max_condition_number
        
        % Precomputed distances and caching
        cached_distances, cached_distance_matrices
        gp_hyperparams_changed, gp_params_last_values
        K_uu_cache, K_uu_inv_cache, K_uu_chol_cache
        cached_f_mean, cached_f_mean_valid
        
        % Data statistics
        fc_stats, sc_range
        pair_field_names, pair_keys, kl_to_idx
        fc_stats_mean_arr, fc_stats_std_arr
        gp_cache_dirty
        
        % Monitoring system
        enable_monitoring, monitoring_interval
        monitoring_history, monitoring_start_iter
        
        % Structural connectivity filtering
        valid_connections_mask, sc_threshold
        n_valid_connections, n_invalid_connections
        valid_connections_per_pair
        
        % Current iteration coupling
        current_iteration_coupling

        % Pre-computed connection information for subject effects (OPTIMIZATION)
        precomputed_conn_list
        precomputed_gamma_indices  
        precomputed_eta_indices

        % Enhanced GP cache with hyperparameter tracking (OPTIMIZATION)
        K_uu_inv_cache_hyperparams  % Stores [sigma_f2, lengthscale] for each cached K_uu_inv

    end
    
    methods (Access = public)
        %% CONSTRUCTOR AND INITIALIZATION
        
        function obj = HierarchicalSpikeSlab_MCMC(z_data, x_data, network_assignments, varargin)
            % Constructor with optional SC filtering
            p = inputParser;
            addRequired(p, 'z_data');
            addRequired(p, 'x_data');
            addRequired(p, 'network_assignments');
            addParameter(p, 'sc_threshold', -15, @isnumeric);
            addParameter(p, 'auto_filter_sc', true, @islogical);
            parse(p, z_data, x_data, network_assignments, varargin{:});
            
            obj.validateInputs(z_data, x_data, network_assignments);
            
            obj.z_data = z_data;
            obj.x_data = x_data;
            obj.network_assign = network_assignments;
            
            [obj.S, obj.N, ~] = size(z_data);
            obj.K = max(network_assignments);
            
            if p.Results.auto_filter_sc
                obj.sc_threshold = p.Results.sc_threshold;
                obj.filterStructuralConnections();
            else
                obj.valid_connections_mask = true(obj.S, obj.N, obj.N);
                obj.n_valid_connections = obj.S * obj.N * obj.N;
                obj.n_invalid_connections = 0;
            end
            
            obj.setDefaultHyperparameters();
            obj.numerical_jitter = 1e-6;
            obj.max_condition_number = 1e8;
            
            obj.setupModelStructure();
            obj.precomputeConnectionStructures(); 
            obj.computeDataStatistics();
            obj.initializeGPCachingSystem();
            obj.initializeParameters();
            obj.initializeMHAdaptation();
            
            obj.enable_monitoring = true;
            obj.monitoring_interval = 1000;
            obj.monitoring_history = struct();
            obj.monitoring_start_iter = 1;
            
            fprintf('Model initialized: %d regions, %d subjects, %d networks\n', obj.N, obj.S, obj.K);
            fprintf('Valid connections: %d (%.1f%%), Invalid: %d (%.1f%%)\n', ...
                obj.n_valid_connections, 100*obj.n_valid_connections/(obj.S*obj.N*obj.N), ...
                obj.n_invalid_connections, 100*obj.n_invalid_connections/(obj.S*obj.N*obj.N));
        end
        
        function setHyperparameters(obj, varargin)
            % Set custom hyperparameters with validation
            p = inputParser;
            addParameter(p, 'm_0', 0.0, @isnumeric);
            addParameter(p, 's_0', 2.0, @isnumeric);
            addParameter(p, 'a_gamma', 2.0, @isnumeric);
            addParameter(p, 'b_gamma', 1.0, @isnumeric);
            addParameter(p, 'a_eta', 5.0, @isnumeric);
            addParameter(p, 'b_eta', 1.0, @isnumeric);
            addParameter(p, 'a_zeta', 5.0, @isnumeric);
            addParameter(p, 'b_zeta', 1.0, @isnumeric);
            addParameter(p, 'a_sigma_alpha', 10.0, @isnumeric);
            addParameter(p, 'b_sigma_alpha', 0.2, @isnumeric);
            addParameter(p, 'a_s', 1, @isnumeric);
            addParameter(p, 'b_s', 1, @isnumeric);
            addParameter(p, 'a_w', 1, @isnumeric);
            addParameter(p, 'b_w', 1, @isnumeric);
            addParameter(p, 'a_f', 1, @isnumeric);
            addParameter(p, 'b_f', 1, @isnumeric);
            addParameter(p, 'a_ell', 1.5, @isnumeric);
            addParameter(p, 'b_ell', 2.0, @isnumeric);
            addParameter(p, 'sigma_f2_max_multiplier', [], @(x) isempty(x) || isnumeric(x));
            addParameter(p, 'ell_min', [], @(x) isempty(x) || isnumeric(x));
            addParameter(p, 'ell_max', [], @(x) isempty(x) || isnumeric(x));
            addParameter(p, 'ell_mean', [], @(x) isempty(x) || isnumeric(x));
            addParameter(p, 'ell_std', [], @(x) isempty(x) || isnumeric(x));
            % Separation guardrails (see setDefaultHyperparameters). These must be
            % registered here or a call to setHyperparameters would drop them.
            addParameter(p, 'psi_max', 12, @isnumeric);
            addParameter(p, 'tau_eta2_max', 16, @isnumeric);
            addParameter(p, 'sigma_gamma2_max', 16, @isnumeric);
            addParameter(p, 'logit_abs_max', 50, @isnumeric);
            parse(p, varargin{:});

            % MERGE, do not replace. The previous version assigned p.Results
            % wholesale, which silently discarded every hyperparameter not
            % registered above (including the guardrails and the effective
            % b_ell set by the constructor) and reverted others to parser
            % defaults. Only fields the caller passed explicitly are applied.
            explicit = setdiff(p.Parameters, p.UsingDefaults);
            for ii = 1:numel(explicit)
                obj.hyperparams.(explicit{ii}) = p.Results.(explicit{ii});
            end

            % Fill GP-related fields only if absent or empty.
            gp_defaults = {'sigma_f2_max_multiplier', 2.0; 'ell_min', 1.0; ...
                           'ell_max', 8.0; 'ell_mean', 3.5; 'ell_std', 1.2};
            for ii = 1:size(gp_defaults,1)
                fn = gp_defaults{ii,1};
                if ~isfield(obj.hyperparams, fn) || isempty(obj.hyperparams.(fn))
                    obj.hyperparams.(fn) = gp_defaults{ii,2};
                end
            end

            % Sample-size dependent shrinkage, unless the caller set it explicitly.
            if obj.S < 30
                if ~ismember('a_eta',  explicit), obj.hyperparams.a_eta  = 10.0; end
                if ~ismember('a_zeta', explicit), obj.hyperparams.a_zeta = 10.0; end
            elseif obj.S >= 50
                if ~ismember('a_eta',  explicit), obj.hyperparams.a_eta  = 3.0; end
                if ~ismember('a_zeta', explicit), obj.hyperparams.a_zeta = 3.0; end
            end
        end

        %% MAIN FITTING METHOD
        
        function fit(obj, varargin)
            % Run MCMC sampling with progress reporting
            p = inputParser;
            addParameter(p, 'n_iterations', 15000, @isnumeric);
            addParameter(p, 'burn_in', 5000, @isnumeric);
            addParameter(p, 'thin', 5, @isnumeric);
            addParameter(p, 'verbose', true, @islogical);
            addParameter(p, 'progress_interval', 100, @isnumeric);
            addParameter(p, 'enable_monitoring', true, @islogical);
            addParameter(p, 'monitoring_interval', 1000, @isnumeric);
            addParameter(p, 'monitoring_display', true, @islogical);
            parse(p, varargin{:});
            
            n_iter = p.Results.n_iterations;
            burn_in = p.Results.burn_in;
            thin = p.Results.thin;
            verbose = p.Results.verbose;
            progress_interval = p.Results.progress_interval;
            obj.enable_monitoring = p.Results.enable_monitoring;
            obj.monitoring_interval = p.Results.monitoring_interval;
            monitoring_display = p.Results.monitoring_display;
            
            obj.initializeSampleStorage(n_iter, burn_in, thin);
            
            if verbose
                fprintf('\nStarting MCMC sampling\n');
                fprintf('========================================\n');
                fprintf('Total iterations: %d\n', n_iter);
                fprintf('Burn-in: %d\n', burn_in);
                fprintf('Thinning: %d\n', thin);
                fprintf('Effective samples: %d\n', floor((n_iter - burn_in) / thin));
                fprintf('========================================\n\n');
            end
            
            tic;
            last_report_time = tic;
            
            for iter = 1:n_iter
                obj.current_iter = iter;
                
                obj.updatePolyaGammaVariables();
                obj.updateNetworkPairMeans();
                obj.updateNetworkPairVariances();
                obj.updateNetworkPairBaselines();
                obj.updateConnectionDeviations();
                obj.updateSubjectEffects();
                obj.updateShrinkageParameters();
                obj.updateSubjectIndicators();
                obj.updateNetworkBaselines();
                obj.updateBaselineVariance();
                obj.updateGPFunctionValues();
                obj.updateVarianceParameters();
                obj.updateGPHyperparameters();
                
                if obj.enable_monitoring && mod(iter, obj.monitoring_interval) == 0
                    obj.monitorParameters();
                    if monitoring_display
                        obj.displayMonitoringSummary(iter);
                    end
                end
                
                if iter > burn_in && mod(iter - burn_in, thin) == 0
                    obj.computeCouplingStrengthCurrentIteration();
                    obj.storeSample();
                end
                
                if mod(iter, 100) == 0 && iter <= burn_in
                    obj.adaptMHProposals();
                end
                
                if verbose && mod(iter, progress_interval) == 0
                    elapsed = toc(last_report_time);
                    total_elapsed = toc;
                    iter_per_sec = progress_interval / elapsed;
                    remaining_iters = n_iter - iter;
                    eta_sec = remaining_iters / iter_per_sec;
                    eta_min = eta_sec / 60;
                    
                    fprintf('[%d/%d] %.1f it/s | Time: %.1fs | ETA: %.1fmin', ...
                        iter, n_iter, iter_per_sec, total_elapsed, eta_min);
                    
                    if iter <= burn_in
                        fprintf(' [Burn-in]');
                    else
                        n_stored = obj.samples.n_stored;
                        fprintf(' [Sampling: %d/%d]', n_stored, obj.samples.max_samples);
                    end
                    fprintf('\n');
                    last_report_time = tic;
                end
            end
            
            total_time = toc;
            
            if verbose
                fprintf('\n========================================\n');
                fprintf('MCMC sampling complete!\n');
                fprintf('========================================\n');
                fprintf('Total time: %.2f sec (%.2f min)\n', total_time, total_time/60);
                fprintf('Average speed: %.2f iterations/sec\n', n_iter / total_time);
                fprintf('Effective samples: %d\n', obj.samples.n_stored);
                fprintf('========================================\n\n');
            end
        end
        
        %% RESULTS EXTRACTION
        
        function results = getResults(obj)
            % Extract comprehensive results from posterior samples
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            
            fprintf('\n========================================\n');
            fprintf('Extracting Results\n');
            fprintf('========================================\n');
            
            results = struct();
            results.model_info = struct('N', obj.N, 'S', obj.S, 'K', obj.K, ...
                'n_samples', obj.samples.n_stored);
            
            fprintf('Extracting binary indicators...\n');
            results.w_indicators_mean = obj.posteriorMeanW();
            results.connection_reliability = results.w_indicators_mean;
            
            fprintf('Extracting coupling strength from MCMC samples...\n');
            region_coupling_samples = obj.samples.region_coupling_strength(1:obj.samples.n_stored, :, :);
            results.region_coupling_strength = struct();
            results.region_coupling_strength.mean_across_subjects = squeeze(mean(mean(region_coupling_samples, 1), 3));
            results.region_coupling_strength.coupling_strength = squeeze(mean(region_coupling_samples, 1));
            results.region_coupling_strength.std_across_subjects = squeeze(std(mean(region_coupling_samples, 1), 0, 3));
            results.region_coupling_strength.posterior_std = squeeze(std(region_coupling_samples, 0, 1));
            results.region_coupling_strength.between_subject_std = squeeze(std(mean(region_coupling_samples, 1), 0, 3));
            
            fprintf('Extracting connection deviations...\n');
            results.connection_deviations = squeeze(mean(obj.samples.eta_ij(1:obj.samples.n_stored, :, :), 1));
            
            fprintf('Computing connection-level statistics...\n');
            results.connection_reliability_avg = obj.computeConnectionReliability();
            
            fprintf('Computing subject-level statistics...\n');
            results.subject_coupling_profiles = obj.computeSubjectCouplingProfiles();
            results.subject_effects = obj.computeParameterSummary('zeta_s');
            
            fprintf('Computing network-level statistics...\n');
            results.network_coupling_tendencies = obj.computeNetworkCouplingTendencies();
            results.network_baselines = obj.computeParameterSummary('alpha_kl');
            results.network_pair_means = obj.computeParameterSummary('mu_gamma_kl');
            results.network_pair_baselines = obj.computeParameterSummary('gamma_kl');
            
            fprintf('Computing variance parameters...\n');
            results.variance_parameters = obj.getVarianceParameters();
            
            fprintf('Computing convergence diagnostics...\n');
            results.convergence_diagnostics = obj.computeConvergenceDiagnostics();
            
            fprintf('========================================\n');
            fprintf('Results extraction complete\n');
            fprintf('========================================\n\n');
        end

        %% DIAGNOSTIC AND MONITORING METHODS
        
        function history = getMonitoringHistory(obj)
            % Get complete parameter monitoring history
            if isempty(obj.monitoring_history) || ~isfield(obj.monitoring_history, 'iterations') || isempty(obj.monitoring_history.iterations)
                warning('No monitoring data available. Enable monitoring during fit().');
                history = struct();
            else
                history = obj.monitoring_history;
            end
        end
        
        function stats = getParameterStatistics(obj, param_name, iter_range)
            % Get statistics for specified parameter over iteration range
            if nargin < 3
                iter_range = [1, inf];
            end
            
            if ~isfield(obj.monitoring_history, 'iterations') || isempty(obj.monitoring_history.iterations)
                error('No monitoring data available');
            end
            
            iters = obj.monitoring_history.iterations;
            mask = iters >= iter_range(1) & iters <= iter_range(2);
            stats = struct();
            stats.iterations = iters(mask);
            
            switch param_name
                case 'gamma_kl'
                    if isfield(obj.monitoring_history, 'gamma_kl')
                        fields = fieldnames(obj.monitoring_history.gamma_kl);
                        for f = 1:length(fields)
                            field = fields{f};
                            stats.(field) = obj.monitoring_history.gamma_kl.(field)(mask);
                        end
                    end
                case 'gp_values'
                    if isfield(obj.monitoring_history, 'gp_values')
                        fields = fieldnames(obj.monitoring_history.gp_values);
                        for f = 1:length(fields)
                            field = fields{f};
                            stats.(field) = obj.monitoring_history.gp_values.(field)(mask);
                        end
                    end
                case 'sigma_f2'
                    if isfield(obj.monitoring_history, 'gp_hyperparams')
                        stats.mean = obj.monitoring_history.gp_hyperparams.sigma_f2_mean(mask);
                        stats.min = obj.monitoring_history.gp_hyperparams.sigma_f2_min(mask);
                        stats.max = obj.monitoring_history.gp_hyperparams.sigma_f2_max(mask);
                        stats.median = obj.monitoring_history.gp_hyperparams.sigma_f2_median(mask);
                        stats.std = obj.monitoring_history.gp_hyperparams.sigma_f2_std(mask);
                    end
                case 'lengthscale'
                    if isfield(obj.monitoring_history, 'gp_hyperparams')
                        stats.mean = obj.monitoring_history.gp_hyperparams.lengthscale_mean(mask);
                        stats.min = obj.monitoring_history.gp_hyperparams.lengthscale_min(mask);
                        stats.max = obj.monitoring_history.gp_hyperparams.lengthscale_max(mask);
                        stats.median = obj.monitoring_history.gp_hyperparams.lengthscale_median(mask);
                        stats.std = obj.monitoring_history.gp_hyperparams.lengthscale_std(mask);
                    end
                otherwise
                    error('Unknown parameter name: %s', param_name);
            end
        end
        
        function exportMonitoringData(obj, filename)
            % Export monitoring data to file
            if ~isfield(obj.monitoring_history, 'iterations') || isempty(obj.monitoring_history.iterations)
                warning('No monitoring data to export');
                return;
            end
            
            if nargin < 2
                timestamp = datestr(now, 'yyyymmdd_HHMMSS');
                filename = sprintf('monitoring_data_%s.mat', timestamp);
            end
            
            monitoring_data = obj.monitoring_history;
            save(filename, 'monitoring_data');
            fprintf('Monitoring data exported to: %s\n', filename);
        end
        
        function validation_report = validateFiltering(obj)
            % Generate detailed filtering validation report
            validation_report = struct();
            
            diagonal_filtered = true;
            for s = 1:obj.S
                for i = 1:obj.N
                    if obj.valid_connections_mask(s, i, i)
                        diagonal_filtered = false;
                        break;
                    end
                end
            end
            validation_report.diagonal_filtered = diagonal_filtered;
            
            low_sc_filtered = true;
            for s = 1:obj.S
                for i = 1:obj.N
                    for j = 1:obj.N
                        if obj.x_data(s, i, j) <= obj.sc_threshold && obj.valid_connections_mask(s, i, j)
                            low_sc_filtered = false;
                            break;
                        end
                    end
                end
            end
            validation_report.low_sc_filtered = low_sc_filtered;
            validation_report.network_pair_stats = obj.valid_connections_per_pair;
            
            fprintf('\n========================================\n');
            fprintf('Filtering Validation Report\n');
            fprintf('========================================\n');
            
            if diagonal_filtered
                fprintf('✓ Diagonal elements correctly filtered\n');
            else
                fprintf('✗ Diagonal filtering failed!\n');
            end
            
            if low_sc_filtered
                fprintf('✓ Low SC values correctly filtered\n');
            else
                fprintf('✗ Low SC filtering failed!\n');
            end
            
            fprintf('\nNetwork pair valid connection statistics:\n');
            keys = obj.valid_connections_per_pair.keys();
            for i = 1:length(keys)
                n_valid = obj.valid_connections_per_pair(keys{i});
                fprintf('  %s: %d connections', keys{i}, n_valid);
                if n_valid == 0
                    fprintf(' [WARNING: No valid connections!]');
                elseif n_valid < 10
                    fprintf(' [WARNING: Low connection count]');
                end
                fprintf('\n');
            end
            fprintf('========================================\n\n');
            
            validation_report.all_checks_passed = diagonal_filtered && low_sc_filtered;
        end
        
        function printMHDiagnostics(obj)
            % Print Metropolis-Hastings diagnostics
            fprintf('\n========================================\n');
            fprintf('Metropolis-Hastings Diagnostics\n');
            fprintf('========================================\n\n');
            
            if isempty(obj.mh_accept_count) || obj.mh_accept_count.Count == 0
                fprintf('× No MH acceptance data available\n\n');
                return;
            end
            
            n_stored_samples = obj.samples.n_stored;
            fprintf('MH acceptance statistics (based on %d stored samples):\n\n', n_stored_samples);
            fprintf('%-25s %15s %15s\n', 'Parameter-Network', 'Accept Count', 'Est. Accept Rate');
            fprintf('%s\n', repmat('-', 1, 60));
            
            keys_list = keys(obj.mh_accept_count);
            total_accepts = 0;
            
            for i = 1:length(keys_list)
                key = keys_list{i};
                count = obj.mh_accept_count(key);
                total_accepts = total_accepts + count;
                
                if n_stored_samples > 0
                    estimated_rate = count / n_stored_samples;
                else
                    estimated_rate = 0;
                end
                
                fprintf('%-25s %15d %14.2f%%\n', key, count, estimated_rate * 100);
            end
            
            fprintf('%s\n', repmat('-', 1, 60));
            fprintf('Total acceptances: %d\n', total_accepts);
            
            if n_stored_samples > 0
                avg_rate = total_accepts / (length(keys_list) * n_stored_samples);
                fprintf('Average acceptance rate: %.2f%%\n\n', avg_rate * 100);
                
                if avg_rate < 0.1
                    fprintf('⚠ WARNING: Acceptance rate too low (< 10%%)\n');
                    fprintf('Suggestion: Decrease proposal distribution step size\n');
                elseif avg_rate > 0.7
                    fprintf('⚠ WARNING: Acceptance rate too high (> 70%%)\n');
                    fprintf('Suggestion: Increase proposal distribution step size\n');
                else
                    fprintf('✓ Acceptance rate in reasonable range (10-70%%)\n');
                end
            end
            
            fprintf('\n========================================\n\n');
        end
        
        %% PUBLIC ACCESSOR METHODS
        
        function K = getNumNetworks(obj)
            K = obj.K;
        end
        
        function N = getNumRegions(obj)
            N = obj.N;
        end
        
        function S = getNumSubjects(obj)
            S = obj.S;
        end
        
        function network_assign = getNetworkAssignments(obj)
            network_assign = obj.network_assign;
        end
        
        function n_stored = getNumStoredSamples(obj)
            if isfield(obj.samples, 'n_stored')
                n_stored = obj.samples.n_stored;
            else
                n_stored = 0;
            end
        end
        
        function mask = getValidConnectionsMask(obj)
            mask = obj.valid_connections_mask;
        end
        
        function accept_stats = getMHAcceptanceStats(obj)
            % Return MH acceptance statistics as struct
            if isempty(obj.mh_accept_count) || obj.mh_accept_count.Count == 0
                accept_stats = struct();
                warning('MH acceptance count not initialized or empty');
            else
                accept_stats = struct();
                keys_list = keys(obj.mh_accept_count);
                for i = 1:length(keys_list)
                    key = keys_list{i};
                    field_name = ['pair_' strrep(key, '-', '_')];
                    accept_stats.(field_name) = obj.mh_accept_count(key);
                end
            end
        end
        
        function samples = getSamples(obj)
            if isempty(obj.samples)
                warning('Posterior samples are empty. Model may not have run or sampling failed.');
            end
            samples = obj.samples;
        end
        
        function has_monitoring = hasMonitoringData(obj)
            has_monitoring = ~isempty(obj.monitoring_history) && ...
                isfield(obj.monitoring_history, 'iterations') && ...
                ~isempty(obj.monitoring_history.iterations);
        end
        
        function hyperparams = getHyperparameters(obj)
            hyperparams = obj.hyperparams;
        end
        
        function x_data = getStructuralConnectivity(obj)
            x_data = obj.x_data;
        end
        
        function z_data = getFunctionalConnectivity(obj)
            z_data = obj.z_data;
        end
        
        function K = computeMatern32Kernel(obj, x1, x2, sigma_f_sq, ell)
            % Public wrapper for Matérn-3/2 kernel computation
            K = obj.matern32Kernel(x1, x2, sigma_f_sq, ell);
        end

        %% SAMPLE ACCESSOR METHODS
        
        function samples = getSigmaStrong2Samples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.sigma_strong2(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getSigmaWeak2Samples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.sigma_weak2(1:obj.samples.n_stored);
        end
        
        function samples = getGammaKLSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.gamma_kl(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getZetaSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.zeta_s(1:obj.samples.n_stored, :);
        end
        
        function m = getWIndicatorsPosteriorMean(obj)
            m = obj.posteriorMeanW();
        end

        function sd = getWIndicatorsPosteriorStd(obj)
            % Posterior SD of each indicator. The draws are binary, so
            % E[w^2] = E[w] and the posterior variance is exactly m*(1-m); no
            % second accumulator is needed. This restores the uncertainty
            % summary lost when per-sample storage was dropped.
            m = obj.posteriorMeanW();
            sd = sqrt(max(m .* (1 - m), 0));
        end

        function samples = getWIndicatorsSamples(obj)
            % DEPRECATED. Per-iteration indicator draws are no longer retained:
            % storing them costs O(n_samples*N*N*S), which is ~155 GB at the full
            % cohort size, and every consumer only ever needed the posterior mean.
            % Returning the mean keeps existing callers working; use
            % getWIndicatorsPosteriorMean / getWIndicatorsPosteriorStd directly.
            warning('HSS:DeprecatedGetter', ...
                ['getWIndicatorsSamples is deprecated: per-sample indicators are ' ...
                 'not stored. Returning the posterior mean instead.']);
            samples = obj.posteriorMeanW();
        end
        
        function samples = getEtaIJSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.eta_ij(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getAlphaKLSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.alpha_kl(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getSigmaF2Samples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.sigma_f2(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getLengthscaleSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.lengthscale(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getMuGammaKLSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.mu_gamma_kl(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getSigmaGamma2KLSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.sigma_gamma2_kl(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getTauEta2KLSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.tau_eta2_kl(1:obj.samples.n_stored, :, :);
        end
        
        function samples = getSigmaZeta2Samples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.sigma_zeta2(1:obj.samples.n_stored);
        end
        
        function samples = getSigmaAlpha2Samples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            samples = obj.samples.sigma_alpha2(1:obj.samples.n_stored);
        end
        
        function f_gp_samples = getGPInducingPointSamples(obj)
            if obj.samples.n_stored == 0
                error('No samples available. Run fit() first.');
            end
            
            f_gp_samples = containers.Map();
            keys_list = keys(obj.samples.f_gp_values);
            
            for idx = 1:length(keys_list)
                key = keys_list{idx};
                samples = obj.samples.f_gp_values(key);
                if ~isempty(samples)
                    f_gp_samples(key) = samples(1:obj.samples.n_stored, :);
                else
                    f_gp_samples(key) = [];
                end
            end
        end
        
        function inducing_points = getInducingPoints(obj)
            inducing_points = obj.inducing_points;
        end
        
        function connection_map = getConnectionMap(obj)
            connection_map = obj.connection_map;
        end
        
        function network_pairs = getNetworkPairs(obj)
            network_pairs = obj.network_pairs;
        end

        function report = verifyPatches(obj)
            % SELF-CHECK that the v4 speed changes reproduce the v3 computation.
            % Injects random GP state and compares:
            %  (1) evaluateGPBatch (unchanged from v3) against a dense reference
            %      using the SAME regularised K_uu and inv -- a sanity check that
            %      the prediction path the coupling routine relies on is intact;
            %  (2) the vectorised coupling-strength routine against an independent
            %      scalar reference (referenceCouplingScalar), which mirrors the
            %      original triple loop. This is the check that matters, since the
            %      coupling routine is the only numerically-affected change.
            % All differences should be ~1e-10.
            % NOTE: run on SYMMETRIC inputs (real FC/SC are symmetric; the
            % constructor warns otherwise), because the vectorised routine uses
            % the symmetrised FC obj.z_cs.
            rng(12345);
            report = struct();

            % ---- inject non-trivial GP state so the checks are meaningful ----
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                if obj.inducing_points.isKey(pair_key)
                    u = obj.inducing_points(pair_key);
                    if ~isempty(u)
                        obj.f_gp_values(pair_key) = randn(numel(u), 1);
                    end
                end
                obj.alpha_kl(k, l) = 0.3 * randn();
                if k ~= l, obj.alpha_kl(l, k) = obj.alpha_kl(k, l); end
            end
            for c = 1:size(obj.precomputed_conn_list, 1)
                i = obj.precomputed_conn_list(c, 1);
                j = obj.precomputed_conn_list(c, 2);
                wv = double(rand(1, obj.S) < 0.5);
                obj.w_indicators(i, j, :) = reshape(wv, 1, 1, obj.S);
                obj.w_indicators(j, i, :) = reshape(wv, 1, 1, obj.S);
            end

            % ---- Check 1: evaluateGPBatch vs dense reference (same reg + inv) ----
            max_gp = 0;
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                if ~obj.inducing_points.isKey(pair_key), continue; end
                if ~obj.cached_distance_matrices.isKey(pair_key), continue; end
                u = obj.inducing_points(pair_key); fu = obj.f_gp_values(pair_key);
                if isempty(u) || isempty(fu), continue; end
                u = u(:); fu = fu(:);
                xm = obj.cached_distance_matrices(pair_key); xv = xm(:);
                sf = obj.sigma_f2(k, l); el = obj.lengthscale(k, l);
                Kuu = obj.regularizeMatrix(obj.matern32Kernel(u, u, sf, el));
                Kxu = obj.matern32Kernel(xv, u, sf, el);
                dense = Kxu * (inv(Kuu) * fu); %#ok<MINV>
                patched = obj.evaluateGPBatch(xv, k, l);
                max_gp = max(max_gp, max(abs(dense - patched)));
            end
            report.max_evaluateGPBatch_vs_dense = max_gp;

            % ---- Check 2: coupling vectorised vs scalar reference ----
            obj.computeCouplingStrengthCurrentIteration();
            patched_cs = obj.current_iteration_coupling.region;
            ref_cs = obj.referenceCouplingScalar();
            report.max_coupling_vec_vs_scalar = max(abs(patched_cs(:) - ref_cs(:)));

            fprintf(['verifyPatches:  evaluateGPBatch vs dense = %.2e  |  ' ...
                     'coupling vec vs scalar = %.2e\n'], ...
                report.max_evaluateGPBatch_vs_dense, ...
                report.max_coupling_vec_vs_scalar);
            if report.max_evaluateGPBatch_vs_dense < 1e-8 && ...
               report.max_coupling_vec_vs_scalar < 1e-6
                fprintf('verifyPatches: PASS (patched routines match references)\n');
            else
                fprintf(2, 'verifyPatches: FAIL (a difference exceeded tolerance)\n');
            end
        end
        
    end
    
    methods (Access = private)
        %% INITIALIZATION - VALIDATION AND SETUP
        
        function validateInputs(~, z_data, x_data, network_assignments)
            assert(ndims(z_data) == 3, 'z_data must be 3D: S x N x N');
            assert(ndims(x_data) == 3, 'x_data must be 3D: S x N x N');
            assert(all(size(z_data) == size(x_data)), 'z_data and x_data must have same size');
            [S, N, N2] = size(z_data);
            assert(N == N2, 'Connection matrices must be square');
            assert(length(network_assignments) == N, 'network_assignments length must match N');
            assert(all(network_assignments > 0), 'Network assignments must be positive integers');

            % The sampler symmetrises both inputs as (A(s,i,j) + A(s,j,i))/2.
            % If they are materially asymmetric that is silently changing the
            % data, so say so rather than letting it pass unremarked.
            arrays = {z_data, x_data};
            names = {'z_data', 'x_data'};
            for q = 1:2
                A = arrays{q};
                asym = max(abs(A(:) - reshape(permute(A, [1 3 2]), [], 1)));
                scale = max(abs(A(:)));
                if scale > 0 && asym > 1e-8 * scale
                    warning('HSS:AsymmetricInput', ...
                        ['%s is not symmetric in its last two dimensions ' ...
                         '(max asymmetry %.3g, max magnitude %.3g). The sampler ' ...
                         'uses the (i,j)/(j,i) average throughout.'], ...
                        names{q}, asym, scale);
                end
            end
        end
        
        function setDefaultHyperparameters(obj)
            obj.hyperparams = struct();
            obj.hyperparams.m_0 = 0.0;
            obj.hyperparams.s_0 = 2.0;
            obj.hyperparams.a_gamma = 2.0;
            obj.hyperparams.b_gamma = 1.0;
            obj.hyperparams.a_eta = 5.0;
            obj.hyperparams.b_eta = 1.0;
            obj.hyperparams.a_zeta = 5.0;
            obj.hyperparams.b_zeta = 1.0;
            obj.hyperparams.a_sigma_alpha = 10.0;
            obj.hyperparams.b_sigma_alpha = 0.2;
            obj.hyperparams.a_s = 1.0;
            obj.hyperparams.b_s = 1.0;
            obj.hyperparams.a_w = 1.0;
            obj.hyperparams.b_w = 1.0;
            obj.hyperparams.c_gamma = 1.0;
            obj.hyperparams.d_gamma = 1.0;
            obj.hyperparams.c_eta = 1.0;
            obj.hyperparams.d_eta = 1.0;
            obj.hyperparams.c_zeta = 1.0;
            obj.hyperparams.d_zeta = 1.0;
            obj.hyperparams.c_alpha = 1.0;
            obj.hyperparams.d_alpha = 1.0;
            obj.hyperparams.a_weak = 2.0;
            obj.hyperparams.b_weak = 0.5;
            obj.hyperparams.a_strong = 2.0;
            obj.hyperparams.b_strong = 0.5;
            obj.hyperparams.a_f = 2.5;
            obj.hyperparams.b_f = 0.15;
            obj.hyperparams.sigma_f2_max_multiplier = 2.0;
            obj.hyperparams.ell_mean = 3.5;
            obj.hyperparams.ell_std = 1.2;
            obj.hyperparams.ell_min = 1.0;
            obj.hyperparams.ell_max = 8.0;
            obj.hyperparams.a_ell = 1.5;
            obj.hyperparams.b_ell = 0.5;
            obj.hyperparams.mu_gamma_prior_std = 0.5;
            obj.hyperparams.sigma_gamma_scale = 0.5;

            % --- Separation / identifiability guardrails (coupling-logit hierarchy) ---
            % With the corrected PG augmentation, connections that are (quasi-)
            % perfectly separated across subjects drive eta_ij (and gamma_kl) to
            % +/-Inf: PG weights omega -> 0 for large |psi|, the eta precision
            % 1/tau_eta2 -> 0 as tau_eta2 tracks Sigma eta^2, and the update has
            % no anchor. The w-indicator update already clamps its logit to +/-20;
            % psi_max applies the SAME clamp inside the PG draw (line consistency),
            % which floors omega and bounds the posterior. The variance caps stop
            % tau_eta2 / sigma_gamma2 from tracking the divergence; logit_abs_max
            % is a final hard cap so the stored arrays can never hold pathological
            % values. All are deliberately generous so they only bind under
            % separation and leave well-identified connections untouched.
            obj.hyperparams.psi_max = 12;           % clamp on |gamma+eta+zeta| in the PG augmentation
            obj.hyperparams.tau_eta2_max = 16;      % upper bound on connection-deviation variance (prior SD <= 4)
            obj.hyperparams.sigma_gamma2_max = 16;  % upper bound on network-baseline variance (prior SD <= 4)
            obj.hyperparams.logit_abs_max = 50;     % hard cap on |eta_ij|, |gamma_kl| (numerical insurance)

            total_connections = obj.N * (obj.N - 1) / 2;
            n_network_pairs = obj.K * (obj.K + 1) / 2;
            avg_connections_per_pair = total_connections / n_network_pairs;
            expected_data_per_pair = avg_connections_per_pair * obj.S;
            
            if expected_data_per_pair < 50
                obj.n_inducing = 20;
            elseif expected_data_per_pair < 200
                obj.n_inducing = 30;
            elseif expected_data_per_pair < 500
                obj.n_inducing = 40;
            elseif expected_data_per_pair < 1000
                obj.n_inducing = 50;
            else
                % (C7) The original expression min(150, max(200, ceil(sqrt(...))))
                % was identically 150 (max(200,x) >= 200 > 150), so the sqrt-scaling
                % never took effect. All reported results were therefore produced
                % with 150 inducing points in this large-data regime. We keep that
                % effective value and remove the dead code, so the source now states
                % plainly what was actually run: the large-data regime is capped at
                % 150 inducing points.
                obj.n_inducing = 150;
            end
        end
        
        function setupModelStructure(obj)
            obj.network_pairs = {};
            obj.connection_map = containers.Map();
            obj.pair_field_names = containers.Map();
            obj.pair_keys = containers.Map();
            obj.kl_to_idx = zeros(obj.K, obj.K);
            
            pair_idx = 1;
            for k = 1:obj.K
                for l = k:obj.K
                    obj.network_pairs{pair_idx} = [k, l];
                    pair_key = sprintf('%d_%d', k, l);
                    obj.pair_keys(sprintf('kl_%d_%d', k, l)) = pair_key;
                    field_name = sprintf('pair_%d_%d', k, l);
                    obj.pair_field_names(pair_key) = field_name;
                    obj.kl_to_idx(k, l) = pair_idx;
                    if k ~= l
                        obj.kl_to_idx(l, k) = pair_idx;
                    end
                    
                    connections = [];
                    for i = 1:obj.N
                        for j = i+1:obj.N
                            net_i = obj.network_assign(i);
                            net_j = obj.network_assign(j);
                            if net_i > net_j
                                temp = net_i; net_i = net_j; net_j = temp;
                            end
                            if net_i == k && net_j == l
                                connections = [connections; i, j];
                            end
                        end
                    end
                    obj.connection_map(pair_key) = connections;
                    pair_idx = pair_idx + 1;
                end
            end
            
            fprintf('Model structure: %d network pairs identified\n', length(obj.network_pairs));
        end

        function precomputeConnectionStructures(obj)
            % Pre-compute connection list and index mappings for vectorized updates
            % This eliminates repeated dynamic array growth in updateSubjectEffects
            
            n_conn = obj.N * (obj.N - 1) / 2;
            obj.precomputed_conn_list = zeros(n_conn, 2);
            obj.precomputed_gamma_indices = zeros(n_conn, 2);
            obj.precomputed_eta_indices = zeros(n_conn, 2);
            
            idx = 1;
            for i = 1:obj.N
                for j = i+1:obj.N
                    obj.precomputed_conn_list(idx, :) = [i, j];
                    
                    k = obj.network_assign(i);
                    l = obj.network_assign(j);
                    if k > l
                        temp = k;
                        k = l;
                        l = temp;
                    end
                    
                    obj.precomputed_gamma_indices(idx, :) = [k, l];
                    obj.precomputed_eta_indices(idx, :) = [i, j];
                    idx = idx + 1;
                end
            end
            
            % ---- v3 caches -------------------------------------------------
            % Everything below is fixed for the whole run.  Building it once
            % removes per-iteration sub2ind calls, sprintf/containers.Map
            % lookups and strided squeeze(...) gathers from the hot loops.
            i_idx = obj.precomputed_conn_list(:, 1);
            j_idx = obj.precomputed_conn_list(:, 2);
            NN = obj.N * obj.N;

            base_u = i_idx + (j_idx - 1) * obj.N;      % (i,j) offset in one page
            base_l = j_idx + (i_idx - 1) * obj.N;      % (j,i) offset in one page
            page = (0:obj.S - 1) * NN;                 % page offsets

            obj.lin_u = uint32(bsxfun(@plus, base_u, page));
            obj.lin_l = uint32(bsxfun(@plus, base_l, page));

            % Symmetrised FC and validity, connection-major.  z_data is [S,N,N]
            % and w_indicators is [N,N,S]; keeping one connection-major view of
            % each removes the chance of pairing them in the wrong order.
            z_u = zeros(n_conn, obj.S);
            z_l = zeros(n_conn, obj.S);
            v_cs = false(n_conn, obj.S);
            for s = 1:obj.S
                zs = squeeze(obj.z_data(s, :, :));
                vs = squeeze(obj.valid_connections_mask(s, :, :));
                z_u(:, s) = zs(base_u);
                z_l(:, s) = zs(base_l);
                v_cs(:, s) = vs(base_u);
            end
            obj.z_cs = (z_u + z_l) / 2;
            obj.valid_cs = v_cs;

            obj.gamma_lin = obj.precomputed_gamma_indices(:, 1) + ...
                (obj.precomputed_gamma_indices(:, 2) - 1) * obj.K;
            obj.eta_lin = base_u;
            obj.eta_lin_t = base_l;

            % Map each network pair to its rows in the connection list.
            obj.pair_rows = cell(length(obj.network_pairs), 1);
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                connections = obj.connection_map(sprintf('%d_%d', k, l));
                if isempty(connections)
                    obj.pair_rows{pair_idx} = zeros(0, 1);
                    continue;
                end
                a = min(connections(:, 1), connections(:, 2));
                b = max(connections(:, 1), connections(:, 2));
                % Row of (a,b) in the i<j enumeration, closed form.
                obj.pair_rows{pair_idx} = ...
                    (a - 1) * obj.N - a .* (a - 1) / 2 + (b - a);
            end

            obj.gp_solve_failures = 0;
            obj.pg_trunc = 20;      % exact series terms; tail handled analytically
            obj.pg_block = 200000;  % columns per block, bounds peak memory

            fprintf('Pre-computed %d connection structures for vectorized updates\n', n_conn);
        end
        
        function computeDataStatistics(obj)
            obj.fc_stats = struct();
            obj.sc_range = struct();
            
            valid_fc = obj.z_data(obj.valid_connections_mask);
            valid_sc = obj.x_data(obj.valid_connections_mask);
            
            obj.sc_range.min = min(valid_sc);
            obj.sc_range.max = max(valid_sc);
            obj.sc_range.mean = mean(valid_sc);
            obj.sc_range.std = std(valid_sc);
            
            obj.fc_stats_mean_arr = zeros(obj.K, obj.K);
            obj.fc_stats_std_arr = zeros(obj.K, obj.K);
            
            idx = 1;
            for k = 1:obj.K
                for l = k:obj.K
                    pair_key = sprintf('%d_%d', k, l);
                    field_name = sprintf('pair_%d_%d', k, l);
                    
                    fc_values = [];
                    for s = 1:obj.S
                        for i = 1:obj.N
                            for j = 1:obj.N
                                if obj.network_assign(i) == k && obj.network_assign(j) == l && ...
                                        i ~= j && obj.valid_connections_mask(s, i, j)
                                    fc_values = [fc_values; obj.z_data(s, i, j)];
                                end
                            end
                        end
                    end
                    
                    if ~isempty(fc_values)
                        obj.fc_stats.(field_name) = struct(...
                            'mean', mean(fc_values), ...
                            'std', std(fc_values), ...
                            'min', min(fc_values), ...
                            'max', max(fc_values), ...
                            'n', length(fc_values));
                        obj.fc_stats_mean_arr(k, l) = mean(fc_values);
                        obj.fc_stats_std_arr(k, l) = std(fc_values);
                        if k ~= l
                            obj.fc_stats_mean_arr(l, k) = mean(fc_values);
                            obj.fc_stats_std_arr(l, k) = std(fc_values);
                        end
                    else
                        obj.fc_stats.(field_name) = struct('mean', 0, 'std', 1, 'min', -3, 'max', 3, 'n', 0);
                        obj.fc_stats_mean_arr(k, l) = 0;
                        obj.fc_stats_std_arr(k, l) = 1;
                    end
                    
                    obj.pair_field_names(pair_key) = field_name;
                    obj.pair_keys(sprintf('%d_%d', k, l)) = pair_key;
                    obj.kl_to_idx(k, l) = idx;
                    if k ~= l
                        obj.kl_to_idx(l, k) = idx;
                    end
                    idx = idx + 1;
                end
            end
        end
        
        function filterStructuralConnections(obj)
            obj.valid_connections_mask = (obj.x_data > obj.sc_threshold) & ...
                ~isnan(obj.x_data) & ~isinf(obj.x_data) & ...
                ~isnan(obj.z_data) & ~isinf(obj.z_data);
            
            for s = 1:obj.S
                obj.valid_connections_mask(s, 1:(obj.N+1):end) = false;
            end
            
            obj.n_valid_connections = sum(obj.valid_connections_mask(:));
            obj.n_invalid_connections = numel(obj.valid_connections_mask) - obj.n_valid_connections;
        end
        
        function initializeGPCachingSystem(obj)
            obj.gp_cache_dirty = true(obj.K, obj.K);
            obj.gp_hyperparams_changed = true(obj.K, obj.K);
            obj.gp_params_last_values = containers.Map();
            obj.K_uu_cache = containers.Map();
            obj.K_uu_inv_cache = containers.Map();
            obj.K_uu_chol_cache = containers.Map();
            obj.K_uu_inv_cache_hyperparams = containers.Map('KeyType', 'char', 'ValueType', 'any');
            
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                params = struct();
                params.sigma_f2 = 0.1;
                params.lengthscale = 1.0;
                obj.gp_params_last_values(pair_key) = params;
            end
        end
        
        function initializeSampleStorage(obj, n_iter, burn_in, thin)
            n_samples = floor((n_iter - burn_in) / thin);
            obj.samples = struct();
            obj.samples.n_stored = 0;
            obj.samples.max_samples = n_samples;
            
            % w_indicators is accumulated ONLINE as a running sum [N x N x S]
            % rather than stored per sample [n_samples x N x N x S].  Every
            % consumer needs only the posterior mean, which is read exclusively
            % through posteriorMeanW(); the result is identical to averaging the
            % stored stack, at O(N*N*S) instead of O(n_samples*N*N*S) memory
            % (~0.16 GB instead of ~155 GB at N=391, S=136).
            obj.samples.w_indicators_sum = zeros(obj.N, obj.N, obj.S);
            obj.samples.w_indicators_count = 0;   % number of samples actually summed
            obj.samples.alpha_kl = zeros(n_samples, obj.K, obj.K);
            obj.samples.gamma_kl = zeros(n_samples, obj.K, obj.K);
            obj.samples.mu_gamma_kl = zeros(n_samples, obj.K, obj.K);
            obj.samples.sigma_gamma2_kl = zeros(n_samples, obj.K, obj.K);
            obj.samples.eta_ij = zeros(n_samples, obj.N, obj.N);
            obj.samples.zeta_s = zeros(n_samples, obj.S);
            obj.samples.tau_eta2_kl = zeros(n_samples, obj.K, obj.K);
            obj.samples.sigma_zeta2 = zeros(n_samples, 1);
            obj.samples.sigma_alpha2 = zeros(n_samples, 1);
            obj.samples.sigma_weak2 = zeros(n_samples, 1);
            obj.samples.sigma_strong2 = zeros(n_samples, obj.K, obj.K);
            obj.samples.sigma_f2 = zeros(n_samples, obj.K, obj.K);
            obj.samples.lengthscale = zeros(n_samples, obj.K, obj.K);
            obj.samples.f_gp_values = containers.Map();
            
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                if obj.inducing_points.isKey(pair_key)
                    u_points = obj.inducing_points(pair_key);
                    if ~isempty(u_points) && length(u_points) > 0
                        n_inducing = length(u_points);
                        obj.samples.f_gp_values(pair_key) = zeros(n_samples, n_inducing);
                    else
                        obj.samples.f_gp_values(pair_key) = [];
                    end
                else
                    obj.samples.f_gp_values(pair_key) = [];
                end
            end
            
            obj.samples.region_coupling_strength = zeros(n_samples, obj.N, obj.S);
        end
        
        function initializeMHAdaptation(obj)
            obj.mh_accept_count = containers.Map();
            obj.mh_proposal_var = containers.Map();
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                % Same key family the MH step and the adaptation loop use.
                mh_key = sprintf('lengthscale_%d_%d', k, l);
                obj.mh_accept_count(mh_key) = 0;
                obj.mh_proposal_var(mh_key) = 0.1;
            end
        end

        %% INITIALIZATION - PARAMETER VALUES
        
        function initializeParameters(obj)
            obj.initializeSubjectIndicators();
            obj.initializeHierarchicalStructure();
            obj.initializeNetworkBaselines();
            obj.initializeVarianceParameters();
            obj.initializeGPComponents();
            obj.initializePolyaGammaVariables();
            obj.cached_f_mean = [];
            obj.cached_f_mean_valid = false;
            obj.current_iteration_coupling = struct('region', []);
            obj.precomputeDistanceMatrices();
            obj.current_iteration_coupling = struct('region', zeros(obj.N, obj.S));
            
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                obj.updateGPCache(k, l);
            end
        end
        
        function initializeSubjectIndicators(obj)
            obj.w_indicators = zeros(obj.N, obj.N, obj.S);
            total_connections = 0;
            valid_connections_count = 0;
            initialized_connections = 0;
            
            for s = 1:obj.S
                for i = 1:obj.N
                    for j = i+1:obj.N
                        total_connections = total_connections + 1;
                        if obj.valid_connections_mask(s, i, j)
                            valid_connections_count = valid_connections_count + 1;
                            if rand() < 0.5
                                obj.w_indicators(i, j, s) = 1;
                                obj.w_indicators(j, i, s) = 1;
                                initialized_connections = initialized_connections + 1;
                            end
                        end
                    end
                end
            end
        end
        
        function initializeHierarchicalStructure(obj)
            connection_info = cell(obj.N, obj.N);
            for i = 1:obj.N
                for j = i+1:obj.N
                    k = obj.network_assign(i);
                    l = obj.network_assign(j);
                    if k > l
                        temp = k; k = l; l = temp;
                    end
                    connection_info{i,j} = [k, l];
                    connection_info{j,i} = [k, l];
                end
            end
            
            obj.mu_gamma_kl = zeros(obj.K, obj.K);
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if ~isempty(connections)
                    fc_vals = [];
                    for conn_idx = 1:size(connections, 1)
                        i = connections(conn_idx, 1);
                        j = connections(conn_idx, 2);
                        for s = 1:obj.S
                            fc_vals = [fc_vals; obj.z_data(s, i, j)];
                        end
                    end
                    
                    if ~isempty(fc_vals)
                        fc_mean = mean(fc_vals);
                        if fc_mean > 0.5
                            obj.mu_gamma_kl(k, l) = 0.5;
                        elseif fc_mean < -0.2
                            obj.mu_gamma_kl(k, l) = -0.5;
                        else
                            obj.mu_gamma_kl(k, l) = 0;
                        end
                    else
                        obj.mu_gamma_kl(k, l) = 0;
                    end
                else
                    obj.mu_gamma_kl(k, l) = 0;
                end
                
                if k ~= l
                    obj.mu_gamma_kl(l, k) = obj.mu_gamma_kl(k, l);
                end
            end
            
            obj.sigma_gamma2_kl = ones(obj.K, obj.K);
            obj.gamma_kl = obj.mu_gamma_kl;
            obj.eta_ij = zeros(obj.N, obj.N);
            
            for i = 1:obj.N
                for j = i+1:obj.N
                    kl = connection_info{i,j};
                    k = kl(1);
                    l = kl(2);
                    w_vec = squeeze(obj.w_indicators(i, j, :));
                    pi_ijs = (1 + w_vec) / 3;
                    pi_ijs = max(min(pi_ijs, 0.99), 0.01);
                    logit_vals = log(pi_ijs ./ (1 - pi_ijs));
                    mean_logit = mean(logit_vals);
                    obj.eta_ij(i, j) = mean_logit - obj.gamma_kl(k, l);
                    obj.eta_ij(j, i) = obj.eta_ij(i, j);
                end
            end
            
            obj.zeta_s = zeros(obj.S, 1);
            n_conn = obj.N * (obj.N - 1) / 2;
            for s = 1:obj.S
                zeta_sum = 0;
                for i = 1:obj.N
                    for j = i+1:obj.N
                        kl = connection_info{i,j};
                        k = kl(1);
                        l = kl(2);
                        pi_s = (1 + obj.w_indicators(i, j, s)) / 3;
                        pi_s = max(min(pi_s, 0.99), 0.01);
                        logit_pi = log(pi_s / (1 - pi_s));
                        zeta_sum = zeta_sum + (logit_pi - obj.gamma_kl(k, l) - obj.eta_ij(i, j));
                    end
                end
                obj.zeta_s(s) = zeta_sum / n_conn;
            end
        end
        
        function initializeNetworkBaselines(obj)
            obj.alpha_kl = zeros(obj.K, obj.K);
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if ~isempty(connections)
                    % CONSISTENCY: symmetrised FC, as everywhere else.
                    fc_vals = obj.z_cs(obj.pair_rows{pair_idx}, :);
                    obj.alpha_kl(k, l) = mean(fc_vals(:));
                    if k ~= l
                        obj.alpha_kl(l, k) = obj.alpha_kl(k, l);
                    end
                end
            end
            obj.sigma_alpha2 = max(var(obj.alpha_kl(:)), 1e-6);
        end
        
        function initializeVarianceParameters(obj)
            obj.sigma_strong2 = ones(obj.K, obj.K) * 0.5;
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if isempty(connections)
                    continue;
                end
                
                % CONSISTENCY: symmetrised FC, as everywhere else.
                rows = obj.pair_rows{pair_idx};
                strong = (obj.w_indicators(obj.lin_u(rows, :)) == 1);
                resid_all = (obj.z_cs(rows, :) - obj.alpha_kl(k, l)).^2;
                strong_residuals = resid_all(strong);
                count = numel(strong_residuals);
                if count > 5
                    obj.sigma_strong2(k, l) = max(median(strong_residuals), 0.01);
                else
                    obj.sigma_strong2(k, l) = 0.5;
                end
                if k ~= l
                    obj.sigma_strong2(l, k) = obj.sigma_strong2(k, l);
                end
            end
            
            % CORRECTNESS FIX: same [N,N,S] vs [S,N,N] mismatch as in
            % updateVarianceParameters -- see the note there.
            w_cs = obj.w_indicators(obj.lin_u);
            weak_mask = (w_cs == 0) & obj.valid_cs;
            weak_residuals = obj.z_cs(weak_mask).^2;
            if length(weak_residuals) > 10
                obj.sigma_weak2 = max(median(weak_residuals), 0.01);
            else
                obj.sigma_weak2 = 1.0;
            end
            
            obj.tau_eta2_kl = ones(obj.K, obj.K) * 0.25;
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                if ~isempty(connections)
                    eta_sq_sum = 0;
                    for conn_idx = 1:size(connections, 1)
                        i = connections(conn_idx, 1);
                        j = connections(conn_idx, 2);
                        eta_sq_sum = eta_sq_sum + obj.eta_ij(i, j)^2;
                    end
                    obj.tau_eta2_kl(k, l) = max(eta_sq_sum / size(connections, 1), 0.1);
                    if k ~= l
                        obj.tau_eta2_kl(l, k) = obj.tau_eta2_kl(k, l);
                    end
                end
            end
            
            obj.sigma_zeta2 = max(mean(obj.zeta_s.^2), 0.1);
        end
        
        function initializePolyaGammaVariables(obj)
            % Connection-major storage: [n_conn x S] instead of [N,N,S].  The old
            % layout held every value twice (i,j and j,i) and forced strided
            % gathers in every consumer.
            obj.omega_cs = ones(size(obj.precomputed_conn_list, 1), obj.S);
        end
        
        function initializeGPComponents(obj)
            obj.f_gp_values = containers.Map();
            obj.inducing_points = containers.Map();
            obj.sigma_f2 = zeros(obj.K, obj.K);
            obj.lengthscale = zeros(obj.K, obj.K);
            
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if ~isempty(connections)
                    x_vals = [];
                    for conn_idx = 1:size(connections, 1)
                        i = connections(conn_idx, 1);
                        j = connections(conn_idx, 2);
                        for s = 1:obj.S
                            x_val = obj.x_data(s, i, j);
                            if x_val ~= 0
                                x_vals = [x_vals; x_val];
                            end
                        end
                    end
                    
                    if ~isempty(x_vals)
                        n_inducing = min(obj.n_inducing, length(unique(x_vals)));
                        if length(unique(x_vals)) >= n_inducing
                            [~, centroids] = kmeans(x_vals, n_inducing);
                            inducing_pts = sort(centroids);
                        else
                            inducing_pts = unique(x_vals);
                        end
                        obj.inducing_points(pair_key) = inducing_pts;
                        obj.f_gp_values(pair_key) = zeros(length(inducing_pts), 1);
                        
                        field_name = sprintf('pair_%d_%d', k, l);
                        if isfield(obj.fc_stats, field_name)
                            fc_std = obj.fc_stats.(field_name).std;
                            obj.sigma_f2(k, l) = (0.5 * fc_std)^2;
                        else
                            obj.sigma_f2(k, l) = 0.05;
                        end
                        
                        x_range = max(x_vals) - min(x_vals);
                        if x_range > 0
                            init_ell = x_range / 3.0;
                            init_ell = max(obj.hyperparams.ell_min, min(obj.hyperparams.ell_max, init_ell));
                            obj.lengthscale(k, l) = init_ell;
                        else
                            obj.lengthscale(k, l) = obj.hyperparams.ell_mean;
                        end
                        
                        if k ~= l
                            obj.sigma_f2(l, k) = obj.sigma_f2(k, l);
                            obj.lengthscale(l, k) = obj.lengthscale(k, l);
                        end
                    else
                        obj.inducing_points(pair_key) = [];
                        obj.f_gp_values(pair_key) = [];
                        obj.sigma_f2(k, l) = 0.01;
                        obj.lengthscale(k, l) = obj.hyperparams.ell_mean;
                        if k ~= l
                            obj.sigma_f2(l, k) = obj.sigma_f2(k, l);
                            obj.lengthscale(l, k) = obj.lengthscale(k, l);
                        end
                    end
                else
                    obj.inducing_points(pair_key) = [];
                    obj.f_gp_values(pair_key) = [];
                    obj.sigma_f2(k, l) = 0.01;
                    obj.lengthscale(k, l) = obj.hyperparams.ell_mean;
                    if k ~= l
                        obj.sigma_f2(l, k) = obj.sigma_f2(k, l);
                        obj.lengthscale(l, k) = obj.lengthscale(k, l);
                    end
                end
            end
        end
        
        function precomputeDistanceMatrices(obj)
            obj.cached_distances = containers.Map();
            obj.cached_distance_matrices = containers.Map();
            
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if isempty(connections)
                    continue;
                end
                
                n_conn = size(connections, 1);
                x_matrix = zeros(n_conn, obj.S);
                
                for conn_idx = 1:n_conn
                    i = connections(conn_idx, 1);
                    j = connections(conn_idx, 2);
                    for s = 1:obj.S
                        x_matrix(conn_idx, s) = (obj.x_data(s, i, j) + obj.x_data(s, j, i)) / 2;
                    end
                end
                
                obj.cached_distance_matrices(pair_key) = x_matrix;
                x_vector = x_matrix(:);
                obj.cached_distances(pair_key) = x_vector;
            end
        end
        
        function updateGPCache(obj, k, l)
            pair_key = sprintf('%d_%d', k, l);
            
            if ~obj.inducing_points.isKey(pair_key)
                return;
            end
            
            u_points = obj.inducing_points(pair_key);
            if isempty(u_points)
                return;
            end
            
            if ~obj.gp_cache_dirty(k, l)
                return;
            end
            
            current_sigma_f2 = obj.sigma_f2(k, l);
            current_ell = obj.lengthscale(k, l);
            
            try
                K_uu = obj.matern32Kernel(u_points, u_points, current_sigma_f2, current_ell);
                K_uu_reg = obj.regularizeMatrix(K_uu);
                
                obj.K_uu_cache(pair_key) = K_uu_reg;
                K_uu_inv = inv(K_uu_reg);
                obj.K_uu_inv_cache(pair_key) = K_uu_inv;
                
                try
                    L = chol(K_uu_reg, 'lower');
                    obj.K_uu_chol_cache(pair_key) = L;
                catch
                    [U, S, ~] = svd(K_uu_reg);
                    L = U * sqrt(S);
                    obj.K_uu_chol_cache(pair_key) = L;
                end
                
                obj.gp_cache_dirty(k, l) = false;
                if k ~= l
                    obj.gp_cache_dirty(l, k) = false;
                end
            catch ME
                warning('Failed to update GP cache for pair (%d,%d): %s', k, l, ME.message);
            end
        end

        %% MCMC UPDATE FUNCTIONS
        
        function updatePolyaGammaVariables(obj)
            % CORRECTNESS FIX (changes inference).
            %   omega_ijs must be drawn from PG(1, psi_ijs) with
            %       psi_ijs = gamma_kl + eta_ij + zeta_s,
            %   the same linear predictor used everywhere else in the model.
            %   The previous version drew from PG(1,0) -- the tilting argument
            %   was never passed in -- and used a series constant of 1/4 where
            %   the Polson-Scott-Windle representation requires 1/(2*pi^2), so
            %   every draw was inflated by a factor of pi^2/2 ~ 4.93.
            %   Either error alone breaks the augmentation identity: the
            %   conditionals used for gamma, eta and zeta were not the
            %   conditionals of the stated model. With E[omega] roughly five
            %   times too large, those coefficients were pulled toward their
            %   priors far harder than intended, and the draws carried no
            %   dependence on the current linear predictor at all.
            %
            % SPEED: the old triple scalar loop did 2*n_conn*S indexed writes
            % into a 3-D array every iteration. This draws and assigns the whole
            % [n_conn x S] block at once.

            gamma_vals = obj.gamma_kl(obj.gamma_lin);      % [n_conn x 1]
            eta_vals   = obj.eta_ij(obj.eta_lin);          % [n_conn x 1]
            psi = bsxfun(@plus, gamma_vals + eta_vals, obj.zeta_s');

            % Clamp the linear predictor to the SAME bound the w-indicator update
            % uses (line: logit_pi = max(min(logit_pi,20),-20)). Without this the
            % augmentation weights omega collapse to 0 for separated connections
            % and eta_ij / gamma_kl diverge. sigmoid(+/-20) ~ 2e-9 / 1-2e-9, so no
            % meaningful coupling probability is lost.
            pm = obj.hyperparams.psi_max;
            psi = max(min(psi, pm), -pm);

            obj.omega_cs = obj.samplePolyaGammaBatch(psi);
        end

        function omega = samplePolyaGammaBatch(obj, c)
            % Draw omega ~ PG(1, c) elementwise; omega has the size of c.
            %
            % Polson, Scott & Windle (2013):
            %   omega = (1/(2*pi^2)) * sum_{k>=1} g_k / ((k-0.5)^2 + c^2/(4*pi^2))
            % with g_k iid Exp(1). The first pg_trunc terms are drawn exactly and
            % the remainder is replaced by a Gaussian carrying the tail mean and
            % variance, which removes the truncation bias the old N_trunc = 10
            % series carried (about 2 percent in the mean, more in the tail).
            %
            % Exp(1) is generated as -log(rand) rather than gamrnd(1,1): the same
            % distribution, roughly an order of magnitude cheaper, and this is
            % the dominant cost of the sweep at n_conn*S ~ 1e7 draws per
            % iteration. Work proceeds in column blocks so peak memory stays at
            % pg_trunc * pg_block doubles regardless of cohort size.

            sz = size(c);
            c = c(:)';
            n = numel(c);
            K = obj.pg_trunc;
            k_sq = ((1:K)' - 0.5).^2;
            two_pi2 = 2 * pi^2;

            out = zeros(1, n);
            step = obj.pg_block;
            for b0 = 1:step:n
                b1 = min(b0 + step - 1, n);
                m = b1 - b0 + 1;

                a = (c(b0:b1).^2) / (4 * pi^2);        % [1 x m]
                den = bsxfun(@plus, k_sq, a);          % [K x m]
                E = -log(rand(K, m));                  % Exp(1)
                s_head = sum(E ./ den, 1);

                % Tail of the series, sum_{k>K} g_k / ((k-0.5)^2 + a).
                % Mean and variance of that remainder are 1/(K+a) and
                % 1/(3*(K+a)^3) to O(K^-3); a Gaussian with those moments is
                % accurate well past the precision the sampler needs, and costs
                % one extra normal draw instead of hundreds of exponentials.
                t_mean = 1 ./ (K + a);
                t_sd = sqrt(1 ./ (3 * (K + a).^3));
                s_tail = max(t_mean + t_sd .* randn(1, m), 0);

                out(b0:b1) = s_head + s_tail;
            end

            omega = max(reshape(out / two_pi2, sz), 1e-12);
        end

        function omega = samplePolyaGamma(obj, c)
            % Scalar convenience wrapper, kept for callers outside the sweep.
            if nargin < 2
                c = 0;
            end
            omega = obj.samplePolyaGammaBatch(c);
        end
        
        function updateNetworkPairMeans(obj)
            pair_matrix = cell2mat(obj.network_pairs');
            k_vec = pair_matrix(:, 1);
            l_vec = pair_matrix(:, 2);
            n_pairs = length(k_vec);
            lin_idx = sub2ind([obj.K, obj.K], k_vec, l_vec);
            
            prec_vec = 1.0 / obj.hyperparams.s_0^2 + ...
                1.0 ./ obj.sigma_gamma2_kl(lin_idx);
            mean_vec = (obj.hyperparams.m_0 / obj.hyperparams.s_0^2 + ...
                obj.gamma_kl(lin_idx) ./ obj.sigma_gamma2_kl(lin_idx)) ./ prec_vec;
            samples = normrnd(mean_vec, 1.0 ./ sqrt(prec_vec));
            
            obj.mu_gamma_kl(lin_idx) = samples;
            for idx = 1:n_pairs
                k = k_vec(idx);
                l = l_vec(idx);
                if k ~= l
                    obj.mu_gamma_kl(l, k) = obj.mu_gamma_kl(k, l);
                end
            end
        end
        
        function updateNetworkPairVariances(obj)
            pair_matrix = cell2mat(obj.network_pairs');
            k_vec = pair_matrix(:, 1);
            l_vec = pair_matrix(:, 2);
            n_pairs = length(k_vec);
            lin_idx = sub2ind([obj.K, obj.K], k_vec, l_vec);
            
            a_post = obj.hyperparams.a_gamma + 0.5;
            diff_sq = (obj.gamma_kl(lin_idx) - obj.mu_gamma_kl(lin_idx)).^2;
            b_post_vec = obj.hyperparams.b_gamma + 0.5 * diff_sq;
            samples = 1 ./ gamrnd(a_post, 1./b_post_vec);
            samples = min(max(samples, 1e-6), obj.hyperparams.sigma_gamma2_max);
            
            obj.sigma_gamma2_kl(lin_idx) = samples;
            for idx = 1:n_pairs
                k = k_vec(idx);
                l = l_vec(idx);
                if k ~= l
                    obj.sigma_gamma2_kl(l, k) = obj.sigma_gamma2_kl(k, l);
                end
            end
        end
        
        function updateNetworkPairBaselines(obj)
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if ~isempty(connections)
                    % SPEED: was a scalar double loop over connections x subjects.
                    rows = obj.pair_rows{pair_idx};
                    om = obj.omega_cs(rows, :);                       % [m x S]
                    kap = obj.w_indicators(obj.lin_u(rows, :)) - 0.5;  % [m x S]
                    eta_r = obj.eta_ij(obj.eta_lin(rows));            % [m x 1]

                    omega_sum = sum(om(:));
                    adj = om .* bsxfun(@plus, eta_r, obj.zeta_s');
                    kappa_sum = sum(sum(kap - adj));
                    
                    prec = 1.0 / obj.sigma_gamma2_kl(k, l) + omega_sum;
                    mean_val = (obj.mu_gamma_kl(k, l) / obj.sigma_gamma2_kl(k, l) + ...
                        kappa_sum) / prec;
                    obj.gamma_kl(k, l) = normrnd(mean_val, 1.0 / sqrt(prec));
                else
                    obj.gamma_kl(k, l) = normrnd(obj.mu_gamma_kl(k, l), ...
                        sqrt(obj.sigma_gamma2_kl(k, l)));
                end

                gm = obj.hyperparams.logit_abs_max;
                obj.gamma_kl(k, l) = max(min(obj.gamma_kl(k, l), gm), -gm);

                if k ~= l
                    obj.gamma_kl(l, k) = obj.gamma_kl(k, l);
                end
            end
        end
        
        function updateConnectionDeviations(obj)
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if isempty(connections)
                    continue;
                end
                
                % SPEED: fully vectorised; no per-connection squeeze() gathers
                % and no scalar scatter loop at the end.
                rows = obj.pair_rows{pair_idx};
                om = obj.omega_cs(rows, :);                        % [m x S]
                kap = obj.w_indicators(obj.lin_u(rows, :)) - 0.5;   % [m x S]

                omega_sums = sum(om, 2);
                kappa_sums = sum(kap - om * 0, 2) - ...
                    sum(om .* bsxfun(@plus, obj.gamma_kl(k, l), obj.zeta_s'), 2);

                prec_vec = 1.0 / obj.tau_eta2_kl(k, l) + omega_sums;
                mean_vec = kappa_sums ./ prec_vec;
                samples = normrnd(mean_vec, 1.0 ./ sqrt(prec_vec));

                gm = obj.hyperparams.logit_abs_max;
                samples = max(min(samples, gm), -gm);

                obj.eta_ij(obj.eta_lin(rows)) = samples;
                obj.eta_ij(obj.eta_lin_t(rows)) = samples;
            end
        end
        
        function updateSubjectEffects(obj)
            % Update subject-level random effects - OPTIMIZED VERSION
            
            % Use pre-computed connection structures
            n_conn = size(obj.precomputed_conn_list, 1);
            
            % SPEED: gamma/eta gathered by cached linear index (the old loop ran
            % n_conn scalar lookups per iteration), and the sub2ind call over
            % n_conn*S elements is replaced by the cached index matrix.
            gamma_vals = obj.gamma_kl(obj.gamma_lin);   % [n_conn x 1]
            eta_vals = obj.eta_ij(obj.eta_lin);         % [n_conn x 1]

            omega_matrix = obj.omega_cs;                            % [n_conn x S]
            w_matrix = obj.w_indicators(obj.lin_u);                 % [n_conn x S]
            
            % Compute kappa matrix: w - 0.5
            kappa_matrix = w_matrix - 0.5;
            
            % ===== Vectorized computation for all subjects =====
            % omega_sums: sum over connections for each subject
            omega_sums = sum(omega_matrix, 1)';  % [S, 1]
            
            % Expand gamma and eta for broadcasting
            gamma_expanded = repmat(gamma_vals, 1, obj.S);  % [n_conn, S]
            eta_expanded = repmat(eta_vals, 1, obj.S);      % [n_conn, S]
            
            % kappa_sums = sum(kappa - omega .* (gamma + eta)) for each subject
            adjustment = omega_matrix .* (gamma_expanded + eta_expanded);
            kappa_sums = sum(kappa_matrix - adjustment, 1)';  % [S, 1]
            
            % Posterior parameters (vectorized)
            prec_vec = 1.0 / obj.sigma_zeta2 + omega_sums;
            mean_vec = kappa_sums ./ prec_vec;
            
            % Sample from posterior
            obj.zeta_s = normrnd(mean_vec, 1.0 ./ sqrt(prec_vec));
        end
        
        function updateShrinkageParameters(obj)
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if ~isempty(connections)
                    a_post = obj.hyperparams.a_eta + size(connections, 1) / 2.0;
                    b_post = obj.hyperparams.b_eta;
                    for conn_idx = 1:size(connections, 1)
                        i = connections(conn_idx, 1);
                        j = connections(conn_idx, 2);
                        b_post = b_post + 0.5 * obj.eta_ij(i, j)^2;
                    end
                    
                    obj.tau_eta2_kl(k, l) = 1 / gamrnd(a_post, 1/b_post);
                    obj.tau_eta2_kl(k, l) = min(max(obj.tau_eta2_kl(k, l), 1e-6), ...
                        obj.hyperparams.tau_eta2_max);
                    
                    if k ~= l
                        obj.tau_eta2_kl(l, k) = obj.tau_eta2_kl(k, l);
                    end
                end
            end
            
            a_post = obj.hyperparams.a_zeta + obj.S / 2.0;
            b_post = obj.hyperparams.b_zeta + 0.5 * sum(obj.zeta_s.^2);
            obj.sigma_zeta2 = 1 / gamrnd(a_post, 1/b_post);
            obj.sigma_zeta2 = max(obj.sigma_zeta2, 1e-6);
        end
        
        function updateSubjectIndicators(obj)
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if ~isempty(connections) && obj.cached_distance_matrices.isKey(pair_key)
                    x_matrix = obj.cached_distance_matrices(pair_key);
                    n_conn = size(connections, 1);
                    
                    x_vector = x_matrix(:);
                    f_vals_all = obj.evaluateGPBatch(x_vector, k, l);
                    f_matrix = reshape(f_vals_all, n_conn, obj.S);

                    % SPEED: this loop was the single hottest block in the sweep
                    % - n_conn*S scalar iterations, each ending in binornd(1,p).
                    % binornd re-validates its arguments on every call; a single
                    % rand(...) < p comparison draws from the identical
                    % distribution at a fraction of the cost.  Everything below
                    % is the same arithmetic, evaluated on [n_conn x S] blocks.
                    rows = obj.pair_rows{pair_idx};
                    valid = obj.valid_cs(rows, :);
                    z_val = obj.z_cs(rows, :);
                    eta_r = obj.eta_ij(obj.eta_lin(rows));

                    mu_strong = obj.alpha_kl(k, l) + f_matrix;
                    logit_pi = bsxfun(@plus, obj.gamma_kl(k, l) + eta_r, obj.zeta_s');
                    logit_pi = max(min(logit_pi, 20), -20);

                    ss = obj.sigma_strong2(k, l);
                    sw = obj.sigma_weak2;
                    log_lik_strong = -0.5*log(2*pi*ss) - 0.5*(z_val - mu_strong).^2 / ss;
                    log_lik_weak = -0.5*log(2*pi*sw) - 0.5*(z_val.^2) / sw;

                    Delta = logit_pi + (log_lik_strong - log_lik_weak);
                    Delta = max(min(Delta, 20), -20);
                    prob = 1 ./ (1 + exp(-Delta));

                    w_new = double(rand(size(prob)) < prob);
                    w_new(~valid) = 0;

                    obj.w_indicators(obj.lin_u(rows, :)) = w_new;
                    obj.w_indicators(obj.lin_l(rows, :)) = w_new;
                end
            end
        end
        
        function f_vals = evaluateGPBatch(obj, x_vals, k, l)
            % Evaluate GP at batch of x values using inducing points - OPTIMIZED VERSION
            pair_key = sprintf('%d_%d', k, l);
            
            if ~obj.f_gp_values.isKey(pair_key) || ~obj.inducing_points.isKey(pair_key)
                f_vals = zeros(size(x_vals));
                return;
            end
            
            f_u_vals = obj.f_gp_values(pair_key);
            u_points = obj.inducing_points(pair_key);
            
            if isempty(u_points) || isempty(f_u_vals)
                f_vals = zeros(size(x_vals));
                return;
            end
            
            u_points = u_points(:);
            f_u_vals = f_u_vals(:);
            sigma_f_sq = obj.sigma_f2(k, l);
            ell = obj.lengthscale(k, l);
            
            try
                K_xu = obj.matern32Kernel(x_vals, u_points, sigma_f_sq, ell);
                
                % ===== OPTIMIZATION: Enhanced cache with hyperparameter validation =====
                cache_valid = false;
                
                if obj.K_uu_inv_cache.isKey(pair_key)
                    % Check if cached hyperparameters match current ones
                    if obj.K_uu_inv_cache_hyperparams.isKey(pair_key)
                        cached_params = obj.K_uu_inv_cache_hyperparams(pair_key);
                        cached_sigma = cached_params(1);
                        cached_ell = cached_params(2);
                        
                        % Validate cache: use only if hyperparameters haven't changed
                        if abs(cached_sigma - sigma_f_sq) < 1e-12 && abs(cached_ell - ell) < 1e-12
                            cache_valid = true;
                            K_uu_inv = obj.K_uu_inv_cache(pair_key);
                        end
                    end
                end
                
                if ~cache_valid
                    % Cache miss or invalid: recompute and update cache
                    K_uu = obj.matern32Kernel(u_points, u_points, sigma_f_sq, ell);
                    K_uu = obj.regularizeMatrix(K_uu);
                    K_uu_inv = inv(K_uu);
                    
                    % Store in cache with hyperparameters
                    obj.K_uu_inv_cache(pair_key) = K_uu_inv;
                    obj.K_uu_inv_cache_hyperparams(pair_key) = [sigma_f_sq, ell];
                end
                
                % Compute GP predictions: f(x) = K(x,U) * K(U,U)^{-1} * f(U)
                f_vals = K_xu * (K_uu_inv * f_u_vals);
                
            catch ME
                f_vals = zeros(size(x_vals));
                warning('GP batch evaluation failed for pair (%d,%d): %s', k, l, ME.message);
            end
        end
        
        function updateNetworkBaselines(obj)
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                % CONSISTENCY FIX: this was the only place that used the raw
                % x_data(s,i,j) and z_data(s,i,j) rather than the symmetrised
                % (x(s,i,j)+x(s,j,i))/2 used by the GP, the indicator update and
                % the distance cache. If the inputs are not exactly symmetric,
                % alpha_kl was being fit against different numbers than f_kl.
                % Also vectorised: no per-connection squeeze gather.
                rows = obj.pair_rows{pair_idx};
                strong = (obj.w_indicators(obj.lin_u(rows, :)) == 1);
                if obj.cached_distance_matrices.isKey(pair_key)
                    x_m = obj.cached_distance_matrices(pair_key);
                else
                    x_m = zeros(numel(rows), obj.S);
                end
                z_m = obj.z_cs(rows, :);
                x_vals_strong = x_m(strong);
                z_vals_strong = z_m(strong);
                n_active = numel(x_vals_strong);
                
                if n_active > 0
                    f_vals_strong = obj.evaluateGPBatch(x_vals_strong, k, l);
                    sum_residuals = sum(z_vals_strong - f_vals_strong);
                    prec = 1.0 / obj.sigma_alpha2 + n_active / obj.sigma_strong2(k, l);
                    mean_val = (sum_residuals / obj.sigma_strong2(k, l)) / prec;
                    obj.alpha_kl(k, l) = normrnd(mean_val, 1.0 / sqrt(prec));
                else
                    obj.alpha_kl(k, l) = normrnd(0, sqrt(obj.sigma_alpha2));
                end
                
                if k ~= l
                    obj.alpha_kl(l, k) = obj.alpha_kl(k, l);
                end
            end
        end
        
        function updateBaselineVariance(obj)
            a_post = obj.hyperparams.a_sigma_alpha + length(obj.network_pairs) / 2.0;
            b_post = obj.hyperparams.b_sigma_alpha;
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                b_post = b_post + 0.5 * obj.alpha_kl(k, l)^2;
            end
            obj.sigma_alpha2 = 1 / gamrnd(a_post, 1/b_post);
            obj.sigma_alpha2 = max(obj.sigma_alpha2, 1e-8);
        end
        
        function updateVarianceParameters(obj)
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if isempty(connections)
                    continue;
                end
                
                if obj.cached_distance_matrices.isKey(pair_key)
                    x_matrix = obj.cached_distance_matrices(pair_key);
                    n_conn = size(connections, 1);

                    x_vector = x_matrix(:);
                    f_vector = obj.evaluateGPBatch(x_vector, k, l);
                    f_matrix = reshape(f_vector, n_conn, obj.S);
                    
                    % CONSISTENCY FIX + vectorisation: use the symmetrised FC,
                    % as the GP and indicator updates do, instead of the raw
                    % z_data(:,i,j) slice.
                    rows = obj.pair_rows{pair_idx};
                    strong = (obj.w_indicators(obj.lin_u(rows, :)) == 1);
                    resid_all = (obj.z_cs(rows, :) - (obj.alpha_kl(k, l) + f_matrix)).^2;
                    sq_residuals = resid_all(strong);
                    count = numel(sq_residuals);
                    
                    if count > 2
                        a_post = obj.hyperparams.a_s + count / 2.0;
                        b_post = obj.hyperparams.b_s + sum(sq_residuals) / 2.0;
                        obj.sigma_strong2(k, l) = 1 / gamrnd(a_post, 1/b_post);
                        obj.sigma_strong2(k, l) = max(obj.sigma_strong2(k, l), 1e-6);
                    else
                        obj.sigma_strong2(k, l) = 1 / gamrnd(obj.hyperparams.a_s, 1/obj.hyperparams.b_s);
                    end
                    
                    if k ~= l
                        obj.sigma_strong2(l, k) = obj.sigma_strong2(k, l);
                    end
                end
            end
            
            % CORRECTNESS FIX (changes inference).
            %   The old code did  w_all = obj.w_indicators(:);  z_all = obj.z_data(:);
            %   and then indexed z_all by (w_all == 0).  w_indicators is [N,N,S]
            %   but z_data is [S,N,N], so the two linearisations enumerate the
            %   elements in completely different orders.  The element counts match,
            %   so MATLAB raised no error, but every residual fed into sigma_weak2
            %   was taken from an unrelated (subject, edge) cell.  It also swept in
            %   the N*S diagonal entries, where w is 0 by construction.
            %   The connection-major view pairs w and z by construction and
            %   restricts to valid off-diagonal edges.
            w_cs = obj.w_indicators(obj.lin_u);
            weak_mask = (w_cs == 0) & obj.valid_cs;
            z_weak = obj.z_cs(weak_mask);

            if length(z_weak) > 2
                a_post = obj.hyperparams.a_w + length(z_weak) / 2.0;
                b_post = obj.hyperparams.b_w + sum(z_weak.^2) / 2.0;
                obj.sigma_weak2 = 1 / gamrnd(a_post, 1/b_post);
                obj.sigma_weak2 = max(obj.sigma_weak2, 1e-6);
            else
                obj.sigma_weak2 = 1 / gamrnd(obj.hyperparams.a_w, 1/obj.hyperparams.b_w);
            end
        end
        
        function updateGPFunctionValues(obj)
            % Update GP function values at inducing points - OPTIMIZED VERSION
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                connections = obj.connection_map(pair_key);
                
                if obj.f_gp_values.isKey(pair_key) && ~isempty(connections)
                    u_points = obj.inducing_points(pair_key);
                    
                    if isscalar(u_points) && u_points == 0
                        continue;
                    end
                    
                    n_ind = length(u_points);
                    
                    if n_ind > 0
                        sigma_f_sq = obj.sigma_f2(k, l);
                        ell = obj.lengthscale(k, l);
                        
                        K_uu = obj.matern32Kernel(u_points, u_points, sigma_f_sq, ell);
                        K_uu = obj.regularizeMatrix(K_uu);
                        
                        try
                            K_uu_inv = inv(K_uu);
                            
                            % ===== OPTIMIZATION: Batch collection of strong connections =====
                            % Pre-allocate arrays for all potential strong connections
                            % Vectorised: same symmetrised x and z as before,
                            % gathered through the cached connection-major views.
                            rows = obj.pair_rows{pair_idx};
                            strong_mask = (obj.w_indicators(obj.lin_u(rows, :)) == 1) & ...
                                obj.valid_cs(rows, :);
                            if obj.cached_distance_matrices.isKey(pair_key)
                                x_m = obj.cached_distance_matrices(pair_key);
                            else
                                x_m = zeros(numel(rows), obj.S);
                            end
                            z_m = obj.z_cs(rows, :);
                            x_strong_batch = x_m(strong_mask);
                            z_strong_batch = z_m(strong_mask);
                            count = numel(x_strong_batch);
                            
                            if count > 0
                                % ===== Batch kernel computation: [n_strong x n_inducing] =====
                                K_xu_batch = obj.matern32Kernel(x_strong_batch, u_points, sigma_f_sq, ell);
                                
                                % ===== Vectorized computation of A matrix =====
                                % A_batch = K_xu_batch * K_uu_inv : [n_strong x n_inducing]
                                A_batch = K_xu_batch * K_uu_inv;
                                
                                % ===== Compute precision contribution: A' * A / sigma_strong2 =====
                                % This is a single matrix multiplication instead of n_strong outer products
                                precision_contrib = (A_batch' * A_batch) / obj.sigma_strong2(k, l);
                                
                                % ===== Compute mean contribution: A' * residuals / sigma_strong2 =====
                                residuals = z_strong_batch - obj.alpha_kl(k, l);
                                mean_contrib_vec = (A_batch' * residuals) / obj.sigma_strong2(k, l);
                            else
                                % No strong connections, use prior
                                precision_contrib = zeros(n_ind, n_ind);
                                mean_contrib_vec = zeros(n_ind, 1);
                            end
                            
                            % Posterior computation (unchanged)
                            Sigma_inv = K_uu_inv + precision_contrib;
                            Sigma_inv = obj.regularizeMatrix(Sigma_inv);
                            
                            L_prec = chol(Sigma_inv, 'lower');
                            beta = L_prec \ mean_contrib_vec;
                            mu = L_prec' \ beta;
                            xi = randn(n_ind, 1);
                            epsilon = L_prec' \ xi;
                            
                            obj.f_gp_values(pair_key) = mu + epsilon;
                        catch ME
                            % Previously this substituted a draw from the PRIOR
                            % (or 0.01*randn) whenever the Cholesky failed. That
                            % silently replaces a Gibbs step with a draw from the
                            % wrong distribution, with no record that it happened.
                            % Holding the current value is a far smaller sin, and
                            % the counter makes the problem visible instead of
                            % letting it contaminate the chain unnoticed.
                            obj.gp_solve_failures = obj.gp_solve_failures + 1;
                            if obj.gp_solve_failures <= 5 || mod(obj.gp_solve_failures, 500) == 0
                                warning('HSS:GPSolveFailed', ...
                                    ['GP f_u update failed for pair (%d,%d) at iteration %d ' ...
                                     '(%s). Holding current value; %d failures so far.'], ...
                                    k, l, obj.current_iter, ME.message, obj.gp_solve_failures);
                            end
                        end
                    end
                end
            end
        end

        function updateGPHyperparameters(obj)
            % Update GP hyperparameters for all network pairs
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                
                if obj.f_gp_values.isKey(pair_key)
                    f_vals = obj.f_gp_values(pair_key);
                    if ~isempty(f_vals) && length(f_vals) > 1
                        obj.updateGPVariance(k, l, f_vals);
                        obj.updateLengthscaleMetropolis(k, l, f_vals);
                        % v4: removed obj.updateGPCache(k,l) -- it rebuilt a kernel
                        % + inv + chol every iteration into K_uu_cache /
                        % K_uu_chol_cache (never read) and K_uu_inv_cache (never
                        % trusted by evaluateGPBatch). Pure dead work; no result
                        % change. (The one-time init call is left in place.)
                    end
                end
            end
        end
        
        function updateGPVariance(obj, k, l, f_vals)
            % Update GP amplitude variance
            pair_key = sprintf('%d_%d', k, l);
            u_points = obj.inducing_points(pair_key);
            sigma_f_sq = obj.sigma_f2(k, l);
            ell = obj.lengthscale(k, l);
            
            try
                % CORRECTNESS FIX (changes inference).
                %   With K_uu = sigma_f2 * R(ell), the conditional is
                %       sigma_f2 | f ~ IG(a_f + M/2, b_f + 0.5 * f' R^-1 f),
                %   i.e. the quadratic form must be taken against the UNIT
                %   AMPLITUDE correlation matrix R, which is what the supplement
                %   writes as K-tilde. matern32Kernel multiplies by sigma_f_sq,
                %   so f' K_uu^-1 f already equals f' R^-1 f / sigma_f2. The old
                %   line then divided by sigma_f_sq a second time, giving
                %   f' R^-1 f / sigma_f2^2 -- wrong by a factor of sigma_f2^2.
                %   The resulting map has E[sigma_f2_new] ~ 1/sigma_f2, so the
                %   chain oscillates instead of concentrating: in simulation the
                %   posterior mean came out at 20.1 against a truth of 0.5, with
                %   lag-1 autocorrelation -0.53. Multiplying rather than dividing
                %   restores the conditional.
                a_post = obj.hyperparams.a_f + length(f_vals) / 2.0;
                K_uu = obj.matern32Kernel(u_points, u_points, sigma_f_sq, ell);
                K_uu = obj.regularizeMatrix(K_uu);
                quad_form = f_vals' * (K_uu \ f_vals);       % = f' R^-1 f / sigma_f2
                b_post = obj.hyperparams.b_f + 0.5 * quad_form * sigma_f_sq;

                fc_std = obj.fc_stats_std_arr(k, l);
                max_sigma_f2 = (obj.hyperparams.sigma_f2_max_multiplier * fc_std)^2;

                % The cap is part of the prior, so draw from the TRUNCATED
                % conditional rather than pinning the draw at the boundary.
                % Pinning put a point mass at max_sigma_f2 that corresponds to no
                % prior at all, and it binds often enough to matter.
                % sigma^2 ~ IG(a,b) on (0, c]  <=>  1/sigma^2 ~ Gamma(a,1/b) on [1/c, inf).
                if isfinite(max_sigma_f2) && max_sigma_f2 > 0
                    p_lo = gamcdf(1 / max_sigma_f2, a_post, 1 / b_post);
                    uu = p_lo + (1 - p_lo) * rand();
                    uu = min(max(uu, eps), 1 - eps);
                    sigma_f2_new = 1 / gaminv(uu, a_post, 1 / b_post);
                else
                    sigma_f2_new = 1 / gamrnd(a_post, 1 / b_post);
                end
                sigma_f2_new = max(sigma_f2_new, 1e-6);
                
                obj.sigma_f2(k, l) = sigma_f2_new;
                if k ~= l
                    obj.sigma_f2(l, k) = sigma_f2_new;
                end

                % Invalidate cache when hyperparameters change
                pair_key = sprintf('%d_%d', k, l);
                if obj.K_uu_inv_cache_hyperparams.isKey(pair_key)
                    obj.K_uu_inv_cache_hyperparams.remove(pair_key);
                end
                if k ~= l
                    pair_key_sym = sprintf('%d_%d', l, k);
                    if obj.K_uu_inv_cache_hyperparams.isKey(pair_key_sym)
                        obj.K_uu_inv_cache_hyperparams.remove(pair_key_sym);
                    end
                end
                
                obj.gp_cache_dirty(k, l) = true;
                if k ~= l
                    obj.gp_cache_dirty(l, k) = true;
                end
            catch ME
                if obj.current_iter <= 100 || mod(obj.current_iter, 1000) == 0
                    warning('Failed to update GP variance for pair (%d,%d): %s', k, l, ME.message);
                end
            end
        end
        
        function updateLengthscaleMetropolis(obj, k, l, f_vals)
            % Metropolis-Hastings update for lengthscale
            pair_key = sprintf('%d_%d', k, l);
            
            if ~obj.inducing_points.isKey(pair_key)
                return;
            end
            
            u_points = obj.inducing_points(pair_key);
            if isempty(u_points)
                return;
            end
            
            ell_current = obj.lengthscale(k, l);
            sigma_f_sq = obj.sigma_f2(k, l);
            
            proposal_key = sprintf('lengthscale_%d_%d', k, l);
            if ~obj.mh_proposal_var.isKey(proposal_key)
                obj.mh_proposal_var(proposal_key) = 0.1;
            end
            
            prop_std = obj.mh_proposal_var(proposal_key);
            ell_proposed = ell_current + prop_std * randn();
            
            ell_min = obj.hyperparams.ell_min;
            ell_max = obj.hyperparams.ell_max;
            
            while ell_proposed < ell_min || ell_proposed > ell_max
                if ell_proposed < ell_min
                    ell_proposed = 2 * ell_min - ell_proposed;
                elseif ell_proposed > ell_max
                    ell_proposed = 2 * ell_max - ell_proposed;
                end
            end
            
            try
                K_current = obj.matern32Kernel(u_points, u_points, sigma_f_sq, ell_current);
                K_current = obj.regularizeMatrix(K_current);
                loglik_current = obj.computeGPLogLikelihood(f_vals, K_current);
                
                K_proposed = obj.matern32Kernel(u_points, u_points, sigma_f_sq, ell_proposed);
                K_proposed = obj.regularizeMatrix(K_proposed);
                loglik_proposed = obj.computeGPLogLikelihood(f_vals, K_proposed);
                
                logprior_current = obj.logTruncatedNormalPrior(ell_current);
                logprior_proposed = obj.logTruncatedNormalPrior(ell_proposed);
                
                log_alpha = (loglik_proposed + logprior_proposed) - ...
                    (loglik_current + logprior_current);
                
                if log(rand()) < log_alpha
                    obj.lengthscale(k, l) = ell_proposed;
                    if k ~= l
                        obj.lengthscale(l, k) = ell_proposed;
                    end

                    % Invalidate cache when lengthscale changes
                    pair_key = sprintf('%d_%d', k, l);
                    if obj.K_uu_inv_cache_hyperparams.isKey(pair_key)
                        obj.K_uu_inv_cache_hyperparams.remove(pair_key);
                    end
                    if k ~= l
                        pair_key_sym = sprintf('%d_%d', l, k);
                        if obj.K_uu_inv_cache_hyperparams.isKey(pair_key_sym)
                            obj.K_uu_inv_cache_hyperparams.remove(pair_key_sym);
                        end
                    end
                    
                    obj.gp_cache_dirty(k, l) = true;
                    if k ~= l
                        obj.gp_cache_dirty(l, k) = true;
                    end
                    
                    count_key = sprintf('lengthscale_%d_%d', k, l);
                    if ~obj.mh_accept_count.isKey(count_key)
                        obj.mh_accept_count(count_key) = 0;
                    end
                    obj.mh_accept_count(count_key) = obj.mh_accept_count(count_key) + 1;
                end
            catch ME
                if obj.current_iter <= 100 || mod(obj.current_iter, 1000) == 0
                    warning('Lengthscale MH update failed at iteration %d, pair (%d,%d): %s', ...
                        obj.current_iter, k, l, ME.message);
                end
            end
        end
        
        function loglik = computeGPLogLikelihood(obj, f_vals, K_matrix)
            % Compute GP log-likelihood
            try
                L = chol(K_matrix, 'lower');
                log_det = 2 * sum(log(diag(L)));
                alpha = L \ f_vals(:);
                quad_form = sum(alpha.^2);
                loglik = -0.5 * log_det - 0.5 * quad_form;
            catch ME
                loglik = -inf;
                warning(ME.identifier, 'computeGPLogLikelihood failed: %s', ME.message);
            end
        end
        
        function log_prior = logTruncatedNormalPrior(obj, ell)
            % Compute log prior for truncated normal distribution
            mu = obj.hyperparams.ell_mean;
            sigma = obj.hyperparams.ell_std;
            a = obj.hyperparams.ell_min;
            b = obj.hyperparams.ell_max;
            
            if ell < a || ell > b
                log_prior = -inf;
                return;
            end
            
            z = (ell - mu) / sigma;
            z_a = (a - mu) / sigma;
            z_b = (b - mu) / sigma;
            
            log_phi = -0.5 * log(2*pi) - 0.5 * z^2;
            Phi_b = normcdf(z_b);
            Phi_a = normcdf(z_a);
            normalizer = Phi_b - Phi_a;
            
            if normalizer <= 0 || ~isfinite(normalizer)
                log_prior = -inf;
                return;
            end
            
            log_prior = log_phi - log(sigma) - log(normalizer);
        end
        
        function adaptMHProposals(obj)
            % Adapt MH proposal variances using Robbins-Monro
            target_rate = 0.44;
            
            % BUG FIX: the adaptation loop used plain '%d_%d' keys, but
            % updateLengthscaleMetropolis stores its proposal SD and its accept
            % count under 'lengthscale_%d_%d'. The two key families never met:
            % the accept count read here was always the 0 written at
            % initialisation, so the step size was driven down to its floor on a
            % map nothing reads, while the proposal SD actually used by the
            % sampler stayed pinned at its 0.1 default for the whole run. The
            % adaptive Metropolis step described in the paper never adapted.
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                mh_key = sprintf('lengthscale_%d_%d', k, l);

                if obj.mh_accept_count.isKey(mh_key) && obj.mh_proposal_var.isKey(mh_key)
                    accept_rate = obj.mh_accept_count(mh_key) / 100;
                    current_var = obj.mh_proposal_var(mh_key);

                    learning_rate = min(0.01, 1 / sqrt(obj.current_iter / 100 + 1));
                    adjustment = learning_rate * (accept_rate - target_rate);

                    new_var = current_var * exp(adjustment);
                    new_var = max(min(new_var, 1.0), 0.001);

                    obj.mh_proposal_var(mh_key) = new_var;
                    obj.mh_accept_count(mh_key) = 0;
                end
            end
        end
        
        function computeCouplingStrengthCurrentIteration(obj)
            % v4 (vectorised; identical results for symmetric FC/SC inputs).
            % Original: scalar triple loop over (s,i,j) with a per-element sprintf
            % and a scalar GP kernel evaluation -- ~N*N*S iterations, run at every
            % stored sample (typically the largest post-burn-in cost). Here each
            % network pair is predicted in ONE batch through the SAME original
            % evaluateGPBatch (so GP predictions are bit-identical to the old
            % routine), and the weighted relative errors are scattered to both
            % endpoint regions with accumarray (which sums duplicate region
            % indices correctly; note A(idx,:)=A(idx,:)+B does NOT, when idx
            % repeats). Uses the symmetrised FC obj.z_cs -- consistent with the GP
            % fit / indicator / alpha / variance steps -- so this equals the old
            % raw-z routine whenever inputs are symmetric (real FC/SC; the
            % constructor warns otherwise).
            try
                N = obj.N; S = obj.S;
                z_std = std(obj.z_data(:), 'omitnan');
                epsilon = 0.01 * z_std;

                err_sum = zeros(N, S);
                wgt_sum = zeros(N, S);

                for pair_idx = 1:length(obj.network_pairs)
                    k = obj.network_pairs{pair_idx}(1);
                    l = obj.network_pairs{pair_idx}(2);
                    pair_key = sprintf('%d_%d', k, l);
                    if ~obj.inducing_points.isKey(pair_key)
                        continue;
                    end
                    rows = obj.pair_rows{pair_idx};
                    if isempty(rows)
                        continue;
                    end
                    u_points = obj.inducing_points(pair_key);
                    f_u_vals = obj.f_gp_values(pair_key);
                    if isempty(u_points) || isempty(f_u_vals)
                        continue;
                    end
                    if ~obj.cached_distance_matrices.isKey(pair_key)
                        continue;
                    end

                    m = numel(rows);
                    x_mat = obj.cached_distance_matrices(pair_key);   % [m x S] symmetrised x
                    f_mat = reshape(obj.evaluateGPBatch(x_mat(:), k, l), m, S);
                    z_pred = obj.alpha_kl(k, l) + f_mat;             % [m x S]

                    z_obs = obj.z_cs(rows, :);                       % [m x S] symmetrised FC
                    rho = obj.w_indicators(obj.lin_u(rows, :));      % [m x S] current indicators
                    valid = obj.valid_cs(rows, :);                   % [m x S]

                    active = valid & (rho ~= 0) & (abs(z_obs) >= epsilon);
                    rel = zeros(m, S);
                    rel(active) = abs(z_obs(active) - z_pred(active)) ./ abs(z_obs(active));
                    contrib = rho .* rel .* active;                  % [m x S] weighted error
                    wcontrib = rho .* active;                        % [m x S] weight

                    ii = obj.precomputed_conn_list(rows, 1);
                    jj = obj.precomputed_conn_list(rows, 2);
                    subj = kron((1:S)', ones(m, 1));
                    err_sum = err_sum + accumarray([repmat(ii, S, 1), subj], contrib(:),  [N, S]);
                    err_sum = err_sum + accumarray([repmat(jj, S, 1), subj], contrib(:),  [N, S]);
                    wgt_sum = wgt_sum + accumarray([repmat(ii, S, 1), subj], wcontrib(:), [N, S]);
                    wgt_sum = wgt_sum + accumarray([repmat(jj, S, 1), subj], wcontrib(:), [N, S]);
                end

                region_coupling_current = zeros(N, S);
                nz = wgt_sum > 0;
                region_coupling_current(nz) = exp(-err_sum(nz) ./ wgt_sum(nz));
                obj.current_iteration_coupling = struct('region', region_coupling_current);
            catch ME
                warning(ME.identifier, 'Error computing coupling strength: %s', ME.message);
                obj.current_iteration_coupling = struct('region', zeros(obj.N, obj.S));
            end
        end

        function region = referenceCouplingScalar(obj)
            % Independent scalar reference for verifyPatches(): mirrors the pre-v4
            % triple-loop routine exactly (raw z_data, per-scalar GP via inv). For
            % symmetric inputs this equals the vectorised routine to machine
            % precision.
            N = obj.N; S = obj.S;
            z_std = std(obj.z_data(:), 'omitnan');
            epsilon = 0.01 * z_std;
            ev = containers.Map();
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                if ~obj.inducing_points.isKey(pair_key), continue; end
                u = obj.inducing_points(pair_key); fu = obj.f_gp_values(pair_key);
                if isempty(u) || isempty(fu), continue; end
                u = u(:); fu = fu(:);
                sf = obj.sigma_f2(k, l); el = obj.lengthscale(k, l);
                Kuu = obj.regularizeMatrix(obj.matern32Kernel(u, u, sf, el));
                ev(pair_key) = struct('u', u, 'fu', fu, 'Kinv', inv(Kuu), ...
                    'sf', sf, 'el', el, 'a', obj.alpha_kl(k, l));
            end
            region = zeros(N, S);
            for s = 1:S
                for i = 1:N
                    wsum = 0; esum = 0;
                    for j = 1:N
                        if i == j, continue; end
                        k = obj.network_assign(i); l = obj.network_assign(j);
                        if k > l, t = k; k = l; l = t; end
                        pair_key = sprintf('%d_%d', k, l);
                        if ~ev.isKey(pair_key), continue; end
                        if ~obj.valid_connections_mask(s, i, j), continue; end
                        rho = obj.w_indicators(i, j, s);
                        if rho == 0, continue; end
                        zo = obj.z_data(s, i, j);
                        if abs(zo) < epsilon, continue; end
                        e = ev(pair_key);
                        xval = (obj.x_data(s, i, j) + obj.x_data(s, j, i)) / 2;
                        kxu = obj.matern32Kernel(xval, e.u, e.sf, e.el);
                        fval = kxu * (e.Kinv * e.fu);
                        zp = e.a + fval;
                        esum = esum + rho * abs(zo - zp) / abs(zo);
                        wsum = wsum + rho;
                    end
                    if wsum > 0, region(i, s) = exp(-esum / wsum); end
                end
            end
        end
        
        %% SAMPLE STORAGE AND RESULTS
        
        function m = posteriorMeanW(obj)
            % Single reduction point for the online indicator accumulator.
            % Every consumer of the posterior mean goes through here, so the
            % storage representation can change in one place.
            if obj.samples.w_indicators_count == 0
                m = nan(obj.N, obj.N, obj.S);
                return;
            end
            m = obj.samples.w_indicators_sum / obj.samples.w_indicators_count;
        end

        function storeSample(obj)
            % Store current parameter values
            obj.samples.n_stored = obj.samples.n_stored + 1;
            idx = obj.samples.n_stored;
            
            if idx <= obj.samples.max_samples
                % Accumulate the running sum rather than storing each sample.
                % w_indicators_count is the divisor used by posteriorMeanW(); it
                % counts what was actually summed, so it stays correct even if
                % n_stored were to exceed max_samples.
                obj.samples.w_indicators_sum = obj.samples.w_indicators_sum + obj.w_indicators;
                obj.samples.w_indicators_count = obj.samples.w_indicators_count + 1;
                obj.samples.alpha_kl(idx, :, :) = obj.alpha_kl;
                obj.samples.gamma_kl(idx, :, :) = obj.gamma_kl;
                obj.samples.mu_gamma_kl(idx, :, :) = obj.mu_gamma_kl;
                obj.samples.sigma_gamma2_kl(idx, :, :) = obj.sigma_gamma2_kl;
                obj.samples.eta_ij(idx, :, :) = obj.eta_ij;
                obj.samples.zeta_s(idx, :) = obj.zeta_s;
                obj.samples.tau_eta2_kl(idx, :, :) = obj.tau_eta2_kl;
                obj.samples.sigma_zeta2(idx) = obj.sigma_zeta2;
                obj.samples.sigma_alpha2(idx) = obj.sigma_alpha2;
                obj.samples.sigma_weak2(idx) = obj.sigma_weak2;
                obj.samples.sigma_strong2(idx, :, :) = obj.sigma_strong2;
                obj.samples.sigma_f2(idx, :, :) = obj.sigma_f2;
                obj.samples.lengthscale(idx, :, :) = obj.lengthscale;
                
                for pair_idx = 1:length(obj.network_pairs)
                    k = obj.network_pairs{pair_idx}(1);
                    l = obj.network_pairs{pair_idx}(2);
                    pair_key = sprintf('%d_%d', k, l);
                    
                    if obj.f_gp_values.isKey(pair_key)
                        f_vals = obj.f_gp_values(pair_key);
                        if ~isempty(f_vals) && obj.samples.f_gp_values.isKey(pair_key)
                            temp_matrix = obj.samples.f_gp_values(pair_key);
                            expected_cols = size(temp_matrix, 2);
                            actual_length = length(f_vals);
                            if actual_length == expected_cols
                                temp_matrix(idx, :) = f_vals(:)';
                                obj.samples.f_gp_values(pair_key) = temp_matrix;
                            end
                        end
                    end
                end
                
                if ~isempty(obj.current_iteration_coupling)
                    obj.samples.region_coupling_strength(idx, :, :) = ...
                        obj.current_iteration_coupling.region;
                else
                    warning('MCMC iteration %d: coupling strength data empty, storing zeros', idx);
                end
            end
        end
        
        function conn_reliability = computeConnectionReliability(obj)
            % Connection reliability, averaged across subjects.
            conn_reliability = zeros(obj.N, obj.N);
            if obj.samples.w_indicators_count > 0
                mean_ns = obj.posteriorMeanW();                     % [N x N x S]
                conn_reliability = mean(mean_ns, 3);                % avg over subjects
                conn_reliability(1:obj.N+1:end) = 0;                % zero the diagonal
            end
        end
        
        function subject_profiles = computeSubjectCouplingProfiles(obj)
            % Subject-specific coupling profiles.
            subject_profiles = zeros(obj.S, 1);
            if obj.samples.w_indicators_count > 0
                mean_ns = obj.posteriorMeanW();                     % [N x N x S]
                for s = 1:obj.S
                    slice = mean_ns(:, :, s);
                    subject_profiles(s) = mean(slice(:));
                end
            end
        end
        
        function network_tendencies = computeNetworkCouplingTendencies(obj)
            % Compute network coupling tendencies from gamma_kl
            network_tendencies = zeros(obj.K, obj.K);
            if obj.samples.n_stored > 0
                gamma_mean = squeeze(mean(obj.samples.gamma_kl, 1));
                for k = 1:obj.K
                    for l = k:obj.K
                        logit_val = gamma_mean(k, l);
                        if logit_val > 20
                            network_tendencies(k, l) = 1 - eps;
                        elseif logit_val < -20
                            network_tendencies(k, l) = eps;
                        else
                            network_tendencies(k, l) = 1 / (1 + exp(-logit_val));
                        end
                        if k ~= l
                            network_tendencies(l, k) = network_tendencies(k, l);
                        end
                    end
                end
            end
        end
        
        function param_summary = computeParameterSummary(obj, param_name)
            % Compute posterior summary statistics for a parameter
            param_summary = struct();
            
            if obj.samples.n_stored == 0
                warning('No samples available');
                return;
            end
            
            switch param_name
                case 'alpha_kl'
                    samples = obj.samples.alpha_kl(1:obj.samples.n_stored, :, :);
                    param_summary.mean = squeeze(mean(samples, 1));
                    param_summary.std = squeeze(std(samples, 0, 1));
                    param_summary.q025 = squeeze(quantile(samples, 0.025, 1));
                    param_summary.q975 = squeeze(quantile(samples, 0.975, 1));
                case 'gamma_kl'
                    samples = obj.samples.gamma_kl(1:obj.samples.n_stored, :, :);
                    param_summary.mean = squeeze(mean(samples, 1));
                    param_summary.std = squeeze(std(samples, 0, 1));
                    param_summary.q025 = squeeze(quantile(samples, 0.025, 1));
                    param_summary.q975 = squeeze(quantile(samples, 0.975, 1));
                case 'mu_gamma_kl'
                    samples = obj.samples.mu_gamma_kl(1:obj.samples.n_stored, :, :);
                    param_summary.mean = squeeze(mean(samples, 1));
                    param_summary.std = squeeze(std(samples, 0, 1));
                    param_summary.q025 = squeeze(quantile(samples, 0.025, 1));
                    param_summary.q975 = squeeze(quantile(samples, 0.975, 1));
                case 'zeta_s'
                    samples = obj.samples.zeta_s(1:obj.samples.n_stored, :);
                    param_summary.mean = mean(samples, 1)';
                    param_summary.std = std(samples, 0, 1)';
                    param_summary.q025 = quantile(samples, 0.025, 1)';
                    param_summary.q975 = quantile(samples, 0.975, 1)';
                otherwise
                    warning('Unknown parameter: %s', param_name);
            end
        end
        
        function var_params = getVarianceParameters(obj)
            % Extract variance parameter summaries with samples for sensitivity testing
            var_params = struct();
            
            if obj.samples.n_stored > 0
                % Weak connection variance (scalar)
                samples_weak = obj.samples.sigma_weak2(1:obj.samples.n_stored);
                var_params.sigma_weak2 = struct('mean', mean(samples_weak), ...
                    'std', std(samples_weak), ...
                    'q025', quantile(samples_weak, 0.025), ...
                    'q975', quantile(samples_weak, 0.975));
                % Add raw samples for test_sensitivity.m
                var_params.sigma_weak2_samples = samples_weak;
                
                % Strong connection variance (K x K matrix)
                samples_strong = obj.samples.sigma_strong2(1:obj.samples.n_stored, :, :);
                sigma_strong2_mean_by_pair = squeeze(mean(samples_strong, 1));
                samples_strong_vec = samples_strong(:);
                
                var_params.sigma_strong2 = struct(...
                    'mean_by_pair', sigma_strong2_mean_by_pair, ...
                    'mean_overall', mean(samples_strong_vec), ...
                    'std_overall', std(samples_strong_vec), ...
                    'q025_overall', quantile(samples_strong_vec, 0.025), ...
                    'q975_overall', quantile(samples_strong_vec, 0.975));
                % Add raw samples (flattened) for test_sensitivity.m
                var_params.sigma_strong2_samples = samples_strong_vec;
                
                % Network baseline variance
                samples_alpha = obj.samples.sigma_alpha2(1:obj.samples.n_stored);
                var_params.sigma_alpha2 = struct('mean', mean(samples_alpha), ...
                    'std', std(samples_alpha), ...
                    'q025', quantile(samples_alpha, 0.025), ...
                    'q975', quantile(samples_alpha, 0.975));
                
                % Subject effect variance
                samples_zeta = obj.samples.sigma_zeta2(1:obj.samples.n_stored);
                var_params.sigma_zeta2 = struct('mean', mean(samples_zeta), ...
                    'std', std(samples_zeta), ...
                    'q025', quantile(samples_zeta, 0.025), ...
                    'q975', quantile(samples_zeta, 0.975));
                
                % Keep old field for backward compatibility
                var_params.sigma_strong2_mean = sigma_strong2_mean_by_pair;
            else
                var_params.sigma_weak2_samples = [];
                var_params.sigma_strong2_samples = [];
            end
        end
        
        function diagnostics = computeConvergenceDiagnostics(obj)
            % Compute basic convergence diagnostics with ESS for both variance components
            diagnostics = struct();
            
            if obj.samples.n_stored > 100
                % Weak variance convergence diagnostics
                sigma_weak_samples = obj.samples.sigma_weak2(1:obj.samples.n_stored);
                [acf, lags] = xcorr(sigma_weak_samples - mean(sigma_weak_samples), 20, 'coeff');
                diagnostics.sigma_weak2_autocorr = acf(lags >= 0);
                
                sum_autocorr = 1 + 2 * sum(max(0, diagnostics.sigma_weak2_autocorr(2:end)));
                diagnostics.sigma_weak2_ess = obj.samples.n_stored / sum_autocorr;
                diagnostics.sigma_weak2_mean = mean(sigma_weak_samples);
                diagnostics.sigma_weak2_std = std(sigma_weak_samples);
                
                % Strong variance convergence diagnostics (average across network pairs)
                sigma_strong_samples = obj.samples.sigma_strong2(1:obj.samples.n_stored, :, :);
                % Compute trace of mean variance across all network pairs
                sigma_strong_mean_trace = squeeze(mean(mean(sigma_strong_samples, 2), 3));
                [acf_strong, lags_strong] = xcorr(sigma_strong_mean_trace - mean(sigma_strong_mean_trace), 20, 'coeff');
                diagnostics.sigma_strong2_autocorr = acf_strong(lags_strong >= 0);
                
                sum_autocorr_strong = 1 + 2 * sum(max(0, diagnostics.sigma_strong2_autocorr(2:end)));
                diagnostics.sigma_strong2_ess = obj.samples.n_stored / sum_autocorr_strong;
                diagnostics.sigma_strong2_mean = mean(sigma_strong_mean_trace);
                diagnostics.sigma_strong2_std = std(sigma_strong_mean_trace);
                
                % General diagnostics
                diagnostics.n_samples = obj.samples.n_stored;
                mw = obj.posteriorMeanW();
                diagnostics.mean_strong_prop = mean(mw(:));
            else
                diagnostics.n_samples = obj.samples.n_stored;
                diagnostics.insufficient_samples = true;
                diagnostics.sigma_weak2_ess = NaN;
                diagnostics.sigma_strong2_ess = NaN;
            end
        end
        
        %% MONITORING METHODS
        
        function monitorParameters(obj)
            % Monitor key parameters during MCMC
            iter = obj.current_iter;
            
            if ~isfield(obj.monitoring_history, 'iterations')
                obj.monitoring_history.iterations = [];
                obj.monitoring_history.gamma_kl = struct();
                obj.monitoring_history.gp_values = struct();
                obj.monitoring_history.gp_hyperparams = struct();
                obj.monitoring_history.timestamp = datetime('now');
            end
            
            obj.monitoring_history.iterations(end+1) = iter;
            idx = length(obj.monitoring_history.iterations);
            
            % Monitor gamma_kl (network pair baseline coupling tendency)
            gamma_vec = obj.gamma_kl(:);
            if any(isnan(gamma_vec)) || any(isinf(gamma_vec))
                warning('Detected NaN or Inf in gamma_kl');
                gamma_vec = gamma_vec(~isnan(gamma_vec) & ~isinf(gamma_vec));
            end
            
            gamma_sorted = sort(gamma_vec);
            n = length(gamma_sorted);
            
            obj.monitoring_history.gamma_kl.min(idx) = gamma_sorted(1);
            obj.monitoring_history.gamma_kl.max(idx) = gamma_sorted(end);
            obj.monitoring_history.gamma_kl.mean(idx) = mean(gamma_vec);
            obj.monitoring_history.gamma_kl.median(idx) = gamma_sorted(ceil(n/2));
            obj.monitoring_history.gamma_kl.std(idx) = std(gamma_vec);
            obj.monitoring_history.gamma_kl.q25(idx) = gamma_sorted(ceil(n*0.25));
            obj.monitoring_history.gamma_kl.q75(idx) = gamma_sorted(ceil(n*0.75));
            obj.monitoring_history.gamma_kl.range(idx) = gamma_sorted(end) - gamma_sorted(1);
            
            % Monitor alpha_kl (network-specific baseline connectivity)
            alpha_vec = obj.alpha_kl(:);
            if any(isnan(alpha_vec)) || any(isinf(alpha_vec))
                warning('Detected NaN or Inf in alpha_kl');
                alpha_vec = alpha_vec(~isnan(alpha_vec) & ~isinf(alpha_vec));
            end
            
            alpha_sorted = sort(alpha_vec);
            n_alpha = length(alpha_sorted);
            
            obj.monitoring_history.alpha_kl.min(idx) = alpha_sorted(1);
            obj.monitoring_history.alpha_kl.max(idx) = alpha_sorted(end);
            obj.monitoring_history.alpha_kl.mean(idx) = mean(alpha_vec);
            obj.monitoring_history.alpha_kl.median(idx) = alpha_sorted(ceil(n_alpha/2));
            obj.monitoring_history.alpha_kl.std(idx) = std(alpha_vec);
            obj.monitoring_history.alpha_kl.q25(idx) = alpha_sorted(ceil(n_alpha*0.25));
            obj.monitoring_history.alpha_kl.q75(idx) = alpha_sorted(ceil(n_alpha*0.75));
            obj.monitoring_history.alpha_kl.range(idx) = alpha_sorted(end) - alpha_sorted(1);
            
            % Monitor eta_ij (connection-specific effects)
            eta_vec = obj.eta_ij(:);
            if any(isnan(eta_vec)) || any(isinf(eta_vec))
                warning('Detected NaN or Inf in eta_ij');
                eta_vec = eta_vec(~isnan(eta_vec) & ~isinf(eta_vec));
            end
            
            eta_sorted = sort(eta_vec);
            n_eta = length(eta_sorted);
            
            obj.monitoring_history.eta_ij.min(idx) = eta_sorted(1);
            obj.monitoring_history.eta_ij.max(idx) = eta_sorted(end);
            obj.monitoring_history.eta_ij.mean(idx) = mean(eta_vec);
            obj.monitoring_history.eta_ij.median(idx) = eta_sorted(ceil(n_eta/2));
            obj.monitoring_history.eta_ij.std(idx) = std(eta_vec);
            obj.monitoring_history.eta_ij.q25(idx) = eta_sorted(ceil(n_eta*0.25));
            obj.monitoring_history.eta_ij.q75(idx) = eta_sorted(ceil(n_eta*0.75));
            obj.monitoring_history.eta_ij.range(idx) = eta_sorted(end) - eta_sorted(1);
            
            % Monitor zeta_s (subject-specific effects)
            zeta_vec = obj.zeta_s(:);
            if any(isnan(zeta_vec)) || any(isinf(zeta_vec))
                warning('Detected NaN or Inf in zeta_s');
                zeta_vec = zeta_vec(~isnan(zeta_vec) & ~isinf(zeta_vec));
            end
            
            zeta_sorted = sort(zeta_vec);
            n_zeta = length(zeta_sorted);
            
            obj.monitoring_history.zeta_s.min(idx) = zeta_sorted(1);
            obj.monitoring_history.zeta_s.max(idx) = zeta_sorted(end);
            obj.monitoring_history.zeta_s.mean(idx) = mean(zeta_vec);
            obj.monitoring_history.zeta_s.median(idx) = zeta_sorted(ceil(n_zeta/2));
            obj.monitoring_history.zeta_s.std(idx) = std(zeta_vec);
            obj.monitoring_history.zeta_s.q25(idx) = zeta_sorted(ceil(n_zeta*0.25));
            obj.monitoring_history.zeta_s.q75(idx) = zeta_sorted(ceil(n_zeta*0.75));
            obj.monitoring_history.zeta_s.range(idx) = zeta_sorted(end) - zeta_sorted(1);
            
            total_gp_size = 0;
            for pair_idx = 1:length(obj.network_pairs)
                k = obj.network_pairs{pair_idx}(1);
                l = obj.network_pairs{pair_idx}(2);
                pair_key = sprintf('%d_%d', k, l);
                if obj.f_gp_values.isKey(pair_key)
                    f_vals = obj.f_gp_values(pair_key);
                    total_gp_size = total_gp_size + length(f_vals);
                end
            end
            
            if total_gp_size > 0
                all_gp_values = zeros(total_gp_size, 1);
                current_pos = 1;
                
                for pair_idx = 1:length(obj.network_pairs)
                    k = obj.network_pairs{pair_idx}(1);
                    l = obj.network_pairs{pair_idx}(2);
                    pair_key = sprintf('%d_%d', k, l);
                    if obj.f_gp_values.isKey(pair_key)
                        f_vals = obj.f_gp_values(pair_key);
                        n_vals = length(f_vals);
                        all_gp_values(current_pos:current_pos+n_vals-1) = f_vals(:);
                        current_pos = current_pos + n_vals;
                    end
                end
                
                if any(isnan(all_gp_values)) || any(isinf(all_gp_values))
                    warning('Detected NaN or Inf in GP values');
                    all_gp_values = all_gp_values(~isnan(all_gp_values) & ~isinf(all_gp_values));
                end
                
                gp_sorted = sort(all_gp_values);
                n = length(gp_sorted);
                
                obj.monitoring_history.gp_values.min(idx) = gp_sorted(1);
                obj.monitoring_history.gp_values.max(idx) = gp_sorted(end);
                obj.monitoring_history.gp_values.mean(idx) = mean(all_gp_values);
                obj.monitoring_history.gp_values.median(idx) = gp_sorted(ceil(n/2));
                obj.monitoring_history.gp_values.std(idx) = std(all_gp_values);
                obj.monitoring_history.gp_values.q25(idx) = gp_sorted(ceil(n*0.25));
                obj.monitoring_history.gp_values.q75(idx) = gp_sorted(ceil(n*0.75));
                obj.monitoring_history.gp_values.range(idx) = gp_sorted(end) - gp_sorted(1);
            end
            
            sigma_f2_vec = obj.sigma_f2(:);
            sigma_f2_vec = sigma_f2_vec(sigma_f2_vec > 0);
            
            if ~isempty(sigma_f2_vec)
                sigma_f2_sorted = sort(sigma_f2_vec);
                n = length(sigma_f2_sorted);
                obj.monitoring_history.gp_hyperparams.sigma_f2_min(idx) = sigma_f2_sorted(1);
                obj.monitoring_history.gp_hyperparams.sigma_f2_max(idx) = sigma_f2_sorted(end);
                obj.monitoring_history.gp_hyperparams.sigma_f2_mean(idx) = mean(sigma_f2_vec);
                obj.monitoring_history.gp_hyperparams.sigma_f2_median(idx) = sigma_f2_sorted(ceil(n/2));
                obj.monitoring_history.gp_hyperparams.sigma_f2_std(idx) = std(sigma_f2_vec);
            end
            
            ell_vec = obj.lengthscale(:);
            ell_vec = ell_vec(ell_vec > 0);
            
            if ~isempty(ell_vec)
                ell_sorted = sort(ell_vec);
                n = length(ell_sorted);
                obj.monitoring_history.gp_hyperparams.lengthscale_min(idx) = ell_sorted(1);
                obj.monitoring_history.gp_hyperparams.lengthscale_max(idx) = ell_sorted(end);
                obj.monitoring_history.gp_hyperparams.lengthscale_mean(idx) = mean(ell_vec);
                obj.monitoring_history.gp_hyperparams.lengthscale_median(idx) = ell_sorted(ceil(n/2));
                obj.monitoring_history.gp_hyperparams.lengthscale_std(idx) = std(ell_vec);
            end
            
            obj.monitoring_history.gp_hyperparams.sigma_weak2(idx) = obj.sigma_weak2;
            obj.monitoring_history.gp_hyperparams.sigma_alpha2(idx) = obj.sigma_alpha2;
            obj.monitoring_history.gp_hyperparams.sigma_zeta2(idx) = obj.sigma_zeta2;
        end
        
        function displayMonitoringSummary(obj, iter)
            % Display monitoring summary at specified iteration
            if ~isfield(obj.monitoring_history, 'iterations') || isempty(obj.monitoring_history.iterations)
                return;
            end
            
            idx = length(obj.monitoring_history.iterations);
            
            fprintf('\n┌────────────────────────────────────────────────────────┐\n');
            fprintf('│ Parameter Monitoring Report [Iteration %d]\n', iter);
            fprintf('└────────────────────────────────────────────────────────┘\n\n');
            
            if isfield(obj.monitoring_history, 'gamma_kl') && length(obj.monitoring_history.gamma_kl.mean) >= idx
                fprintf('【Network Pair Baselines gamma_kl】\n');
                fprintf('  Range: [%.3f, %.3f]  Span: %.3f\n', ...
                    obj.monitoring_history.gamma_kl.min(idx), ...
                    obj.monitoring_history.gamma_kl.max(idx), ...
                    obj.monitoring_history.gamma_kl.range(idx));
                fprintf('  Mean: %.3f  Median: %.3f  Std: %.3f\n', ...
                    obj.monitoring_history.gamma_kl.mean(idx), ...
                    obj.monitoring_history.gamma_kl.median(idx), ...
                    obj.monitoring_history.gamma_kl.std(idx));
                fprintf('  Quartiles: Q1=%.3f, Q3=%.3f\n\n', ...
                    obj.monitoring_history.gamma_kl.q25(idx), ...
                    obj.monitoring_history.gamma_kl.q75(idx));
            end
            
            if isfield(obj.monitoring_history, 'alpha_kl') && length(obj.monitoring_history.alpha_kl.mean) >= idx
                fprintf('【Network-specific Baseline Connectivity alpha_kl】\n');
                fprintf('  Range: [%.3f, %.3f]  Span: %.3f\n', ...
                    obj.monitoring_history.alpha_kl.min(idx), ...
                    obj.monitoring_history.alpha_kl.max(idx), ...
                    obj.monitoring_history.alpha_kl.range(idx));
                fprintf('  Mean: %.3f  Median: %.3f  Std: %.3f\n', ...
                    obj.monitoring_history.alpha_kl.mean(idx), ...
                    obj.monitoring_history.alpha_kl.median(idx), ...
                    obj.monitoring_history.alpha_kl.std(idx));
                fprintf('  Quartiles: Q1=%.3f, Q3=%.3f\n\n', ...
                    obj.monitoring_history.alpha_kl.q25(idx), ...
                    obj.monitoring_history.alpha_kl.q75(idx));
            end
            
            if isfield(obj.monitoring_history, 'eta_ij') && length(obj.monitoring_history.eta_ij.mean) >= idx
                fprintf('【Connection-specific Effects eta_ij】\n');
                fprintf('  Range: [%.3f, %.3f]  Span: %.3f\n', ...
                    obj.monitoring_history.eta_ij.min(idx), ...
                    obj.monitoring_history.eta_ij.max(idx), ...
                    obj.monitoring_history.eta_ij.range(idx));
                fprintf('  Mean: %.3f  Median: %.3f  Std: %.3f\n', ...
                    obj.monitoring_history.eta_ij.mean(idx), ...
                    obj.monitoring_history.eta_ij.median(idx), ...
                    obj.monitoring_history.eta_ij.std(idx));
                fprintf('  Quartiles: Q1=%.3f, Q3=%.3f\n\n', ...
                    obj.monitoring_history.eta_ij.q25(idx), ...
                    obj.monitoring_history.eta_ij.q75(idx));
            end
            
            if isfield(obj.monitoring_history, 'zeta_s') && length(obj.monitoring_history.zeta_s.mean) >= idx
                fprintf('【Subject-specific Effects zeta_s】\n');
                fprintf('  Range: [%.3f, %.3f]  Span: %.3f\n', ...
                    obj.monitoring_history.zeta_s.min(idx), ...
                    obj.monitoring_history.zeta_s.max(idx), ...
                    obj.monitoring_history.zeta_s.range(idx));
                fprintf('  Mean: %.3f  Median: %.3f  Std: %.3f\n', ...
                    obj.monitoring_history.zeta_s.mean(idx), ...
                    obj.monitoring_history.zeta_s.median(idx), ...
                    obj.monitoring_history.zeta_s.std(idx));
                fprintf('  Quartiles: Q1=%.3f, Q3=%.3f\n\n', ...
                    obj.monitoring_history.zeta_s.q25(idx), ...
                    obj.monitoring_history.zeta_s.q75(idx));
            end
            
            if isfield(obj.monitoring_history, 'gp_values') && length(obj.monitoring_history.gp_values.mean) >= idx
                fprintf('【GP Function Values】\n');
                fprintf('  Range: [%.3f, %.3f]  Span: %.3f\n', ...
                    obj.monitoring_history.gp_values.min(idx), ...
                    obj.monitoring_history.gp_values.max(idx), ...
                    obj.monitoring_history.gp_values.range(idx));
                fprintf('  Mean: %.3f  Median: %.3f  Std: %.3f\n', ...
                    obj.monitoring_history.gp_values.mean(idx), ...
                    obj.monitoring_history.gp_values.median(idx), ...
                    obj.monitoring_history.gp_values.std(idx));
                fprintf('  Quartiles: Q1=%.3f, Q3=%.3f\n\n', ...
                    obj.monitoring_history.gp_values.q25(idx), ...
                    obj.monitoring_history.gp_values.q75(idx));
            end
            
            if isfield(obj.monitoring_history, 'gp_hyperparams')
                fprintf('【GP Hyperparameters】\n');
                if length(obj.monitoring_history.gp_hyperparams.sigma_f2_mean) >= idx
                    fprintf('  σ²_f (amplitude): mean=%.4f, range=[%.4f, %.4f]\n', ...
                        obj.monitoring_history.gp_hyperparams.sigma_f2_mean(idx), ...
                        obj.monitoring_history.gp_hyperparams.sigma_f2_min(idx), ...
                        obj.monitoring_history.gp_hyperparams.sigma_f2_max(idx));
                end
                if length(obj.monitoring_history.gp_hyperparams.lengthscale_mean) >= idx
                    fprintf('  ℓ (lengthscale): mean=%.4f, range=[%.4f, %.4f]\n', ...
                        obj.monitoring_history.gp_hyperparams.lengthscale_mean(idx), ...
                        obj.monitoring_history.gp_hyperparams.lengthscale_min(idx), ...
                        obj.monitoring_history.gp_hyperparams.lengthscale_max(idx));
                end
                if length(obj.monitoring_history.gp_hyperparams.sigma_weak2) >= idx
                    fprintf('  σ²_weak: %.4f\n', obj.monitoring_history.gp_hyperparams.sigma_weak2(idx));
                end
                if length(obj.monitoring_history.gp_hyperparams.sigma_alpha2) >= idx
                    fprintf('  σ²_α: %.4f\n', obj.monitoring_history.gp_hyperparams.sigma_alpha2(idx));
                end
            end
            
            % Add diagnostic analysis for compensation effects
            if isfield(obj.monitoring_history, 'gamma_kl') && ...
               isfield(obj.monitoring_history, 'eta_ij') && ...
               isfield(obj.monitoring_history, 'zeta_s') && ...
               length(obj.monitoring_history.gamma_kl.mean) >= idx
                fprintf('\n【Compensation Diagnostic】\n');
                fprintf('  logit(π) Components:\n');
                fprintf('    γ_kl mean: %+.3f\n', obj.monitoring_history.gamma_kl.mean(idx));
                fprintf('    η_ij mean: %+.3f\n', obj.monitoring_history.eta_ij.mean(idx));
                fprintf('    ζ_s  mean: %+.3f\n', obj.monitoring_history.zeta_s.mean(idx));
                fprintf('    Sum:       %+.3f\n', ...
                    obj.monitoring_history.gamma_kl.mean(idx) + ...
                    obj.monitoring_history.eta_ij.mean(idx) + ...
                    obj.monitoring_history.zeta_s.mean(idx));
                
                % Track changes over time if multiple monitoring points exist
                if idx > 1
                    delta_gamma = obj.monitoring_history.gamma_kl.mean(idx) - obj.monitoring_history.gamma_kl.mean(1);
                    delta_eta = obj.monitoring_history.eta_ij.mean(idx) - obj.monitoring_history.eta_ij.mean(1);
                    delta_zeta = obj.monitoring_history.zeta_s.mean(idx) - obj.monitoring_history.zeta_s.mean(1);
                    delta_sum = delta_gamma + delta_eta + delta_zeta;
                    
                    fprintf('  Changes from first monitoring point:\n');
                    fprintf('    Δγ_kl: %+.3f\n', delta_gamma);
                    fprintf('    Δη_ij: %+.3f\n', delta_eta);
                    fprintf('    Δζ_s:  %+.3f\n', delta_zeta);
                    fprintf('    Total drift: %+.3f\n', delta_sum);
                    
                    if abs(delta_gamma) > 0.1
                        compensation_pct = 100 * (1 - abs(delta_sum) / abs(delta_gamma));
                        fprintf('  Compensation rate: %.1f%%\n', compensation_pct);
                    end
                end
            end
            
            fprintf('\n');
        end
        
        %% HELPER METHODS
        
        function K = matern32Kernel(obj, x1, x2, sigma_f_sq, ell)
            % Matérn-3/2 kernel computation
            if isscalar(x1)
                x1 = x1(:);
            end
            if isscalar(x2)
                x2 = x2(:);
            end
            
            x1 = x1(:);
            x2 = x2(:)';
            
            dist = abs(bsxfun(@minus, x1, x2));
            sqrt3_dist_over_ell = sqrt(3) * dist / max(ell, 1e-6);
            K = sigma_f_sq * (1 + sqrt3_dist_over_ell) .* exp(-sqrt3_dist_over_ell);
        end
        
        function K_reg = regularizeMatrix(obj, K)
            % Matrix regularization for numerical stability
            cond_num = cond(K);
            
            if cond_num > obj.max_condition_number
                jitter = trace(K) / size(K, 1) * obj.numerical_jitter * ...
                    max(1, cond_num / obj.max_condition_number);
                K_reg = K + jitter * eye(size(K));
            else
                K_reg = K + obj.numerical_jitter * eye(size(K));
            end
        end
    end
end