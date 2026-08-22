classdef TestUtils
    %TESTUTILS testutility class - enhanced physiological version
    %   add simple features on top of originalphysiological features
    
    methods (Static)
        function SC = generateModularSC(n_regions, n_networks, varargin)
            %GENERATEMODULARSC generatemodular SC matrix - simple physiological version
            %   add corephysiological features: 
            %   1. distance dependence (exponential decay)
            %   2. long-tailed weight distribution (Gamma)
            %   3. Hubnodes (few high-degree nodes)
            
            p = inputParser;
            addParameter(p, 'within_strength', 1.0, @isnumeric);   
            addParameter(p, 'between_strength', 0.2, @isnumeric);  
            addParameter(p, 'add_noise', true, @islogical);
            addParameter(p, 'distance_decay', true, @islogical);  % new: distance decay
            addParameter(p, 'hub_nodes', true, @islogical);       % new: Hub node
            addParameter(p, 'normalize_method', 'row', ...
                @(x) ismember(x, {'eigenvalue', 'row', 'none'}));
            parse(p, varargin{:});
            
            within_str = p.Results.within_strength;
            between_str = p.Results.between_strength;
            add_noise = p.Results.add_noise;
            norm_method = p.Results.normalize_method;
            use_distance = p.Results.distance_decay;
            use_hubs = p.Results.hub_nodes;
            
            % computenetworksize
            regions_per_network = floor(n_regions / n_networks);
            remainder = mod(n_regions, n_networks);
            
            SC = zeros(n_regions);
            
            % networkboundary
            network_boundaries = zeros(n_networks + 1, 1);
            network_boundaries(1) = 1;
            for k = 1:n_networks
                extra = double(k <= remainder);
                network_boundaries(k+1) = network_boundaries(k) + ...
                    regions_per_network + extra;
            end
            
            %% physiological features1: spatial position (for distance dependence)
            if use_distance
                % assign a center position to each network
                network_centers = randn(n_networks, 3) * 50;  % 3Dspatial
                coords = zeros(n_regions, 3);
                
                for k = 1:n_networks
                    idx_k = network_boundaries(k):(network_boundaries(k+1)-1);
                    n_k = length(idx_k);
                    % within-networkbrain regionclustered around center
                    coords(idx_k, :) = network_centers(k, :) + randn(n_k, 3) * 12;
                end
                
                % computedistancematrix
                distance_matrix = zeros(n_regions);
                for i = 1:n_regions
                    for j = i+1:n_regions
                        d = norm(coords(i, :) - coords(j, :));
                        distance_matrix(i, j) = d;
                        distance_matrix(j, i) = d;
                    end
                end
            end
            
            % generateconnection
            for k = 1:n_networks
                idx_k = network_boundaries(k):(network_boundaries(k+1)-1);
                n_k = length(idx_k);
                
                % within-network connection
                if add_noise
                    % physiological features2: long-tailed weight distribution (Gamma instead of uniform)
                    SC_within = within_str * gamrnd(2, 0.5, n_k, n_k);
                else
                    SC_within = within_str * ones(n_k, n_k);
                end
                
                % apply distance decay
                if use_distance
                    for ii = 1:n_k
                        for jj = 1:n_k
                            i_global = idx_k(ii);
                            j_global = idx_k(jj);
                            if i_global ~= j_global
                                d = distance_matrix(i_global, j_global);
                                decay_factor = exp(-d / 25);  % decay scale=25
                                SC_within(ii, jj) = SC_within(ii, jj) * decay_factor;
                            end
                        end
                    end
                end
                
                SC_within(eye(n_k) == 1) = 0;
                SC(idx_k, idx_k) = SC_within;
                
                % between-network connection
                for l = (k+1):n_networks
                    idx_l = network_boundaries(l):(network_boundaries(l+1)-1);
                    n_l = length(idx_l);
                    
                    if add_noise
                        SC_between = between_str * gamrnd(2, 0.5, n_k, n_l);
                    else
                        SC_between = between_str * ones(n_k, n_l);
                    end
                    
                    % apply distance decay
                    if use_distance
                        for ii = 1:n_k
                            for jj = 1:n_l
                                i_global = idx_k(ii);
                                j_global = idx_l(jj);
                                d = distance_matrix(i_global, j_global);
                                decay_factor = exp(-d / 30);  % between-networkslower decay
                                SC_between(ii, jj) = SC_between(ii, jj) * decay_factor;
                            end
                        end
                    end
                    
                    SC(idx_k, idx_l) = SC_between;
                    SC(idx_l, idx_k) = SC_between';
                end
            end
            
            %% physiological features3: Hubnodes (1-2 per networkHub)
            if use_hubs
                for k = 1:n_networks
                    idx_k = network_boundaries(k):(network_boundaries(k+1)-1);
                    n_k = length(idx_k);
                    n_hubs = max(1, round(n_k * 0.1));  % 10%nodes asHub
                    
                    % randomselectHub
                    hub_local = randperm(n_k, n_hubs);
                    hub_global = idx_k(hub_local);
                    
                    % strengthen Hub connections (1.5x)
                    for h = hub_global
                        SC(h, :) = SC(h, :) * 1.5;
                        SC(:, h) = SC(:, h) * 1.5;
                        SC(h, h) = 0;
                    end
                end
            end
            
            % symmetrize
            SC = (SC + SC') / 2;
            SC(eye(n_regions) == 1) = 0;
            SC = max(SC, 0);
            
            % normalization strategy
            switch norm_method
                case 'eigenvalue'
                    eigenvalues = eig(SC);
                    lambda_max = max(abs(eigenvalues));
                    
                    if lambda_max < 1e-10
                        warning('SCmatrixalmost zero');
                        SC_normalized = SC;
                    else
                        SC_normalized = SC / lambda_max;
                    end
                    
                    fprintf('  SCnormalization (eigenvalue method):\n');
                    fprintf('    max eigenvalue: %.3f → 1.0\n', lambda_max);
                    
                case 'row'
                    row_sums = sum(SC, 2);
                    target_row_sum = 1.0;
                    
                    SC_normalized = zeros(size(SC));
                    for i = 1:n_regions
                        if row_sums(i) > 1e-10
                            SC_normalized(i, :) = SC(i, :) * ...
                                (target_row_sum / row_sums(i));
                        end
                    end
                    
                    fprintf('  SCnormalization (row-sum method):\n');
                    fprintf('    target row sum: %.3f\n', target_row_sum);
                    
                case 'none'
                    SC_normalized = SC;
                    fprintf('  SCunnormalized (rawvalue)\n');
            end
            
            SC = SC_normalized;
            SC = (SC + SC') / 2;
            SC(eye(n_regions) == 1) = 0;
            
            % statistical validation
            within_vals = [];
            between_vals = [];
            
            for k = 1:n_networks
                idx_k = network_boundaries(k):(network_boundaries(k+1)-1);
                
                for i = 1:length(idx_k)
                    for j = (i+1):length(idx_k)
                        within_vals = [within_vals; SC(idx_k(i), idx_k(j))];
                    end
                end
                
                for l = (k+1):n_networks
                    idx_l = network_boundaries(l):(network_boundaries(l+1)-1);
                    for i = 1:length(idx_k)
                        for j = 1:length(idx_l)
                            between_vals = [between_vals; SC(idx_k(i), idx_l(j))];
                        end
                    end
                end
            end
            
            fprintf('    within-network: %.4f ± %.4f\n', ...
                mean(within_vals), std(within_vals));
            fprintf('    between-network: %.4f ± %.4f\n', ...
                mean(between_vals), std(between_vals));
            fprintf('    contrast: %.2f:1\n', ...
                mean(within_vals) / mean(between_vals));
            fprintf('    row sum: %.3f ± %.3f\n', ...
                mean(sum(SC, 2)), std(sum(SC, 2)));
            
            % simple physiological validation
            if use_distance || use_hubs
                fprintf('  physiological features:\n');
                if use_distance
                    fprintf('    distance dependence (exponential decay)\n');
                end
                if use_hubs
                    degree = sum(SC > 0, 2);
                    fprintf('    Hub nodes (max degree=%d, meandegree=%.1f)\n', ...
                        max(degree), mean(degree));
                end
                
                % weight distribution skewness (manualcompute, avoid dependencyStatistics Toolbox)
                weights = SC(SC > 0);
                if length(weights) > 2
                    mean_w = mean(weights);
                    std_w = std(weights);
                    if std_w > 1e-10
                        skew = mean(((weights - mean_w) / std_w).^3);
                        fprintf('    long-tailed weight distribution (skewness=%.2f)\n', skew);
                    end
                end
            end
        end
        
        function G_range = computeSafeGRange(SC, lambda, tau)
            %COMPUTESAFEGRANGE computedynamically stableGvalue range
            %   based on linear stability analysis
            
            eigenvalues = eig(SC);
            lambda_max = max(abs(eigenvalues));
            
            % stability condition: G * lambda_max < lambda / tau
            % keep 20% safety margin
            G_max = 0.8 * lambda / (lambda_max * mean(tau));
            
            % recommended range: adjust to SC scale
            if lambda_max < 5
                % row sumnormalization case: SCvaluelarger, Grangesmaller
                G_range = [0.05, min(0.5, 0.8*G_max)];
            else
                % eigenvalue normalization case: SCvaluesmaller, needs largerG
                G_range = [0.2 * G_max, 0.9 * G_max];
            end
            
            fprintf('dynamical stability analysis:\n');
            fprintf('  SCmax eigenvalue: %.3f\n', lambda_max);
            fprintf('  recommended G range: [%.3f, %.3f]\n', G_range(1), G_range(2));
            fprintf('  criticalGvalue: %.3f\n', G_max / 0.8);
        end
        
        function network_assign = generateNetworkLabels(n_regions, n_networks)
            %GENERATENETWORKLABELS generatenetwork labels
            
            regions_per_network = floor(n_regions / n_networks);
            remainder = mod(n_regions, n_networks);
            
            network_assign = zeros(n_regions, 1);
            current_idx = 1;
            
            for k = 1:n_networks
                n_regions_in_network = regions_per_network + ...
                    double(k <= remainder);
                network_assign(current_idx:(current_idx + ...
                    n_regions_in_network - 1)) = k;
                current_idx = current_idx + n_regions_in_network;
            end
        end
        
        function [z_data, x_data, fc_empirical] = generateMultiSubjectBOLD(...
                SC, G, n_subjects, config)
            %GENERATEMULTISUBJECTBOLD generatemanysubjectBOLDdata
            
            n_regions = size(SC, 1);
            
            z_data = zeros(n_subjects, n_regions, n_regions);
            x_data = zeros(n_subjects, n_regions, n_regions);
            fc_empirical = zeros(n_subjects, n_regions, n_regions);
            
            % subjectinter-subject SC variability (small to preserve structure)
            SC_subject_variability = 0.08;
            
            fprintf('  generatesubjectspecificitydata...\n');
            
            for s = 1:n_subjects
                % subjectspecificitySC
                SC_multiplier = 1 + SC_subject_variability * ...
                    randn(n_regions, n_regions);
                SC_multiplier = (SC_multiplier + SC_multiplier') / 2;
                SC_multiplier = max(min(SC_multiplier, 1.2), 0.8);
                
                SC_subject = SC .* SC_multiplier;
                SC_subject = (SC_subject + SC_subject') / 2;
                SC_subject(eye(n_regions) == 1) = 0;
                SC_subject = max(SC_subject, 0);
                
                % preserve normalization property
                eigenvalues = eig(SC_subject);
                lambda_max_subject = max(abs(eigenvalues));
                if lambda_max_subject > 0
                    SC_subject = SC_subject / lambda_max_subject;
                end
                
                % log transform
                x_data(s, :, :) = log(SC_subject + 0.01);
                
                % subjectspecificityparameter
                %
                % REMOVED 2026-08-04: rng('shuffle')
                % This call sat inside the per-subject loop and reseeded the
                % generator from the system clock before every subject's noise
                % and time-constant draw. It discarded the rng(42) set at the
                % top of run_all_tests, so no physiological result was
                % reproducible across runs -- successive runs of the identical
                % script produced different values for all four tests, and a
                % marginal pass criterion in test 4 flipped between them.
                % The two rand() calls below now draw from the seeded stream.
                % Do not reinstate: two consecutive run_all_tests invocations
                % must produce bit-identical output (see RUN_ORDER.md §2).
                subject_noise = config.noise_std * (0.85 + 0.3 * rand());
                tau_perturbation = 0.9 + 0.2 * rand(n_regions, 1);
                
                % BOLDsimulation
                simulator = BOLDSimulator(SC_subject, G, ...
                    'T', config.T_simulation, ...
                    'TR', config.TR, ...
                    'noise_std', subject_noise, ...
                    'tau', tau_perturbation);
                
                simulator.simulate();
                
                % FCextract
                fc_mat = simulator.fc_matrix;
                fc_mat(~isfinite(fc_mat)) = 0;
                fc_mat(eye(n_regions) == 1) = 0;
                fc_mat = (fc_mat + fc_mat') / 2;
                fc_mat = max(min(fc_mat, 1), -1);
                
                % measurenoise
                measurement_noise = 0.02 * randn(n_regions, n_regions);
                measurement_noise = (measurement_noise + measurement_noise') / 2;
                measurement_noise(eye(n_regions) == 1) = 0;
                
                fc_mat = fc_mat + measurement_noise;
                fc_mat = max(min(fc_mat, 1), -1);
                
                fc_empirical(s, :, :) = fc_mat;
                
                % Fisher Ztransform
                fc_clipped = max(min(fc_mat, 0.9999), -0.9999);
                z_mat = atanh(fc_clipped);
                z_mat(~isfinite(z_mat)) = 0;
                
                z_data(s, :, :) = z_mat;
                
                if mod(s, max(1, floor(n_subjects/5))) == 0 || s == n_subjects
                    fprintf('    subject %d/%d done\n', s, n_subjects);
                end
            end
            
            fprintf('  dataquality validation...\n');
            fprintf('    z_data: [%.3f, %.3f]\n', ...
                min(z_data(:)), max(z_data(:)));
            fprintf('    x_data: [%.3f, %.3f]\n', ...
                min(x_data(:)), max(x_data(:)));
            fprintf('    fc: [%.3f, %.3f]\n', ...
                min(fc_empirical(:)), max(fc_empirical(:)));
        end
        
        function r = computeSCFCCorrelation(SC, FC)
            %COMPUTESCFCCORRELATION computeSC-FCcorrelation
            
            if size(SC, 1) ~= size(FC, 1)
                error('SCdoes not match FC dimension');
            end
            
            mask = triu(true(size(SC)), 1);
            sc_vec = SC(mask);
            fc_vec = abs(FC(mask));
            
            valid = isfinite(sc_vec) & isfinite(fc_vec);
            if sum(valid) < 10
                warning('valid datatoo few points');
                r = 0;
                return;
            end
            
            try
                r = corr(sc_vec(valid), fc_vec(valid));
                if ~isfinite(r)
                    r = 0;
                end
            catch
                r = 0;
            end
        end
        
        function sig_str = significanceString(p_value)
            %SIGNIFICANCESTRING significance markers
            
            if p_value < 0.001
                sig_str = '***';
            elseif p_value < 0.01
                sig_str = '**';
            elseif p_value < 0.05
                sig_str = '*';
            else
                sig_str = 'ns';
            end
        end

        function [mk_stat, p_value] = mannKendallTest(data)
            %MANNKENDALLTEST Mann-Kendalltrend test
            %   on the time-series datarowmonotonicitytrend test
            %   
            %   input parameters:
            %       data - observed valuevector
            %   
            %   output parameters:
            %       mk_stat - Mann-Kendall Sstatisticstandardizevalue
            %       p_value - two-sidedtestpvalue
            
            n = length(data);
            S = 0;
            
            % computeSstatistic
            % Ssum over pairs of sign(later - earlier)count
            for i = 1:n-1
                for j = i+1:n
                    S = S + sign(data(j) - data(i));
                end
            end
            
            % computeSvariance(assuming no ties)
            var_S = n * (n-1) * (2*n+5) / 18;
            
            % computestandardizeteststatistic
            % usecontinuity correction
            if S > 0
                mk_stat = (S - 1) / sqrt(var_S);
            elseif S < 0
                mk_stat = (S + 1) / sqrt(var_S);
            else
                mk_stat = 0;
            end
            
            % computetwo-sided p-value (standard normaldistribution)
            p_value = 2 * (1 - normcdf(abs(mk_stat)));
        end
        
        function str = boolString(bool_val)
            %BOOLSTRING convert boolean to stringindicates
            %   
            %   input parameters:
            %       bool_val - boolean or logicalvalue
            %   
            %   output parameters:
            %       str - format string: check = true, cross = false
            
            if bool_val
                str = '✓ Yes';
            else
                str = '✗ No';
            end
        end

        function ari = adjustedRandIndex(labels1, labels2)
            %ADJUSTEDRANDINDEX compute adjusted Rand index
            %   evaluate similarity of two clusterings, corrected for chance
            %   
            %   input parameters:
            %       labels1 - first clustering label vector
            %       labels2 - second clustering label vector
            %   
            %   output parameters:
            %       ari - adjusted Rand index, range[-1, 1]
            %             1indicatesperfect agreement, 0 = chance level
            
            % ensure input is a column vector
            labels1 = labels1(:);
            labels2 = labels2(:);
            
            if length(labels1) ~= length(labels2)
                error('both label vectors must have the same length');
            end
            
            n = length(labels1);
            
            % get uniquelabel
            unique1 = unique(labels1);
            unique2 = unique(labels2);
            
            k1 = length(unique1);
            k2 = length(unique2);
            
            % build contingency table
            contingency = zeros(k1, k2);
            for i = 1:k1
                for j = 1:k2
                    contingency(i, j) = sum(labels1 == unique1(i) & labels2 == unique2(j));
                end
            end
            
            % computemarginal sums
            sum_over_rows = sum(contingency, 2);
            sum_over_cols = sum(contingency, 1);
            
            % computecombinations C(n,2)
            sum_comb_c = sum(contingency(:).^2);
            sum_comb_a = sum(sum_over_rows.^2);
            sum_comb_b = sum(sum_over_cols.^2);
            
            % computeARIcomponents
            % use C(n,2) = n(n-1)/2 simplified form
            expected_index = sum_comb_a * sum_comb_b / (n^2);
            max_index = (sum_comb_a + sum_comb_b) / 2;
            index = sum_comb_c;
            
            % compute adjusted Rand index
            if max_index == expected_index
                ari = 0;
            else
                ari = (index - expected_index) / (max_index - expected_index);
            end
            
            % handle numerical stability
            if ~isfinite(ari)
                ari = 0;
            end
        end
        
        function saveFigureSafe(fig, filepath)
            %SAVEFIGURESAFE save a figure without risking the print handshake hang.
            %   Uses exportgraphics (does not go through the legacy print/saveas
            %   path that times out under -batch on macOS). Never throws: a failed
            %   figure save must not lose the numerical results of a test.
            try
                if ~(ishandle(fig) && isvalid(fig))
                    warning('TestUtils:saveFigureSafe', ...
                        'figure handle invalid, skipping save of %s', filepath);
                    return;
                end
                exportgraphics(fig, filepath, 'Resolution', 150);
                fprintf('  figure saved: %s\n', filepath);
            catch ME
                warning('TestUtils:saveFigureSafe', ...
                    'figure save skipped (%s): %s', filepath, ME.message);
            end
        end
        
    end
end