classdef CompetingMethods
    % FINAL FIXED VERSION: Resolved all detection rate issues
    
    methods (Static)
        %% ========== Method 1: Hierarchical Linear (FIXED) ==========
        function [w_pred, probs, results] = hierarchicalLinearModel(z_data, x_data, network_assign, varargin)
            p = inputParser;
            addParameter(p, 'target_rate', 0.40);
            addParameter(p, 'verbose', false);   % show deprecated target_rate diagnostics
            parse(p, varargin{:});
            
            [S, N, ~] = size(z_data);
            
            fprintf('=== Method 1: Hierarchical Linear (FIXED) ===\n');
            
            network_assign = network_assign(:);
            K = max(network_assign);
            
            network_pairs = [];
            for k = 1:K
                for l = k:K
                    network_pairs = [network_pairs; k, l];
                end
            end
            num_pairs = size(network_pairs, 1);
            
            % Prepare data. Store the (i,j,s) index for every table row so that
            % model residuals can be mapped back to individual connections.
            n_rows = (N*(N-1)/2) * S;
            Zcol    = zeros(n_rows, 1);
            Xcol    = zeros(n_rows, 1);
            Paircol = zeros(n_rows, 1);
            Subjcol = zeros(n_rows, 1);
            row_ijs = zeros(n_rows, 3);   % [i, j, s] for each row
            r = 0;
            for i = 1:N
                for j = i+1:N
                    k = network_assign(i);
                    l = network_assign(j);
                    if k > l
                        temp = k; k = l; l = temp;
                    end
                    pair_id = find(network_pairs(:,1) == k & network_pairs(:,2) == l);

                    for s = 1:S
                        r = r + 1;
                        Zcol(r)    = z_data(s, i, j);
                        Xcol(r)    = x_data(s, i, j);
                        Paircol(r) = pair_id;
                        Subjcol(r) = s;
                        row_ijs(r, :) = [i, j, s];
                    end
                end
            end

            data_table = table(Zcol, Xcol, categorical(Paircol), categorical(Subjcol), ...
                'VariableNames', {'Z', 'X', 'NetworkPair', 'Subject'});

            probs = zeros(N, N, S);
            try
                lme = fitlme(data_table, 'Z ~ NetworkPair + X:NetworkPair + (1 + X | Subject)', ...
                    'FitMethod', 'REML', 'DummyVarCoding', 'effects');

                % Connection-level score: goodness of fit of each connection to
                % the fitted linear model. A coupled connection follows
                % alpha_kl + beta_kl * x (small residual); an uncoupled
                % connection is noise unrelated to x (large residual). We score
                % by the negative squared residual so that a better fit -> higher
                % coupling score. fitted(lme) returns conditional fitted values
                % (including subject random effects) in data_table row order.
                z_fit = fitted(lme);
                resid = data_table.Z - z_fit;
                score_vec = -(resid .^ 2);

                for rr = 1:n_rows
                    ii = row_ijs(rr, 1);
                    jj = row_ijs(rr, 2);
                    ss = row_ijs(rr, 3);
                    probs(ii, jj, ss) = score_vec(rr);
                    probs(jj, ii, ss) = score_vec(rr);
                end

                results.success = true;
                results.lme = lme;

            catch ME
                warning(ME.identifier, 'Mixed-effects fitting failed: %s', ME.message);
                % Near-constant fallback so downstream evaluation yields AUC ~ 0.5.
                % Seeded so that even the failure path is reproducible; this
                % branch does not fire on the Section 3.1 grid.
                s_fallback = rng(); rng(20260810, 'twister');
                probs = 1e-6 * randn(N, N, S);
                rng(s_fallback);
                results.success = false;
                results.error = ME.message;
            end

            % Raw connection-level scores retained for threshold-free evaluation
            results.scores = probs;

            % Fixed-rate thresholding retained for backward compatibility.
            % Threshold is computed over upper-triangle connections only.
            ut = triu(true(N), 1);
            all_scores = zeros(N*(N-1)/2 * S, 1);
            pos = 0;
            for s = 1:S
                slice = probs(:, :, s);
                vals = slice(ut);
                all_scores(pos + (1:numel(vals))) = vals;
                pos = pos + numel(vals);
            end
            tau = quantile(all_scores, 1 - p.Results.target_rate);
            w_pred = double(probs > tau);
            results.threshold = tau;

            % Squashed [0,1] output for backward compatibility (monotonic in the
            % raw score, so it does not affect rank-based AUC/AUPRC).
            smin = min(probs(:));
            smax = max(probs(:));
            probs = (probs - smin) / (smax - smin + eps);
            probs = max(0.01, min(0.99, probs));

            results.method = 'Method 1: Hierarchical Linear';
            actual_rate = mean(w_pred(:));
            if p.Results.verbose
                % Deprecated target_rate diagnostic. Retained for backward
                % compatibility only; scoring is threshold-free via
                % evaluateThresholdFree, which ignores w_pred entirely.
                fprintf('  Detection: %.1f%% (target: %.1f%%, error: %.1f%%)\n', ...
                    actual_rate*100, p.Results.target_rate*100, ...
                    abs(actual_rate - p.Results.target_rate)*100);
            end
            fprintf('  Done.\n\n');
        end
        
        %% ========== Method 2: Empirical Bayes (ALREADY GOOD) ==========
        function [w_pred, probs, results] = empiricalBayesShrinkage(z_data, x_data, varargin)
            p = inputParser;
            addParameter(p, 'lambda', 0.6);
            addParameter(p, 'target_rate', 0.40);
            addParameter(p, 'calibration_scale', 4.0);
            addParameter(p, 'verbose', false);   % show deprecated target_rate diagnostics
            parse(p, varargin{:});
            
            [S, N, ~] = size(z_data);
            lambda = p.Results.lambda;
            
            fprintf('=== Method 2: Empirical Bayes (FIXED) ===\n');
            
            w_pred = zeros(N, N, S);
            probs = zeros(N, N, S);

            % --- Precondition: this method scores each connection by the
            % across-SUBJECT Spearman correlation between SC and FC, so it is
            % only defined when SC varies across subjects. On a benchmark with a
            % single group-level SC, every connection trips the std(x)<1e-6 guard
            % below, all scores stay at zero, and the score vector is constant --
            % which yields an AUC of exactly 0.5 from ties alone. That is
            % inapplicability, not chance-level performance, so return NaN and
            % say so rather than emitting a number that looks like a result.
            ut_pre = triu(true(N), 1);
            sd_x = squeeze(std(double(x_data), 0, 1));      % [N,N] across subjects
            n_varying = sum(sd_x(ut_pre) > 1e-6);
            if n_varying == 0
                fprintf(2, ['  NOT APPLICABLE: SC does not vary across subjects ' ...
                            '(0 of %d connections).\n'], sum(ut_pre(:)));
                fprintf(2, '  Method 2 requires subject-specific SC; returning NaN.\n');
                probs  = nan(N, N, S);
                w_pred = nan(N, N, S);
                results = struct('method', 'Method 2: Empirical Bayes', ...
                                 'applicable', false, ...
                                 'reason', 'SC constant across subjects', ...
                                 'n_varying_connections', 0, ...
                                 'scores', probs);
                fprintf('  Done.\n\n');
                return;
            end
            
            % Stage 1: Population-level shrinkage
            z_ij = zeros(N, N);
            for i = 1:N
                for j = i+1:N
                    z_vec = squeeze(z_data(:, i, j));
                    x_vec = squeeze(x_data(:, i, j));
                    
                    if std(z_vec) < 1e-6 || std(x_vec) < 1e-6
                        continue;
                    end
                    
                    rho = corr(x_vec, z_vec, 'Type', 'Spearman');
                    rho = max(-0.9999, min(0.9999, rho));
                    z_ij(i, j) = atanh(rho);
                    z_ij(j, i) = z_ij(i, j);
                end
            end
            
            z_vec_all = z_ij(triu(true(N), 1));
            mu_0 = mean(z_vec_all);
            sigma_z_sq = 1 / (S - 3);
            tau_0_sq = max(var(z_vec_all) - sigma_z_sq, 0.01);
            
            B = tau_0_sq / (tau_0_sq + sigma_z_sq);
            z_tilde = B * z_ij + (1 - B) * mu_0;
            Var_post = B * sigma_z_sq;
            
            fprintf('  Shrinkage: B=%.3f\n', B);
            
            % Stage 2: Jackknife influence
            I_ijs = zeros(N, N, S);
            
            for i = 1:N
                for j = i+1:N
                    z_vec = squeeze(z_data(:, i, j));
                    x_vec = squeeze(x_data(:, i, j));
                    
                    if std(z_vec) < 1e-6 || std(x_vec) < 1e-6
                        continue;
                    end
                    
                    rho_minus_s = zeros(S, 1);
                    for s = 1:S
                        idx = setdiff(1:S, s);
                        if length(idx) >= 3
                            rho_loo = corr(x_vec(idx), z_vec(idx), 'Type', 'Spearman');
                            rho_loo = max(-0.9999, min(0.9999, rho_loo));
                            rho_minus_s(s) = atanh(rho_loo);
                        else
                            rho_minus_s(s) = z_ij(i, j);
                        end
                    end
                    
                    for s = 1:S
                        I_ijs(i, j, s) = z_ij(i, j) - rho_minus_s(s);
                        I_ijs(j, i, s) = I_ijs(i, j, s);
                    end
                    
                    rho_bar = mean(rho_minus_s);
                    SE_jack = sqrt((S-1)/S * sum((rho_minus_s - rho_bar).^2));
                    
                    if SE_jack > 1e-10
                        I_ijs(i, j, :) = I_ijs(i, j, :) / SE_jack;
                        I_ijs(j, i, :) = I_ijs(i, j, :);
                    end
                end
            end
            
            % Stage 3: Score-based thresholding
            all_scores = [];
            
            for i = 1:N
                for j = i+1:N
                    for s = 1:S
                        z_hat = z_tilde(i, j) + lambda * I_ijs(i, j, s) * sqrt(Var_post);
                        
                        probs(i, j, s) = z_hat;  % Use raw score
                        probs(j, i, s) = z_hat;
                        all_scores = [all_scores; z_hat];
                    end
                end
            end
            
            % Quantile-based threshold
            tau = quantile(all_scores, 1 - p.Results.target_rate);
            
            if p.Results.verbose
                fprintf('  Score threshold: %.3f (targeting %.1f%%)\n', ...
                    tau, p.Results.target_rate * 100);
            end
            
            w_pred = double(probs > tau);

            % Raw connection-level scores retained for threshold-free evaluation
            results.scores = probs;

            % Convert to probabilities for output
            probs = 1 ./ (1 + exp(-p.Results.calibration_scale * probs));
            probs = max(0.01, min(0.99, probs));
            
            results.method = 'Method 2: Empirical Bayes';
            results.mu_0 = mu_0;
            results.tau_0_sq = tau_0_sq;
            results.B = B;
            results.threshold = tau;
            results.applicable = true;
            results.n_varying_connections = n_varying;
            
            actual_rate = mean(w_pred(:));
            if p.Results.verbose
                fprintf('  Detection: %.1f%% (target: %.1f%%, error: %.1f%%)\n', ...
                    actual_rate*100, p.Results.target_rate*100, ...
                    abs(actual_rate - p.Results.target_rate)*100);
            end
            fprintf('  Done.\n\n');
        end
        
        %% ========== Method 3: Network Permutation (FIXED) ==========
        function [w_pred, probs, results] = networkStratifiedPermutation(z_data, x_data, network_assign, varargin)
            p = inputParser;
            addParameter(p, 'n_perm', 1000);
            addParameter(p, 'alpha', 0.20);
            addParameter(p, 'target_rate', 0.40);
            addParameter(p, 'verbose', false);   % show deprecated target_rate diagnostics
            addParameter(p, 'seed', 20260810);   % fixed by default; [] = use ambient RNG
            parse(p, varargin{:});

            % REPRODUCIBILITY. This method draws B = n_perm permutations per
            % connection (randperm at the inner loop below). Without a fixed
            % seed the reported AUC drifts between runs -- observed drift up to
            % 2e-4 across the Section 3.1 grid, which is immaterial to any
            % conclusion but leaves the published table not bit-reproducible.
            % The seed is restored on exit so that calling this method does not
            % perturb the RNG stream seen by anything else in the pipeline.
            rng_state_on_entry = [];
            if ~isempty(p.Results.seed)
                rng_state_on_entry = rng();
                rng(p.Results.seed, 'twister');
                cleanupRNG = onCleanup(@() rng(rng_state_on_entry)); %#ok<NASGU>
            end
            
            [S, N, ~] = size(z_data);
            B = p.Results.n_perm;
            
            fprintf('=== Method 3: Network Permutation (FIXED) ===\n');

            % --- Precondition: like Method 2, this permutes SC across subjects
            % within each connection, so it requires subject-specific SC. With a
            % single group-level SC every connection is skipped, p_values_all is
            % empty (the '0 / 0 (NaN%)' symptom), scores stay constant at zero,
            % and AUC comes out at exactly 0.5 from ties. Report inapplicability
            % rather than a spurious chance-level score.
            ut_pre = triu(true(N), 1);
            sd_x = squeeze(std(double(x_data), 0, 1));      % [N,N] across subjects
            n_varying = sum(sd_x(ut_pre) > 1e-6);
            if n_varying == 0
                fprintf(2, ['  NOT APPLICABLE: SC does not vary across subjects ' ...
                            '(0 of %d connections).\n'], sum(ut_pre(:)));
                fprintf(2, '  Method 3 requires subject-specific SC; returning NaN.\n');
                probs  = nan(N, N, S);
                w_pred = nan(N, N, S);
                results = struct('method', 'Method 3: Network Permutation', ...
                                 'applicable', false, ...
                                 'reason', 'SC constant across subjects', ...
                                 'n_varying_connections', 0, ...
                                 'scores', probs);
                fprintf('  Done.\n\n');
                return;
            end
            
            network_assign = network_assign(:);
            K = max(network_assign);
            
            network_pairs = [];
            for k = 1:K
                for l = k:K
                    network_pairs = [network_pairs; k, l];
                end
            end
            num_pairs = size(network_pairs, 1);
            
            w_pred = zeros(N, N, S);
            probs = zeros(N, N, S);
            
            % Permutation tests
            p_values_all = [];
            conn_info = [];
            
            for pair_idx = 1:num_pairs
                k = network_pairs(pair_idx, 1);
                l = network_pairs(pair_idx, 2);
                
                E_kl = [];
                for i = 1:N
                    for j = i+1:N
                        if (network_assign(i) == k && network_assign(j) == l) || ...
                           (network_assign(i) == l && network_assign(j) == k)
                            E_kl = [E_kl; i, j];
                        end
                    end
                end
                
                if isempty(E_kl)
                    continue;
                end
                
                for conn_idx = 1:size(E_kl, 1)
                    i = E_kl(conn_idx, 1);
                    j = E_kl(conn_idx, 2);
                    
                    z_vec = squeeze(z_data(:, i, j));
                    x_vec = squeeze(x_data(:, i, j));
                    
                    if std(z_vec) < 1e-6 || std(x_vec) < 1e-6
                        continue;
                    end
                    
                    r_ij = corr(x_vec, z_vec, 'Type', 'Spearman');
                    T_ij = abs(r_ij);
                    
                    T_perm = zeros(B, 1);
                    for b = 1:B
                        x_perm = x_vec(randperm(S));
                        r_perm = corr(x_perm, z_vec, 'Type', 'Spearman');
                        T_perm(b) = abs(r_perm);
                    end
                    
                    p_val = (1 + sum(T_perm >= T_ij)) / (B + 1);
                    p_values_all = [p_values_all; p_val];
                    conn_info = [conn_info; i, j, pair_idx, T_ij, r_ij];
                end
            end
            
            % Identify significant connections
            significant = p_values_all < p.Results.alpha;
            
            if isempty(p_values_all)
                % Should be unreachable given the precondition check above, but
                % a partial skip (some connections degenerate) must not divide
                % by zero and print '0 / 0 (NaN%)'.
                fprintf(2, '  Significant: 0 / 0 - no connection yielded a test statistic.\n');
                probs  = nan(N, N, S);
                w_pred = nan(N, N, S);
                results = struct('method', 'Method 3: Network Permutation', ...
                                 'applicable', false, ...
                                 'reason', 'no testable connections', ...
                                 'n_varying_connections', n_varying, ...
                                 'scores', probs);
                fprintf('  Done.\n\n');
                return;
            end
            
            fprintf('  Significant: %d / %d (%.1f%%)\n', ...
                sum(significant), length(significant), ...
                sum(significant)/length(significant)*100);
            
            % Compute scores (rank-based)
            all_scores = [];
            
            for conn_idx = 1:size(conn_info, 1)
                i = conn_info(conn_idx, 1);
                j = conn_info(conn_idx, 2);
                r_ij = conn_info(conn_idx, 5);
                T_ij = conn_info(conn_idx, 4);
                is_sig = significant(conn_idx);
                
                z_vec = squeeze(z_data(:, i, j));
                x_vec = squeeze(x_data(:, i, j));
                
                % Jackknife
                T_minus_s = zeros(S, 1);
                for s = 1:S
                    idx = setdiff(1:S, s);
                    if length(idx) >= 3
                        r_loo = corr(x_vec(idx), z_vec(idx), 'Type', 'Spearman');
                        T_minus_s(s) = abs(r_loo);
                    else
                        T_minus_s(s) = T_ij;
                    end
                end
                
                I_ijs = T_ij - T_minus_s;
                
                for s = 1:S
                    % Simple additive score
                    score = T_ij + 0.5 * I_ijs(s);
                    
                    % Boost if significant
                    if is_sig
                        score = score + 0.3;
                    end
                    
                    probs(i, j, s) = score;
                    probs(j, i, s) = score;
                    all_scores = [all_scores; score];
                end
            end
            
            % Quantile-based threshold
            tau = quantile(all_scores, 1 - p.Results.target_rate);
            
            if p.Results.verbose
                fprintf('  Score threshold: %.3f (targeting %.1f%%)\n', ...
                    tau, p.Results.target_rate * 100);
            end
            
            w_pred = double(probs > tau);

            % Raw connection-level scores retained for threshold-free evaluation
            results.scores = probs;

            % Convert to probabilities
            probs = probs - min(probs(:));
            probs = probs / (max(probs(:)) + eps);
            probs = max(0.01, min(0.99, probs));
            
            results.method = 'Method 3: Permutation';
            results.threshold = tau;
            results.n_significant = sum(significant);
            results.applicable = true;
            results.n_varying_connections = n_varying;
            
            actual_rate = mean(w_pred(:));
            if p.Results.verbose
                fprintf('  Detection: %.1f%% (target: %.1f%%, error: %.1f%%)\n', ...
                    actual_rate*100, p.Results.target_rate*100, ...
                    abs(actual_rate - p.Results.target_rate)*100);
            end
            fprintf('  Done.\n\n');
        end
        
        %% ========== Method 4: Network Communicability (FIXED) ==========
        function [w_pred, probs, results] = networkCommunicability(z_data, x_data, varargin)
            p = inputParser;
            addParameter(p, 'target_rate', 0.40);
            addParameter(p, 'delta', 0.01);
            addParameter(p, 'verbose', false);   % show deprecated target_rate diagnostics
            parse(p, varargin{:});
            
            [S, N, ~] = size(z_data);
            delta = p.Results.delta;
            
            fprintf('=== Method 4: Communicability (FIXED) ===\n');
            
            w_pred = zeros(N, N, S);
            probs = zeros(N, N, S);
            
            C_all = zeros(N, N, S);
            beta_1_s = zeros(S, 1);
            R_squared_s = zeros(S, 1);
            
            for s = 1:S
                x_s = squeeze(x_data(s, :, :));
                
                A = exp(x_s);
                max_A = max(A(:));
                if max_A > 1e-10
                    A = A / max_A;
                end
                A = (A + A') / 2;
                
                try
                    [~, D, ~] = eig(A);
                    spectral_norm = max(abs(diag(D)));
                    
                    if spectral_norm < 1e-10
                        spectral_norm = 1e-10;
                    elseif spectral_norm > 100
                        spectral_norm = 100;
                    end
                    
                    A = A / spectral_norm;
                    [Q, Lambda] = eig(A);
                    Lambda_diag = diag(Lambda);
                    
                    max_lambda = max(abs(Lambda_diag));
                    if max_lambda > 10
                        A = A / max_lambda * 2;
                        [Q, Lambda] = eig(A);
                        Lambda_diag = diag(Lambda);
                    end
                    
                    Lambda_exp = exp(Lambda_diag);
                    C = Q * diag(Lambda_exp) * Q';
                    C = real(C);
                    C = (C + C') / 2;
                    C = max(C, 0);
                    C = C + 1e-6 * eye(N);
                    
                catch ME
                    C = A + eye(N);
                end
                
                C_all(:, :, s) = C;
                
                mask = triu(true(N), 1);
                z_vec = squeeze(z_data(s, :, :));
                z_vec = z_vec(mask);
                C_vec = log(C(mask) + delta);
                
                X_reg = [ones(length(C_vec), 1), C_vec];
                beta = X_reg \ z_vec;
                beta_1_s(s) = beta(2);
                
                % Calculate R-squared
                z_pred_vec = X_reg * beta;
                SS_res = sum((z_vec - z_pred_vec).^2);
                SS_tot = sum((z_vec - mean(z_vec)).^2);
                R_squared_s(s) = 1 - SS_res / (SS_tot + eps);

                % Connection-level score: negative squared residual of each edge
                % against the per-subject communicability regression. A coupled
                % edge follows z ~ log(C) (small residual); an uncoupled edge
                % does not (large residual). find(mask) enumerates the same
                % upper-triangle entries, in the same order, as z_vec = A(mask).
                resid_vec = z_vec - z_pred_vec;
                [edge_i, edge_j] = find(mask);
                for e = 1:numel(edge_i)
                    ii = edge_i(e); jj = edge_j(e);
                    probs(ii, jj, s) = -(resid_vec(e))^2;
                    probs(jj, ii, s) = -(resid_vec(e))^2;
                end
            end
            
            fprintf('  β₁(s) range: [%.3f, %.3f]\n', min(beta_1_s), max(beta_1_s));
            fprintf('  R² range: [%.3f, %.3f]\n', min(R_squared_s), max(R_squared_s));
            
            % Raw connection-level scores retained for threshold-free evaluation
            results.scores = probs;

            % Fixed-rate thresholding retained for backward compatibility.
            % Threshold is computed over upper-triangle connections only.
            ut = triu(true(N), 1);
            all_scores = zeros(N*(N-1)/2 * S, 1);
            pos = 0;
            for s = 1:S
                slice = probs(:, :, s);
                vals = slice(ut);
                all_scores(pos + (1:numel(vals))) = vals;
                pos = pos + numel(vals);
            end
            tau = quantile(all_scores, 1 - p.Results.target_rate);

            if p.Results.verbose
                fprintf('  Score threshold: %.3f (targeting %.1f%%)\n', ...
                    tau, p.Results.target_rate * 100);
            end

            w_pred = double(probs > tau);

            % Squashed [0,1] output for backward compatibility (monotonic in the
            % raw score, so it does not affect rank-based AUC/AUPRC).
            smin = min(probs(:));
            smax = max(probs(:));
            probs = (probs - smin) / (smax - smin + eps);
            probs = max(0.01, min(0.99, probs));

            results.method = 'Method 4: Communicability';
            results.threshold = tau;
            results.beta_1_s = beta_1_s;
            results.R_squared_s = R_squared_s;
            
            actual_rate = mean(w_pred(:));
            if p.Results.verbose
                fprintf('  Detection: %.1f%% (target: %.1f%%, error: %.1f%%)\n', ...
                    actual_rate*100, p.Results.target_rate*100, ...
                    abs(actual_rate - p.Results.target_rate)*100);
            end
            fprintf('  Done.\n\n');
        end

        %% ========== Threshold-free evaluation ==========
        function metrics = evaluateThresholdFree(scores, w_true, varargin)
            % Threshold-free comparison of a method's connection-level scores
            % against ground-truth coupling. Evaluated over upper-triangle
            % connections (i < j) pooled across subjects.
            %
            %   scores  : N x N x S array of raw connection scores
            %             (higher = more likely coupled). Use results.scores.
            %   w_true  : N x N x S ground-truth coupling indicators (0/1).
            %   'target_fdr' (optional, default 0.10): FDR level at which the
            %             matched TPR (recall) is reported.
            %
            % Returns metrics.AUC, .AUPRC, .TPR_at_FDR, .target_fdr,
            % .n_pos, .n_neg, .base_rate.
            %
            % AUC is computed via the Mann-Whitney U statistic (rank-based,
            % exact, no toolbox dependency). AUPRC uses the average-precision
            % estimator. Monotonic transforms of the scores do not change AUC
            % or AUPRC, so squashed or raw scores give identical AUC.

            q = inputParser;
            addParameter(q, 'target_fdr', 0.10);
            parse(q, varargin{:});
            target_fdr = q.Results.target_fdr;

            [N, ~, S] = size(scores);

            % Align w_true to N x N x S. Data arrays in this codebase are stored
            % S x N x N (z_data(s,i,j)) whereas score arrays are N x N x S, so a
            % ground-truth array supplied in S x N x N layout is permuted here
            % rather than silently mismatched.
            if ~isequal(size(w_true), size(scores))
                if isequal(size(w_true), [S, N, N])
                    w_true = permute(w_true, [2, 3, 1]);
                else
                    error('evaluateThresholdFree:size', ...
                        ['w_true must be N x N x S (or S x N x N). ' ...
                         'Got %s; scores are %s.'], ...
                        mat2str(size(w_true)), mat2str(size(scores)));
                end
            end

            ut = triu(true(N), 1);

            sc = [];
            y  = [];
            for s = 1:S
                ss = scores(:, :, s);
                ww = w_true(:, :, s);
                sc = [sc; ss(ut)];
                y  = [y;  ww(ut)];
            end
            sc = sc(:);
            y  = double(y(:) > 0.5);

            ok = isfinite(sc) & isfinite(y);
            sc = sc(ok);
            y  = y(ok);

            n_pos = sum(y == 1);
            n_neg = sum(y == 0);

            metrics = struct();
            metrics.n_pos = n_pos;
            metrics.n_neg = n_neg;
            metrics.base_rate = n_pos / max(n_pos + n_neg, 1);
            metrics.target_fdr = target_fdr;

            if n_pos == 0 || n_neg == 0
                metrics.AUC = NaN;
                metrics.AUPRC = NaN;
                metrics.TPR_at_FDR = NaN;
                return;
            end

            % --- AUC via Mann-Whitney U (average ranks handle ties) ---
            ranks = CompetingMethods.tiedRanks(sc);
            metrics.AUC = (sum(ranks(y == 1)) - n_pos * (n_pos + 1) / 2) ...
                          / (n_pos * n_neg);

            % --- Precision-recall curve (scores sorted high -> low) ---
            % Tied scores must share a single operating point, so we keep only
            % the last index of each equal-score group before forming the curve;
            % otherwise precision/recall become order-dependent within ties.
            [s_sorted, order] = sort(sc, 'descend');
            y_sorted = y(order);
            tp = cumsum(y_sorted == 1);
            fp = cumsum(y_sorted == 0);

            is_group_end = [s_sorted(1:end-1) ~= s_sorted(2:end); true];
            tp_g = tp(is_group_end);
            fp_g = fp(is_group_end);
            precision = tp_g ./ max(tp_g + fp_g, 1);
            recall = tp_g / n_pos;

            % Average-precision estimator: sum_k (R_k - R_{k-1}) * P_k
            recall_prev = [0; recall(1:end-1)];
            metrics.AUPRC = sum((recall - recall_prev) .* precision);

            % --- TPR (recall) at a matched FDR = 1 - precision ---
            feasible = (1 - precision) <= target_fdr;
            if any(feasible)
                metrics.TPR_at_FDR = max(recall(feasible));
            else
                metrics.TPR_at_FDR = 0;
            end
        end

        function r = tiedRanks(x)
            % Average ranks of x (ascending), with ties assigned the mean of the
            % ranks they span. Equivalent to tiedrank() but toolbox-free.
            x = x(:);
            n = numel(x);
            [xs, idx] = sort(x, 'ascend');
            r_sorted = zeros(n, 1);
            i = 1;
            while i <= n
                j = i;
                while j < n && xs(j + 1) == xs(i)
                    j = j + 1;
                end
                r_sorted(i:j) = (i + j) / 2;
                i = j + 1;
            end
            r = zeros(n, 1);
            r(idx) = r_sorted;
        end
    end
end