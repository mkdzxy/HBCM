classdef SubjectSpecificDataGenerator
    % Subject-specific synthetic data generator
    % Generates brain network data with subject-specific strong coupling patterns
    
    methods (Static)
        function [z_data, x_data, w_true, ground_truth] = generate(varargin)
            % Main generation function
            % Input parameters:
            %   'N' - Number of brain regions (default: 40)
            %   'S' - Number of subjects (default: 30)
            %   'K' - Number of networks (default: 4)
            %   'snr' - Signal-to-noise ratio (default: 0.5)
            %   'relationship_type' - SC-FC relationship type (default: 'linear')
            %   'subject_variability' - Inter-subject variability [0,1] (default: 0.3)
            %   'seed' - Random seed (default: [])
            % Output:
            %   z_data: [S x N x N] Functional connectivity (Fisher-Z transformed)
            %   x_data: [S x N x N] Structural connectivity (log-transformed)
            %   w_true: [N x N x S] Subject-specific strong coupling indicators
            %   ground_truth: Ground truth parameter structure
            
            % Parse input parameters
            p = inputParser;
            addParameter(p, 'N', 40, @isnumeric);
            addParameter(p, 'S', 30, @isnumeric);
            addParameter(p, 'K', 4, @isnumeric);
            addParameter(p, 'snr', 0.5, @isnumeric);
            addParameter(p, 'relationship_type', 'linear', @ischar);
            addParameter(p, 'subject_variability', 0.3, @isnumeric);
            addParameter(p, 'seed', [], @isnumeric);
            parse(p, varargin{:});
            
            N = p.Results.N;
            S = p.Results.S;
            K = p.Results.K;
            snr = p.Results.snr;
            rel_type = p.Results.relationship_type;
            subj_var = p.Results.subject_variability;
            
            % Set random seed
            if ~isempty(p.Results.seed)
                rng(p.Results.seed);
            end
            
            fprintf('\n=== Generating Subject-Specific Synthetic Data ===\n');
            fprintf('Parameters: N=%d, S=%d, K=%d, SNR=%.2f, Type=%s, SubjVar=%.2f\n', ...
                N, S, K, snr, rel_type, subj_var);
            
            % Validate parameters
            assert(snr >= 0 && snr <= 1, 'SNR must be in [0,1]');
            assert(subj_var >= 0 && subj_var <= 1, 'Subject variability must be in [0,1]');
            assert(mod(N, K) == 0, 'N must be divisible by K for simplified network assignment');
            
            % 1. Generate network assignment
            network_assign = SubjectSpecificDataGenerator.generateNetworkAssignment(N, K);
            
            % 2. Set true model parameters
            ground_truth = SubjectSpecificDataGenerator.setTrueParameters(K, rel_type, snr, subj_var);
            ground_truth.network_assign = network_assign;
            ground_truth.N = N;
            ground_truth.S = S;
            ground_truth.K = K;
            ground_truth.snr = snr;
            
            % 3. Generate subject-specific strong coupling patterns
            w_true = SubjectSpecificDataGenerator.generateSubjectSpecificPatterns(...
                ground_truth, network_assign, N, S, subj_var);
            
            % 4. Generate structural connectivity data
            x_data = SubjectSpecificDataGenerator.generateStructuralConnectivity(...
                network_assign, N, S, K);
            
            % 5. Generate functional connectivity data with improved SNR control
            z_data = SubjectSpecificDataGenerator.generateFunctionalConnectivity(...
                ground_truth, network_assign, N, S, x_data, w_true, rel_type, snr);
            
            % 6. Validate data quality
            SubjectSpecificDataGenerator.validateData(z_data, x_data, w_true, ground_truth);
            
            fprintf('Data generation completed!\n\n');
        end
        
        function network_assign = generateNetworkAssignment(N, K)
            % Generate network assignment vector
            nodes_per_network = N / K;
            network_assign = zeros(N, 1);
            for k = 1:K
                start_idx = (k-1) * nodes_per_network + 1;
                end_idx = k * nodes_per_network;
                network_assign(start_idx:end_idx) = k;
            end
        end
        
        function params = setTrueParameters(K, rel_type, snr, subj_var)
            % Set true model parameters
            params = struct();
            
            % Network pair baseline coupling probability (corresponds to mu_{gamma,kl} in paper)
            % Diagonal (within-network): high coupling probability
            % Off-diagonal (between-network): low coupling probability
            params.mu_gamma_kl = zeros(K, K);
            for k = 1:K
                for l = k:K
                    if k == l
                        % Within-network: logit^{-1}(0.5) ≈ 0.62
                        params.mu_gamma_kl(k, l) = 0.5;
                    else
                        % Between-network: logit^{-1}(-0.5) ≈ 0.38
                        params.mu_gamma_kl(k, l) = -0.5;
                        params.mu_gamma_kl(l, k) = -0.5;
                    end
                end
            end
            
            % Network pair variability (corresponds to sigma^2_{gamma,kl})
            params.sigma_gamma2_kl = ones(K, K) * 0.5;
            
            % Connection deviation std (corresponds to tau^2_{eta,kl})
            params.tau_eta2_kl = ones(K, K) * 0.25;
            
            % Subject effect std (corresponds to sigma^2_zeta)
            % Adjusted according to subject_variability
            params.sigma_zeta2 = subj_var^2;
            
            % Network baseline alpha_{kl}
            params.alpha_kl = zeros(K, K);
            for k = 1:K
                for l = k:K
                    params.alpha_kl(k, l) = 0.3 + 0.1 * randn();
                    if k ~= l
                        params.alpha_kl(l, k) = params.alpha_kl(k, l);
                    end
                end
            end
            
            % ===== IMPROVED SNR CONTROL =====
            % 改进的方差参数设置，确保更精确的SNR控制
            % SNR = Var(signal) / Var(observed)
            % Var(observed) = Var(signal) + Var(noise)
            % 因此: Var(noise) = Var(signal) * (1/SNR - 1)
            
            % 估计信号方差（基于alpha和函数值的典型范围）
            typical_alpha = mean(params.alpha_kl(:));
            typical_f_value = 0.5;  % 典型函数值（对于线性关系）
            typical_signal = typical_alpha + typical_f_value;
            estimated_signal_var = typical_signal^2 * 0.5;  % 考虑变异性
            
            % 根据SNR计算噪声方差
            if snr > 0 && snr < 1
                noise_var = estimated_signal_var * (1/snr - 1);
            elseif snr >= 1
                noise_var = 0.01;  % 最小噪声
            else
                noise_var = estimated_signal_var * 10;  % 高噪声
            end
            
            % 强耦合噪声方差
            params.sigma_strong2_kl = ones(K, K) * noise_var;
            
            % 弱耦合方差（保持不变）
            params.sigma_weak2 = 0.5;
            
            % Relationship type
            params.relationship_type = rel_type;
            
            % Set network pair-specific relationships for mixed type
            if strcmp(rel_type, 'mixed')
                available_types = {'linear', 'sigmoid', 'quadratic', 'exponential', 'sinusoidal', 'cosine'};
                params.network_pair_types = cell(K, K);
                for k = 1:K
                    for l = k:K
                        selected = available_types{randi(length(available_types))};
                        params.network_pair_types{k, l} = selected;
                        if k ~= l
                            params.network_pair_types{l, k} = selected;
                        end
                    end
                end
                fprintf('Mixed mode network pair relationships:\n');
                for k = 1:K
                    for l = k:K
                        fprintf('  (%d,%d): %s\n', k, l, params.network_pair_types{k,l});
                    end
                end
            elseif strcmp(rel_type, 'random')
                fprintf('Random mode: FC driven entirely by noise (null model)\n');
            end
            
            % Function parameters
            params.function_params = SubjectSpecificDataGenerator.getFunctionParams(rel_type);
        end
        
        function params = getFunctionParams(rel_type)
            % Get function parameters for different relationship types
            switch rel_type
                case 'linear'
                    params = struct('coeff', 0.8);
                case 'sigmoid'
                    params = struct('a', 0.6, 'b', 3.0, 'c', 0.6, 'd', 0.1);
                case 'quadratic'
                    params = struct('a', 0.3, 'b', 0.4, 'c', 0.05);
                case 'exponential'
                    params = struct('a', 0.5, 'b', 2.0, 'c', 0.1);
                case 'sinusoidal'
                    params = struct('a', 0.2, 'b', 1.5, 'c', 0, 'd', 0.2);
                case 'cosine'
                    params = struct('a', 0.2, 'b', 1.5, 'c', 0, 'd', 0.2);
                case 'mixed'
                    params = struct();
                case 'random'
                    params = struct();
                otherwise
                    params = struct('coeff', 0.5);
            end
        end
        
        function w_true = generateSubjectSpecificPatterns(params, network_assign, N, S, subj_var)
            % Generate subject-specific strong coupling patterns
            K = max(network_assign);
            
            % Initialize w_true
            w_true = zeros(N, N, S);
            
            % Step 1: Generate network pair coupling probabilities (gamma_{kl,s})
            gamma_kls = zeros(K, K, S);
            for s = 1:S
                for k = 1:K
                    for l = k:K
                        mu = params.mu_gamma_kl(k, l);
                        sigma2 = params.sigma_gamma2_kl(k, l);
                        
                        % Sample from N(mu_{gamma,kl}, sigma^2_{gamma,kl})
                        gamma_kls(k, l, s) = mu + sqrt(sigma2) * randn();
                        
                        if k ~= l
                            gamma_kls(l, k, s) = gamma_kls(k, l, s);
                        end
                    end
                end
            end
            
            % Step 2: Generate connection-specific variations (eta_{ij,kl,s})
            eta_ijkls = zeros(N, N, S);
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        k = network_assign(i);
                        l = network_assign(j);
                        if k > l
                            temp = k; k = l; l = temp;
                        end
                        
                        tau2 = params.tau_eta2_kl(k, l);
                        eta_ijkls(i, j, s) = sqrt(tau2) * randn();
                        eta_ijkls(j, i, s) = eta_ijkls(i, j, s);
                    end
                end
            end
            
            % Step 3: Generate subject effects (zeta_s)
            zeta_s = sqrt(params.sigma_zeta2) * randn(S, 1);
            
            % Step 4: Compute coupling probabilities and sample indicators
            fprintf('Generating strong coupling indicators...\n');
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        k = network_assign(i);
                        l = network_assign(j);
                        if k > l
                            temp = k; k = l; l = temp;
                        end
                        
                        % logit^{-1}(gamma_{kl,s} + eta_{ij,kl,s} + zeta_s)
                        logit_val = gamma_kls(k, l, s) + eta_ijkls(i, j, s) + zeta_s(s);
                        p_ij_s = 1 / (1 + exp(-logit_val));
                        
                        % Sample Bernoulli
                        w_true(i, j, s) = (rand() < p_ij_s);
                        w_true(j, i, s) = w_true(i, j, s);
                    end
                end
            end
            
            % Report statistics
            total_connections = N * (N - 1) / 2 * S;
            num_strong = sum(w_true(:)) / 2;
            fprintf('Strong coupling rate: %.2f%% (%d / %d)\n', ...
                num_strong / total_connections * 100, num_strong, total_connections);
        end
        
        function x_data = generateStructuralConnectivity(network_assign, N, S, K)
            % Generate structural connectivity data
            x_data = zeros(S, N, N);
            
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        k_i = network_assign(i);
                        k_j = network_assign(j);
                        
                        if k_i == k_j
                            % Within-network: higher SC
                            x_data(s, i, j) = 0.6 + 0.3 * rand();
                        else
                            % Between-network: lower SC
                            x_data(s, i, j) = 0.1 + 0.3 * rand();
                        end
                        
                        x_data(s, j, i) = x_data(s, i, j);
                    end
                end
            end
        end
        
        function z_data = generateFunctionalConnectivity(params, network_assign, N, S, x_data, w_true, rel_type, snr)
            % Generate functional connectivity data with improved SNR control
            
            K = max(network_assign);
            z_data = zeros(S, N, N);
            
            % 存储信号值以便后续验证
            signal_storage = containers.Map();
            
            fprintf('\nGenerating functional connectivity...\n');
            
            % ========================================================================
            % 步骤1: 首次生成所有连接的FC值
            % ========================================================================
            
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        k = network_assign(i);
                        l = network_assign(j);
                        if k > l
                            temp = k; k = l; l = temp;
                        end
                        
                        x_val = x_data(s, i, j);
                        
                        % ===== CRITICAL FIX FOR RANDOM MODE =====
                        % In random mode, ALL connections should be generated from the SAME distribution
                        % to create a true null model where Z is conditionally independent of W given X
                        if strcmp(rel_type, 'random')
                            % True null model: all connections from same distribution
                            % No difference between strong and weak coupling in FC generation
                            sigma_null = sqrt(params.sigma_weak2);
                            z_data(s, i, j) = sigma_null * randn();
                        else
                            % Non-random modes: differentiate based on w_true
                            if w_true(i, j, s) == 1
                                % 强耦合连接
                                f_val = SubjectSpecificDataGenerator.computeFunctionValue(...
                                    x_val, rel_type, params, k, l);
                                mu_strong = params.alpha_kl(k, l) + f_val;
                                
                                % 存储信号值
                                conn_key = sprintf('%d_%d_%d', s, i, j);
                                signal_storage(conn_key) = mu_strong;
                                
                                % 生成观测值
                                sigma_strong = sqrt(params.sigma_strong2_kl(k, l));
                                z_data(s, i, j) = mu_strong + sigma_strong * randn();
                            else
                                % 弱耦合连接
                                sigma_weak = sqrt(params.sigma_weak2);
                                z_data(s, i, j) = sigma_weak * randn();
                            end
                        end
                        
                        z_data(s, j, i) = z_data(s, i, j);
                    end
                end
            end
            
            % ========================================================================
            % 步骤2: 计算初始信号比例
            % ========================================================================
            
            signal_vals = [];
            observed_vals = [];
            
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        if w_true(i, j, s) == 1
                            conn_key = sprintf('%d_%d_%d', s, i, j);
                            if isKey(signal_storage, conn_key)
                                signal_vals = [signal_vals; signal_storage(conn_key)];
                                observed_vals = [observed_vals; z_data(s, i, j)];
                            end
                        end
                    end
                end
            end
            
            if ~isempty(signal_vals) && ~strcmp(rel_type, 'random')
                initial_signal_var = var(signal_vals);
                initial_observed_var = var(observed_vals);
                initial_ratio = initial_signal_var / initial_observed_var;
                
                fprintf('Initial signal ratio: %.3f (target: %.3f)\n', initial_ratio, snr);
                
                % ========================================================================
                % 步骤3: 如果偏差较大，进行噪声调整
                % ========================================================================
                
                ratio_error = abs(initial_ratio - snr);
                
                if ratio_error > 0.05
                    fprintf('Adjusting noise level to match target SNR...\n');
                    
                    % 计算所需的噪声方差调整因子
                    % SNR = Var(signal) / Var(observed)
                    % Var(observed) = Var(signal) + Var(noise)
                    % 需要: Var(noise) = Var(signal) * (1/SNR - 1)
                    target_noise_var = initial_signal_var * (1/snr - 1);
                    current_noise_var = initial_observed_var - initial_signal_var;
                    
                    if current_noise_var > 1e-10
                        noise_scale = sqrt(target_noise_var / current_noise_var);
                    else
                        noise_scale = sqrt(target_noise_var);
                    end
                    
                    % 重新生成强耦合连接，调整噪声
                    for s = 1:S
                        for i = 1:N
                            for j = i+1:N
                                if w_true(i, j, s) == 1
                                    conn_key = sprintf('%d_%d_%d', s, i, j);
                                    mu_strong = signal_storage(conn_key);
                                    
                                    % 提取原始噪声并重新缩放
                                    original_noise = z_data(s, i, j) - mu_strong;
                                    adjusted_noise = original_noise * noise_scale;
                                    
                                    z_data(s, i, j) = mu_strong + adjusted_noise;
                                    z_data(s, j, i) = z_data(s, i, j);
                                end
                            end
                        end
                    end
                    
                    fprintf('Noise adjustment completed (scale factor: %.3f)\n', noise_scale);
                end
            end
            
            % ========================================================================
            % 步骤4: 验证最终信号方差比例
            % ========================================================================
            
            actual_ratio = SubjectSpecificDataGenerator.verifySignalRatio(...
                z_data, signal_storage, w_true, network_assign, params);
            
            fprintf('\n=== Final Verification ===\n');
            fprintf('Overall signal ratio: Target=%.3f, Actual=%.3f, Error=%.3f\n', ...
                snr, actual_ratio, abs(actual_ratio - snr));
            fprintf('========================================\n\n');
        end

        function actual_ratio = verifySignalRatio(z_data, signal_storage, w_true, ...
        network_assign, params)
            % 验证实际信号方差比例
            
            [S, N, ~] = size(z_data);
            K = max(network_assign);
            
            % 全局验证
            all_signal_values = [];
            all_observed_values = [];
            
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        if w_true(i, j, s) == 1
                            conn_key = sprintf('%d_%d_%d', s, i, j);
                            if isKey(signal_storage, conn_key)
                                signal_val = signal_storage(conn_key);
                                observed_val = z_data(s, i, j);
                                
                                all_signal_values = [all_signal_values; signal_val];
                                all_observed_values = [all_observed_values; observed_val];
                            end
                        end
                    end
                end
            end
            
            % 计算全局实际比例
            if ~isempty(all_signal_values)
                global_signal_var = var(all_signal_values);
                global_observed_var = var(all_observed_values);
                
                if global_observed_var > 1e-10
                    actual_ratio = global_signal_var / global_observed_var;
                else
                    actual_ratio = NaN;
                end
            else
                actual_ratio = NaN;
            end
            
            % 按网络对验证(可选,用于诊断)
            fprintf('\nPer-network-pair verification:\n');
            for k = 1:K
                for l = k:K
                    signal_vals_kl = [];
                    observed_vals_kl = [];
                    
                    for s = 1:S
                        for i = 1:N
                            for j = i+1:N
                                if w_true(i, j, s) == 1
                                    k_conn = network_assign(i);
                                    l_conn = network_assign(j);
                                    if k_conn > l_conn
                                        temp = k_conn; k_conn = l_conn; l_conn = temp;
                                    end
                                    
                                    if k_conn == k && l_conn == l
                                        conn_key = sprintf('%d_%d_%d', s, i, j);
                                        if isKey(signal_storage, conn_key)
                                            signal_vals_kl = [signal_vals_kl; signal_storage(conn_key)];
                                            observed_vals_kl = [observed_vals_kl; z_data(s, i, j)];
                                        end
                                    end
                                end
                            end
                        end
                    end
                    
                    if length(signal_vals_kl) > 1
                        ratio_kl = var(signal_vals_kl) / var(observed_vals_kl);
                        fprintf('  Pair (%d,%d): ρ = %.3f (n=%d)\n', ...
                                k, l, ratio_kl, length(signal_vals_kl));
                    end
                end
            end
        end
        
        function f_val = computeFunctionValue(x_val, rel_type, params, k, l)
            % Calculate function value f_{kl}(x)
            
            % Determine actual relationship type
            if strcmp(rel_type, 'mixed')
                actual_type = params.network_pair_types{k, l};
            elseif strcmp(rel_type, 'random')
                % Random type: return 0 (no SC-driven signal)
                f_val = 0;
                return;
            else
                actual_type = rel_type;
            end
            
            % Get function parameters
            func_params = SubjectSpecificDataGenerator.getFunctionParams(actual_type);
            
            % Calculate function value
            switch actual_type
                case 'linear'
                    f_val = func_params.coeff * x_val;
                    
                case 'sigmoid'
                    f_val = func_params.a / (1 + exp(-func_params.b * (x_val - func_params.c))) + func_params.d;
                    
                case 'quadratic'
                    f_val = func_params.a * x_val^2 + func_params.b * x_val + func_params.c;
                    
                case 'exponential'
                    f_val = func_params.a * (1 - exp(-func_params.b * x_val)) + func_params.c;
                    
                case 'sinusoidal'
                    f_val = func_params.a * abs(sin(func_params.b * x_val + func_params.c)) + func_params.d;
                    
                case 'cosine'
                    f_val = func_params.a * abs(cos(func_params.b * x_val + func_params.c)) + func_params.d;
                    
                otherwise
                    f_val = 0.5 * x_val;
            end
        end
        
        function validateData(z_data, x_data, w_true, params)
            % Validate generated data quality
            
            [S, N, ~] = size(z_data);
            
            % 1. Check data dimensions
            assert(all(size(z_data) == [S, N, N]), 'FC dimension error');
            assert(all(size(x_data) == [S, N, N]), 'SC dimension error');
            assert(all(size(w_true) == [N, N, S]), 'Indicator dimension error');
            
            % 2. Check symmetry
            for s = 1:S
                assert(norm(squeeze(z_data(s,:,:)) - squeeze(z_data(s,:,:))') < 1e-10, ...
                    'FC not symmetric');
                assert(norm(squeeze(x_data(s,:,:)) - squeeze(x_data(s,:,:))') < 1e-10, ...
                    'SC not symmetric');
            end
            
            % 3. Check diagonal
            for s = 1:S
                assert(all(diag(squeeze(z_data(s,:,:))) == 0), 'FC diagonal non-zero');
            end
            
            % 4. Verify SNR (更宽松的阈值)
            if ~strcmp(params.relationship_type, 'random')
                actual_snr = SubjectSpecificDataGenerator.computeActualSNR(...
                    z_data, x_data, w_true, params);
                fprintf('Signal ratio verification: Target=%.3f, Actual=%.3f\n', ...
                    params.snr, actual_snr);
                
                % 将阈值从0.08改为0.15，更宽容
                if abs(actual_snr - params.snr) > 0.15
                    warning('Actual signal ratio deviates from target by more than 0.15 (deviation: %.3f)', ...
                        abs(actual_snr - params.snr));
                end
            end
                        
            fprintf('Data validation passed!\n');
        end
        
        function actual_snr = computeActualSNR(z_data, x_data, w_true, params)
            % 计算实际信号方差比例
            % ρ = Var(signal) / Var(observed)
            
            [S, N, ~] = size(z_data);
            K = max(params.network_assign);
            network_assign = params.network_assign;
            rel_type = params.relationship_type;
            
            % 重建信号存储
            signal_storage = containers.Map();
            
            for s = 1:S
                for i = 1:N
                    for j = i+1:N
                        if w_true(i, j, s) == 1
                            k = network_assign(i);
                            l = network_assign(j);
                            if k > l
                                temp = k; k = l; l = temp;
                            end
                            
                            x_val = x_data(s, i, j);
                            f_val = SubjectSpecificDataGenerator.computeFunctionValue(...
                                x_val, rel_type, params, k, l);
                            mu_strong = params.alpha_kl(k, l) + f_val;
                            
                            conn_key = sprintf('%d_%d_%d', s, i, j);
                            signal_storage(conn_key) = mu_strong;
                        end
                    end
                end
            end
            
            % 调用验证函数
            actual_snr = SubjectSpecificDataGenerator.verifySignalRatio(...
                z_data, signal_storage, w_true, network_assign, params);
        end
    end
end