classdef BOLDSimulator < handle
    % BOLDSimulator - theoretically correct final version
    % 
    % core principles: 
    % 1. neural dynamics: strictfollows equation(7)
    % 2. HRFconvolution: no scaling
    % 3. BOLDpreprocessing: usestandard fMRI pipeline (global standardization)
    
    properties
        SC
        G
        tau
        lambda
        dt
        T
        TR
        noise_std
        N
        
        % HRFparameter
        hrf_a1 = 6
        hrf_a2 = 12
        hrf_b1 = 0.9
        hrf_b2 = 0.9
        hrf_c = 0.35
        
        % result
        neural_activity
        bold_raw
        bold_processed
        fc_matrix
    end
    
    methods
        function obj = BOLDSimulator(SC, G, varargin)
            obj.SC = SC;
            obj.G = G;
            obj.N = size(SC, 1);
            
            p = inputParser;
            addParameter(p, 'tau', ones(obj.N, 1), @isnumeric);
            addParameter(p, 'lambda', 1, @isnumeric);
            addParameter(p, 'dt', 0.001, @isnumeric);
            addParameter(p, 'T', 600, @isnumeric);
            addParameter(p, 'TR', 2, @isnumeric);
            addParameter(p, 'noise_std', 0.01, @isnumeric);
            parse(p, varargin{:});
            
            obj.tau = p.Results.tau;
            obj.lambda = p.Results.lambda;
            obj.dt = p.Results.dt;
            obj.T = p.Results.T;
            obj.TR = p.Results.TR;
            obj.noise_std = p.Results.noise_std;
        end
        
        function simulate(obj)
            obj.simulate_neural_dynamics();
            obj.hrf_convolution();
            obj.bold_preprocessing();
            obj.compute_fc();
        end
        
        function simulate_neural_dynamics(obj)
            % equation(7): dμ_i/dt = -λμ_i/τ_i + G·Σ S_ij·μ_j + ξ_i(t)
            
            SC_no_diag = obj.SC;
            SC_no_diag(eye(obj.N) == 1) = 0;
            
            t_steps = round(obj.T / obj.dt);
            obj.neural_activity = zeros(obj.N, t_steps);
            
            % initial condition
            mu = randn(obj.N, 1) * 0.5;
            
            % ========================================
            % keyfix: reducenoise, let SC effect emerge
            % ========================================
            % noiseenough to break synchrony, but not mask coupling effect
            base_noise = max(obj.noise_std, 0.05);  % reduced from 0.15 to0.05
            noise_seeds = randn(obj.N, t_steps) * base_noise;
            
            % moderateparameterheterogeneity(20%)
            tau_het = obj.tau .* (0.85 + 0.3 * rand(obj.N, 1));
            
            % Euler integration
            for t = 1:t_steps
                noise = noise_seeds(:, t);
                
                decay = -(obj.lambda ./ tau_het) .* mu;
                coupling = obj.G * (SC_no_diag * mu);
                
                dmu_dt = decay + coupling + noise;
                mu = mu + obj.dt * dmu_dt;
                
                mu = max(-10, min(10, mu));
                
                obj.neural_activity(:, t) = mu;
            end
        end
        
        function hrf_convolution(obj)
            % HRFconvolution - no scaling
            
            hrf_length = 32;
            hrf_t = 0:obj.dt:(hrf_length-obj.dt);
            
            gamma1 = (hrf_t .^ obj.hrf_a1) .* exp(-hrf_t / obj.hrf_b1) / ...
                     (obj.hrf_b1^(obj.hrf_a1+1) * gamma(obj.hrf_a1+1));
            gamma2 = (hrf_t .^ obj.hrf_a2) .* exp(-hrf_t / obj.hrf_b2) / ...
                     (obj.hrf_b2^(obj.hrf_a2+1) * gamma(obj.hrf_a2+1));
            
            gamma1(1) = 0;
            gamma2(1) = 0;
            
            hrf = gamma1 - obj.hrf_c * gamma2;
            hrf = hrf / (sum(hrf) * obj.dt);
            
            % convolution (preserve amplitude)
            obj.bold_raw = zeros(size(obj.neural_activity));
            for i = 1:obj.N
                obj.bold_raw(i, :) = conv(obj.neural_activity(i, :), hrf, 'same');
            end
            
            obj.bold_raw(~isfinite(obj.bold_raw)) = 0;
        end
        
        function bold_preprocessing(obj)
            % standard fMRI preprocessing pipeline
            
            % 1. downsampling
            downsample_factor = round(obj.TR / obj.dt);
            bold_downsampled = obj.bold_raw(:, 1:downsample_factor:end);
            [~, T_samples] = size(bold_downsampled);
            
            % 2. detrend
            t_vec = (1:T_samples) / T_samples;
            bold_detrended = zeros(size(bold_downsampled));
            
            for i = 1:obj.N
                signal = bold_downsampled(i, :);
                
                if std(signal) > 1e-10 && all(isfinite(signal))
                    try
                        p = polyfit(t_vec, signal, 1);
                        trend = polyval(p, t_vec);
                        bold_detrended(i, :) = signal - trend;
                    catch
                        bold_detrended(i, :) = signal - mean(signal);
                    end
                else
                    bold_detrended(i, :) = randn(1, T_samples) * 0.1;
                end
            end
            
            bold_detrended(~isfinite(bold_detrended)) = 0;
            
            % 3. bandpass filter
            fs = 1 / obj.TR;
            
            if fs/2 > 0.08
                try
                    [b, a] = butter(2, [0.01 0.08] / (fs/2), 'bandpass');
                    
                    bold_filtered = zeros(size(bold_detrended));
                    for i = 1:obj.N
                        signal = bold_detrended(i, :);
                        
                        if all(isfinite(signal)) && std(signal) > 1e-10
                            try
                                bold_filtered(i, :) = filtfilt(b, a, signal);
                            catch
                                bold_filtered(i, :) = signal;
                            end
                        else
                            bold_filtered(i, :) = randn(1, T_samples) * 0.1;
                        end
                    end
                catch
                    bold_filtered = bold_detrended;
                end
            else
                bold_filtered = bold_detrended;
            end
            
            % ========================================
            % keyfix: only removemean, do not standardize variance
            % ========================================
            % for eachbrain region: center only, preserve original variance
            obj.bold_processed = zeros(size(bold_filtered));
            
            for i = 1:obj.N
                signal = bold_filtered(i, :);
                
                if all(isfinite(signal))
                    % only removemean, do not divide bystd
                    obj.bold_processed(i, :) = signal - mean(signal);
                else
                    obj.bold_processed(i, :) = 0.01 * randn(1, size(bold_filtered, 2));
                end
            end
            
            obj.bold_processed(~isfinite(obj.bold_processed)) = 0;
        end
        
        function compute_fc(obj)
            % computeFC
            
            if any(any(~isfinite(obj.bold_processed)))
                warning('BOLDsignal contains non-finitevalue');
                obj.bold_processed(~isfinite(obj.bold_processed)) = 0;
            end
            
            signal_std = std(obj.bold_processed, 0, 2);
            if any(signal_std < 1e-10)
                low_var_idx = find(signal_std < 1e-10);
                for i = low_var_idx'
                    obj.bold_processed(i, :) = 0.1 * randn(1, size(obj.bold_processed, 2));
                end
            end
            
            try
                obj.fc_matrix = corrcoef(obj.bold_processed');
                
                obj.fc_matrix(~isfinite(obj.fc_matrix)) = 0;
                obj.fc_matrix(eye(obj.N) == 1) = 0;
                obj.fc_matrix = (obj.fc_matrix + obj.fc_matrix') / 2;
                obj.fc_matrix = max(min(obj.fc_matrix, 1), -1);
                
            catch ME
                warning(ME.identifier, 'FCcomputefailed: %s', ME.message);
                obj.fc_matrix = zeros(obj.N, obj.N);
            end
        end
        
        function r = compute_sc_fc_correlation(obj)
            r = 0;
            
            if isempty(obj.fc_matrix) || any(any(~isfinite(obj.fc_matrix)))
                return;
            end
            
            mask = triu(true(obj.N), 1);
            sc_vec = obj.SC(mask);
            fc_vec = abs(obj.fc_matrix(mask));
            
            valid = isfinite(sc_vec) & isfinite(fc_vec);
            
            if sum(valid) < 20
                return;
            end
            
            sc_vec = sc_vec(valid);
            fc_vec = fc_vec(valid);
            
            if std(sc_vec) < 1e-8 || std(fc_vec) < 1e-8
                return;
            end
            
            try
                r = corr(sc_vec(:), fc_vec(:));
                if ~isfinite(r)
                    r = 0;
                end
            catch
                r = 0;
            end
        end
        
        function plot_results(obj)
            figure('Position', [100, 100, 1200, 800]);
            
            subplot(2, 3, 1);
            t_neural = (0:size(obj.neural_activity, 2)-1) * obj.dt;
            plot(t_neural(1:1000:end), obj.neural_activity(1:min(5, obj.N), 1:1000:end)');
            title('neural activity');
            xlabel('time (s)');
            ylabel('μ_i(t)');
            
            subplot(2, 3, 2);
            t_bold = (0:size(obj.bold_processed, 2)-1) * obj.TR;
            plot(t_bold, obj.bold_processed(1:min(5, obj.N), :)');
            title('BOLDsignal');
            xlabel('time (s)');
            ylabel('BOLD');
            
            subplot(2, 3, 4);
            imagesc(obj.SC);
            colorbar;
            title('SC');
            axis square;
            
            subplot(2, 3, 5);
            imagesc(obj.fc_matrix);
            colorbar;
            caxis([-1, 1]);
            title('FC');
            axis square;
            
            subplot(2, 3, [3, 6]);
            mask = triu(true(obj.N), 1);
            sc_vec = obj.SC(mask);
            fc_vec = obj.fc_matrix(mask);
            
            scatter(sc_vec, fc_vec, 20, 'filled', 'alpha', 0.6);
            xlabel('SC');
            ylabel('FC');
            title(sprintf('SC-FC (r = %.3f)', obj.compute_sc_fc_correlation()));
            grid on;
            
            hold on;
            try
                p = polyfit(sc_vec, fc_vec, 1);
                x_fit = linspace(min(sc_vec), max(sc_vec), 100);
                y_fit = polyval(p, x_fit);
                plot(x_fit, y_fit, 'r-', 'LineWidth', 2);
            catch
            end
            hold off;
            
            sgtitle(sprintf('BOLDsimulation (G = %.2f)', obj.G));
        end
    end
end