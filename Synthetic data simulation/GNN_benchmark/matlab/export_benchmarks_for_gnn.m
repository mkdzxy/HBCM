function export_benchmarks_for_gnn(outdir)
% EXPORT_BENCHMARKS_FOR_GNN  Generate the two benchmark families in MATLAB and
% save each to a .mat the Python GNN pipeline reads (benchmarks.load_mat_benchmark).
%
% This guarantees the GNN sees EXACTLY the same synthetic data the paper's other
% methods saw. Run this once, then run the Python driver on each .mat.
%
% Requires on the MATLAB path:
%   generate_nonlinear_benchmark.m        (R2.3 nonlinear / R1.2 headline)
%   SubjectSpecificDataGenerator.m        (well-specified, 6 forms x SNR)
%
% Usage:  >> export_benchmarks_for_gnn('./gnn_benchmarks')

    if nargin < 1 || isempty(outdir), outdir = './gnn_benchmarks'; end
    if ~exist(outdir, 'dir'), mkdir(outdir); end

    % ---- 1. nonlinear tanh-SDE benchmark (shared per-connection ground truth) ----
    B = generate_nonlinear_benchmark('nonlinear', true, 'seed', 1);
    z_data = B.z_data; x_data = B.x_data;                 %#ok<NASGU>
    network_assignment = B.network_assignment;            %#ok<NASGU>
    ground_truth = B.ground_truth;                        %#ok<NASGU>
    save(fullfile(outdir, 'benchmark_nonlinear.mat'), ...
        'z_data', 'x_data', 'network_assignment', 'ground_truth', '-v7.3');
    fprintf('wrote benchmark_nonlinear.mat\n');

    % (optional) matched LINEAR-OU contrast for the same generator
    BL = generate_nonlinear_benchmark('nonlinear', false, 'seed', 1);
    z_data = BL.z_data; x_data = BL.x_data;               %#ok<NASGU>
    network_assignment = BL.network_assignment;           %#ok<NASGU>
    ground_truth = BL.ground_truth;                       %#ok<NASGU>
    save(fullfile(outdir, 'benchmark_linearOU.mat'), ...
        'z_data', 'x_data', 'network_assignment', 'ground_truth', '-v7.3');
    fprintf('wrote benchmark_linearOU.mat\n');

    % ---- 2. well-specified benchmark: 6 forms x 3 SNR (per-subject w_true) ----
    forms = {'linear', 'sigmoid', 'quadratic', 'sinusoidal', 'mixed', 'random'};
    snrs  = [0.3, 0.5, 0.8];
    for f = 1:numel(forms)
        for q = 1:numel(snrs)
            [z_data, x_data, w_true, gt] = SubjectSpecificDataGenerator.generate( ...
                'relationship_type', forms{f}, 'snr', snrs(q), 'seed', 1); %#ok<ASGLU>
            network_assignment = gt.network_assign;       %#ok<NASGU>
            fn = sprintf('benchmark_wellspec_%s_snr%02d.mat', forms{f}, round(snrs(q)*10));
            save(fullfile(outdir, fn), ...
                'z_data', 'x_data', 'w_true', 'network_assignment', '-v7.3');
            fprintf('wrote %s\n', fn);
        end
    end
    fprintf('\nDone. Point the Python driver at these files:\n');
    fprintf('  python run_gnn_benchmark.py --mat %s\n', fullfile(outdir, 'benchmark_nonlinear.mat'));
end
