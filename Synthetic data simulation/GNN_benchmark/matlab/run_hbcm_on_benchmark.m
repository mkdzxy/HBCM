function out_path = run_hbcm_on_benchmark(benchmark_mat, hbcm_dir, quick)
% RUN_HBCM_ON_BENCHMARK  Fit HBCM to one exported benchmark and save its results
% in the form score_grid.m / score_gnn_row.m expect.
%
% Writes  <hbcm_dir>/mcmc_<benchmark-stem>.mat  containing a `results` struct
% with results.w_indicators_mean [N,N,S] (the posterior coupling probability
% the GNN is compared against).
%
%   benchmark_mat : e.g. './gnn_benchmarks/benchmark_nonlinear.mat'
%   hbcm_dir      : output folder (created if needed), e.g. './hbcm_runs'
%   quick         : true = short chain for a SMOKE TEST (format check only,
%                   not converged); false/omitted = full production chain.
%
% Requires HierarchicalSpikeSlab_MCMC.m on the path.
%
% NOTE on SC filtering: the synthetic benchmark SC is raw (not log-transformed)
% and its coupling ground truth is defined on ALL region pairs, including ones
% with zero structural weight. We therefore disable auto SC-filtering
% ('auto_filter_sc', false) so HBCM estimates every connection and its output
% covers exactly the connections the GNN scored. (Your real-data pipeline keeps
% filtering on; this override is specific to the benchmark.)

    if nargin < 2 || isempty(hbcm_dir), hbcm_dir = './hbcm_runs'; end
    if nargin < 3 || isempty(quick), quick = false; end
    if ~exist(hbcm_dir, 'dir'), mkdir(hbcm_dir); end

    S = load(benchmark_mat);              % MATLAB load reads v7 and v7.3 natively
    z_data = S.z_data;
    x_data = S.x_data;
    if isfield(S, 'network_assignment')
        net = double(S.network_assignment(:));
    elseif isfield(S, 'network_assign')
        net = double(S.network_assign(:));
    else
        error('no network_assignment in %s', benchmark_mat);
    end

    fprintf('HBCM on %s  (S=%d, N=%d)\n', benchmark_mat, size(z_data,1), size(z_data,2));

    model = HierarchicalSpikeSlab_MCMC(z_data, x_data, net, ...
        'auto_filter_sc', false);          % estimate every connection (see note)

    if quick
        model.fit('n_iterations', 3000, 'burn_in', 1000, 'thin', 2, 'verbose', true);
        fprintf('[quick smoke-test chain — NOT converged; format check only]\n');
    else
        model.fit('n_iterations', 15000, 'burn_in', 5000, 'thin', 5, 'verbose', true);
    end

    results = model.getResults();          %#ok<NASGU>  has w_indicators_mean [N,N,S]

    [~, stem] = fileparts(benchmark_mat);  % e.g. 'benchmark_nonlinear'
    out_path = fullfile(hbcm_dir, sprintf('mcmc_%s.mat', stem));
    save(out_path, 'results', '-v7.3');
    fprintf('wrote %s\n', out_path);

    % quick self-check: how many connections got a finite coupling estimate?
    wm = results.w_indicators_mean;
    nfin = nnz(isfinite(wm(:,:,1)) & triu(true(size(wm,1)),1));
    fprintf('finite coupling estimates on upper triangle (subj 1): %d of %d pairs\n', ...
        nfin, nchoosek(size(wm,1),2));
end
