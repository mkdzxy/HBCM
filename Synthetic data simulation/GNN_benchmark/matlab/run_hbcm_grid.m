function run_hbcm_grid(bench_dir, hbcm_dir, cells, quick)
% RUN_HBCM_GRID  Fit HBCM over many benchmark cells, with checkpointing.
%
% Safe to stop and restart: a cell whose mcmc_<name>.mat already exists in
% hbcm_dir is SKIPPED, so re-running resumes where you left off. A failure on
% one cell is caught and logged; the loop continues to the next.
%
%   bench_dir : folder of benchmark_*.mat (e.g. './gnn_benchmarks')
%   hbcm_dir  : output folder for mcmc_*.mat (e.g. './hbcm_runs')
%   cells     : [] = all benchmark_*.mat in bench_dir; otherwise a cellstr of
%               names or patterns, e.g. {'benchmark_nonlinear', ...
%               'benchmark_wellspec_linear_*','benchmark_wellspec_sigmoid_*'}
%   quick     : true = short smoke-test chains; false/omitted = full chains
%
% Requires run_hbcm_on_benchmark.m and HierarchicalSpikeSlab_MCMC.m on the path.
%
% Example (a representative subset first):
%   run_hbcm_grid('./gnn_benchmarks','./hbcm_runs', ...
%     {'benchmark_nonlinear','benchmark_wellspec_linear_*', ...
%      'benchmark_wellspec_sigmoid_*','benchmark_wellspec_mixed_*'});

    if nargin < 2 || isempty(hbcm_dir), hbcm_dir = './hbcm_runs'; end
    if nargin < 3, cells = []; end
    if nargin < 4 || isempty(quick), quick = false; end
    if ~exist(hbcm_dir, 'dir'), mkdir(hbcm_dir); end

    % ---- resolve the list of benchmark files to run ----
    if isempty(cells)
        files = dir(fullfile(bench_dir, 'benchmark_*.mat'));
    else
        if ischar(cells), cells = {cells}; end
        files = [];
        for c = 1:numel(cells)
            pat = cells{c};
            if ~endsWith(pat, '.mat'), pat = [pat '.mat']; end %#ok<AGROW>
            files = [files; dir(fullfile(bench_dir, pat))]; %#ok<AGROW>
        end
        [~, ia] = unique({files.name});          % de-duplicate
        files = files(ia);
    end
    if isempty(files)
        error('no benchmark files matched in %s', bench_dir);
    end

    fprintf('run_hbcm_grid: %d cell(s), quick=%d, out=%s\n', numel(files), quick, hbcm_dir);
    done = {}; skipped = {}; failed = {};
    t_all = tic;

    for f = 1:numel(files)
        [~, stem] = fileparts(files(f).name);
        out_mat = fullfile(hbcm_dir, sprintf('mcmc_%s.mat', stem));
        fprintf('\n[%d/%d] %s\n', f, numel(files), stem);

        if isfile(out_mat)
            fprintf('  already done -> %s  (skipping)\n', out_mat);
            skipped{end+1} = stem; %#ok<AGROW>
            continue;
        end

        try
            t = tic;
            run_hbcm_on_benchmark(fullfile(files(f).folder, files(f).name), hbcm_dir, quick);
            fprintf('  done in %.1f min\n', toc(t)/60);
            done{end+1} = stem; %#ok<AGROW>
        catch ME
            fprintf(2, '  FAILED: %s\n', ME.message);
            failed{end+1} = stem; %#ok<AGROW>
        end
    end

    fprintf('\n==================== run_hbcm_grid summary ====================\n');
    fprintf('total wall time : %.1f min\n', toc(t_all)/60);
    fprintf('completed now   : %d  %s\n', numel(done), strjoin(done, ', '));
    fprintf('skipped (done)  : %d  %s\n', numel(skipped), strjoin(skipped, ', '));
    fprintf('failed          : %d  %s\n', numel(failed), strjoin(failed, ', '));
    if ~isempty(failed)
        fprintf('re-run to retry the failed cells (completed ones are skipped).\n');
    end
    fprintf('next: score_grid(''%s'', ''./results/scores'', ''%s'', ''final_grid.csv'')\n', ...
        bench_dir, hbcm_dir);
end
