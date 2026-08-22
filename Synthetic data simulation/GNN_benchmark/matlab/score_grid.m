function score_grid(bench_dir, scores_dir, hbcm_dir, out_csv)
% SCORE_GRID  Fill the HBCM column of the R1.2 grid, scoring GNN and HBCM on the
% SAME held-out connections with CompetingMethods.evaluateThresholdFree.
%
% Naming convention (matches export_benchmarks_for_gnn.m + run_grid.py):
%   benchmark file : <bench_dir>/benchmark_<name>.mat
%   GNN scores     : <scores_dir>/gnn_scores_benchmark_<name>.mat
%   HBCM results   : <hbcm_dir>/mcmc_benchmark_<name>.mat  (must contain
%                    results.w_indicators_mean for THIS benchmark)
%
% Produces a CSV with GNN and HBCM AUC/AUPRC/TPR@FDR per benchmark.
%
% Usage:
%   score_grid('./gnn_benchmarks','./results/scores','./hbcm_runs','final_grid.csv')

    if nargin < 4 || isempty(out_csv), out_csv = 'final_grid.csv'; end
    bfiles = dir(fullfile(bench_dir, 'benchmark_*.mat'));

    names = {}; gA=[]; gP=[]; gT=[]; hA=[]; hP=[]; hT=[]; nT=[];
    for b = 1:numel(bfiles)
        name = erase(bfiles(b).name, '.mat');            % benchmark_<name>
        Bm = load(fullfile(bench_dir, bfiles(b).name));
        gpath = fullfile(scores_dir, sprintf('gnn_scores_%s.mat', name));
        hpath = fullfile(hbcm_dir,  sprintf('mcmc_%s.mat', name));
        if ~isfile(gpath)
            fprintf('skip %s (no GNN scores)\n', name); continue;
        end
        G = load(gpath);
        S = size(G.gnn_scores, 3);

        if isfield(Bm, 'w_true'), Wt = Bm.w_true;
        else, Wt = repmat(double(Bm.ground_truth), [1 1 S]); end

        mg = CompetingMethods.evaluateThresholdFree(G.gnn_scores, Wt);

        if isfile(hpath)
            R = load(hpath);
            if isfield(R,'results') && isfield(R.results,'w_indicators_mean')
                wm = R.results.w_indicators_mean;
            else
                wm = R.w_indicators_mean;
            end
            tm3 = repmat(logical(G.test_mask), [1 1 S]);
            wm(~tm3) = NaN;
            mh = CompetingMethods.evaluateThresholdFree(wm, Wt);
        else
            fprintf('  %s: no HBCM results yet (%s) -- GNN only\n', name, hpath);
            mh = struct('AUC',NaN,'AUPRC',NaN,'TPR_at_FDR',NaN);
        end

        names{end+1}=name; %#ok<AGROW>
        gA(end+1)=mg.AUC; gP(end+1)=mg.AUPRC; gT(end+1)=mg.TPR_at_FDR; %#ok<AGROW>
        hA(end+1)=mh.AUC; hP(end+1)=mh.AUPRC; hT(end+1)=mh.TPR_at_FDR; %#ok<AGROW>
        nT(end+1)=mg.n_pos+mg.n_neg; %#ok<AGROW>
        fprintf('%-34s GNN AUC %.3f | HBCM AUC %.3f\n', name, mg.AUC, mh.AUC);
    end

    T = table(names(:), gA(:), gP(:), gT(:), hA(:), hP(:), hT(:), nT(:), ...
        'VariableNames', {'benchmark','GNN_AUC','GNN_AUPRC','GNN_TPRatFDR', ...
                          'HBCM_AUC','HBCM_AUPRC','HBCM_TPRatFDR','n_test'});
    writetable(T, out_csv);
    fprintf('\nwrote %s (%d benchmarks)\n', out_csv, height(T));
end
