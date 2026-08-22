function T = score_grid3(bench_dir, gnn_scores_dir, ae_scores_dir, hbcm_dir, out_csv)
% SCORE_GRID3  Build the three-method R1.2 table: supervised GNN, unsupervised
% denoising-AE, and HBCM -- every method scored on the SAME held-out connections
% with the SAME code (CompetingMethods.evaluateThresholdFree).
%
%   bench_dir       : folder of benchmark_*.mat
%   gnn_scores_dir  : run_grid.py output, e.g. './results/scores'
%   ae_scores_dir   : run_ae_grid.py output, e.g. './results/scores_ae'
%   hbcm_dir        : mcmc_*.mat results, e.g. './hbcm_runs'
%
% File-name convention:
%   benchmark_<name>.mat
%   gnn_scores_benchmark_<name>.mat   (test_mask defines the held-out set)
%   gae_scores_benchmark_<name>.mat
%   mcmc_benchmark_<name>.mat         (results.w_indicators_mean)
%
% Cells missing any method are scored for whatever is present (NaN otherwise).
%
% Example:
%   score_grid3('./gnn_benchmarks','./results/scores','./results/scores_ae', ...
%               './hbcm_runs','final_grid3.csv')

    if nargin < 5 || isempty(out_csv), out_csv = 'final_grid3.csv'; end
    bfiles = dir(fullfile(bench_dir, 'benchmark_*.mat'));

    name={}; gA=[]; aA=[]; hA=[]; gT=[]; aT=[]; hT=[]; nT=[];
    for b = 1:numel(bfiles)
        stem = erase(bfiles(b).name, '.mat');          % benchmark_<name>
        Bm = load(fullfile(bench_dir, bfiles(b).name));
        gpath = fullfile(gnn_scores_dir, sprintf('gnn_scores_%s.mat', stem));
        apath = fullfile(ae_scores_dir,  sprintf('gae_scores_%s.mat', stem));
        hpath = fullfile(hbcm_dir,        sprintf('mcmc_%s.mat', stem));
        if ~isfile(gpath) && ~isfile(apath), continue; end

        % test mask (prefer the GNN's; fall back to the AE's -- identical split)
        if isfile(gpath), G = load(gpath); tm = logical(G.test_mask);
        else, A0 = load(apath); tm = logical(A0.test_mask); end
        S = size(Bm.z_data, 1);

        if isfield(Bm,'w_true'), Wt = Bm.w_true;
        else, Wt = repmat(double(Bm.ground_truth), [1 1 S]); end
        tm3 = repmat(tm, [1 1 S]);

        gauc=NaN; gtpr=NaN; aauc=NaN; atpr=NaN; hauc=NaN; htpr=NaN; ntest=NaN;

        if isfile(gpath)
            mg = CompetingMethods.evaluateThresholdFree(G.gnn_scores, Wt);
            gauc=mg.AUC; gtpr=mg.TPR_at_FDR; ntest=mg.n_pos+mg.n_neg;
        end
        if isfile(apath)
            A = load(apath);
            ma = CompetingMethods.evaluateThresholdFree(A.gae_scores, Wt);
            aauc=ma.AUC; atpr=ma.TPR_at_FDR; if isnan(ntest), ntest=ma.n_pos+ma.n_neg; end
        end
        if isfile(hpath)
            R = load(hpath);
            if isfield(R,'results'), wm=R.results.w_indicators_mean; else, wm=R.w_indicators_mean; end
            wm(~tm3) = NaN;
            mh = CompetingMethods.evaluateThresholdFree(wm, Wt);
            hauc=mh.AUC; htpr=mh.TPR_at_FDR;
        end

        name{end+1}=stem; %#ok<AGROW>
        gA(end+1)=gauc; aA(end+1)=aauc; hA(end+1)=hauc; %#ok<AGROW>
        gT(end+1)=gtpr; aT(end+1)=atpr; hT(end+1)=htpr; nT(end+1)=ntest; %#ok<AGROW>
        fprintf('%-34s GNN %.3f | AE %.3f | HBCM %.3f\n', stem, gauc, aauc, hauc);
    end

    T = table(name(:), gA(:), aA(:), hA(:), gT(:), aT(:), hT(:), nT(:), ...
        'VariableNames', {'benchmark','GNN_AUC','AE_AUC','HBCM_AUC', ...
                          'GNN_TPRatFDR','AE_TPRatFDR','HBCM_TPRatFDR','n_test'});
    writetable(T, out_csv);
    fprintf('\nwrote %s (%d cells)\n', out_csv, height(T));
    fprintf('GNN=supervised(labels) | AE=unsupervised(no labels) | HBCM=unsupervised(no labels)\n');
end
