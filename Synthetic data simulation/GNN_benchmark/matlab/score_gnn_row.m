function T = score_gnn_row(gnn_scores_mat, hbcm_results_mat, benchmark_mat)
% SCORE_GNN_ROW  Official head-to-head row for the R1.2 table, scored with the
% SAME code as every other method (CompetingMethods.evaluateThresholdFree).
%
% The GNN is supervised, so it is scored on HELD-OUT (test) connections only.
% The unsupervised HBCM is scored on those SAME connections, so the numbers are
% comparable. evaluateThresholdFree drops non-finite entries, so masking
% off-test connections to NaN restricts scoring to the held-out set.
%
% Inputs:
%   gnn_scores_mat   : written by the Python driver (compare.export_gnn_scores):
%                      gnn_scores [N,N,S] (NaN off test), test_mask [N,N].
%   hbcm_results_mat : your HBCM run, containing results.w_indicators_mean [N,N,S].
%   benchmark_mat    : the benchmark .mat (has w_true [N,N,S] or ground_truth [N,N]).
%
% Usage:
%   T = score_gnn_row('gnn_scores_nonlinear.mat', ...
%                     'mcmc_results_benchmark_nonlinear.mat', ...
%                     'gnn_benchmarks/benchmark_nonlinear.mat');

    G  = load(gnn_scores_mat);        % gnn_scores, test_mask
    Bm = load(benchmark_mat);
    S  = size(G.gnn_scores, 3);
    N  = size(G.gnn_scores, 1);

    % ground truth as [N,N,S]
    if isfield(Bm, 'w_true')
        Wt = Bm.w_true;
    elseif isfield(Bm, 'ground_truth')
        Wt = repmat(double(Bm.ground_truth), [1, 1, S]);
    else
        error('benchmark_mat has neither w_true nor ground_truth');
    end

    % --- GNN: already NaN off test connections ---
    mg = CompetingMethods.evaluateThresholdFree(G.gnn_scores, Wt);

    % --- HBCM on the SAME test connections ---
    R = load(hbcm_results_mat);
    if isfield(R, 'results') && isfield(R.results, 'w_indicators_mean')
        wm = R.results.w_indicators_mean;
    elseif isfield(R, 'w_indicators_mean')
        wm = R.w_indicators_mean;
    else
        error('HBCM results file has no w_indicators_mean');
    end
    tm3 = repmat(logical(G.test_mask), [1, 1, S]);
    wm(~tm3) = NaN;                                  % restrict to test connections
    mh = CompetingMethods.evaluateThresholdFree(wm, Wt);

    Method   = {'GNN (supervised)'; 'HBCM (unsupervised)'};
    AUC      = [mg.AUC;      mh.AUC];
    AUPRC    = [mg.AUPRC;    mh.AUPRC];
    TPR_FDR  = [mg.TPR_at_FDR; mh.TPR_at_FDR];
    n_test   = [mg.n_pos + mg.n_neg; mh.n_pos + mh.n_neg];
    T = table(Method, AUC, AUPRC, TPR_FDR, n_test);

    fprintf('\n===== R1.2 head-to-head (test connections only) =====\n');
    disp(T);
    fprintf('Labels: GNN required supervision; HBCM used none.\n');
end
