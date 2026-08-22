function T = run_comparison_table(bench_dir, hbcm_dir, out_csv, varargin)
% RUN_COMPARISON_TABLE  Regenerate the Section 3.1 synthetic validation table on
% the CORRECTED sampler and the threshold-free metric: HBCM vs the four competing
% methods (M1-M4 in CompetingMethods), scored by CompetingMethods.evaluateThresholdFree.
%
% Unlike the R1.2 deep-learning comparison (score_grid3), every method here is
% UNSUPERVISED, so all methods are scored on ALL upper-triangle connections
% (no held-out split). One row per benchmark cell.
%
%   bench_dir : folder of benchmark_*.mat (from export_benchmarks_for_gnn) -- the
%               SubjectSpecificDataGenerator cells are the Section 3.1 data.
%   hbcm_dir  : mcmc_*.mat results (from run_hbcm_grid / run_hbcm_on_benchmark).
%               HBCM column is filled where a run exists, NaN otherwise.
%   out_csv   : output path (default 'comparison_table_section31.csv').
%
% Name-value options:
%   'VarianceNormalized' (default false)
%       Adds SUPPLEMENTARY columns M1_varnorm_AUC / M4_varnorm_AUC. See the
%       "Variance-normalised diagnostic" note below before enabling. These are
%       a disclosed author-added fairness check, NOT a replacement for the
%       primary columns.
%
% ------------------------------------------------------------------------------
% REVISION 2026-08-04. Three changes, none of which alter a previously reported
% AUC or AUPRC value:
%
%   1. BASE RATE NOW COMPUTED OVER SCORED ENTRIES ONLY. The previous
%      `mean(Wt(:))` averaged the full [N,N,S] array, including the always-zero
%      diagonal and the duplicated lower triangle. evaluateThresholdFree scores
%      only the upper triangle (i<j), so the reported base_rate did not match
%      the base rate the metrics were computed against (0.4416 vs ~0.4530 for
%      the wellspec cells). AUC/AUPRC were NEVER affected -- the scorer's own
%      masking was always correct. This fixes only the reported column.
%
%   2. RAW SCORES USED CONSISTENTLY. The script previously took each method's
%      SECOND output (`probs`), which is post-processed differently per method:
%      M1/M4 min-max normalise (monotone, harmless) but M2 applies a logistic
%      and then CLAMPS to [0.01, 0.99] (non-monotone at the tails, creating
%      ties that can perturb AUPRC). All methods now use results.scores, which
%      every method documents as the raw score intended for threshold-free
%      evaluation.
%
%   3. APPLICABILITY RECORDED EXPLICITLY. M2 and M3 return NaN by design when
%      SC does not vary across subjects (see the precondition block in
%      CompetingMethods.empiricalBayesShrinkage). A NaN from inapplicability and
%      a NaN from a crash previously looked identical in the output. They are
%      now distinguished, so the table can footnote "not applicable" rather than
%      leaving a bare NaN that reads as a failed method.
%
%   4. MISSING HBCM RUNS FLAGGED. If no mcmc_<stem>.mat exists for a cell, the
%      HBCM column was silently left NaN -- indistinguishable from a model that
%      ran and produced a degenerate result. This is how random_snr03 and
%      random_snr08 came to look like HBCM failures on the negative control when
%      in fact no run existed for them (correctly: all three random_* benchmarks
%      contain identical z_data and x_data, so a single null control suffices).
%      Missing runs now emit a warning and set the HBCM_run_missing column.
%
%      NOTE FOR TABLES 1-2: report ONE null control row, not three. Printing
%      random_snr03/05/08 separately implies three independent negative controls
%      that do not exist. The reported grid is 18 cells: 2 structural benchmarks
%      + 5 functional forms x 3 SNR levels + 1 null control.
%
% ------------------------------------------------------------------------------
% INTERPRETING THE PRIMARY COLUMNS -- two structural effects, both real:
%
%   (a) M2 (EmpBayes) and M3 (NetPerm) produce scores that are essentially
%       CONSTANT ACROSS SUBJECTS within a connection, because they summarise
%       each connection by an across-subject statistic. The ground truth varies
%       across subjects. Under the Section 3.1 generative parameters
%       (N=40, K=4, pi_within~0.62, pi_between~0.38) the maximum AUC attainable
%       by ANY across-subject-constant score is approximately 0.59. M2's
%       observed 0.51-0.57 is therefore near its structural ceiling, not a
%       failure of the method.
%
%   (b) M1 and M4 score by NEGATIVE SQUARED RESIDUAL, on the reasoning that a
%       coupled connection follows alpha + beta*x with a small residual. Under
%       the spike-and-slab generative model this can invert: the spike component
%       is N(0, sigma2_weak), so uncoupled connections cluster tightly near zero
%       and produce SMALLER residuals than coupled ones whenever
%       sigma2_weak < sigma2_strong. This is why benchmark_linearOU yields
%       below-chance AUC (M1 0.345, M4 0.216) and benchmark_nonlinear yields
%       barely-above-chance values. The score conflates predictability-from-SC
%       with low variance.
%
%   (c) M1 and M4 give NEAR-IDENTICAL AUC on 19 of 20 cells (mean |diff| 0.001,
%       r = 0.99994 across cells), diverging only on benchmark_linearOU (0.345
%       vs 0.216). This is NOT because their predictors agree: on
%       wellspec_linear_snr05, rho(A, expm(A)) = 0.148 and the direct term of
%       the communicability series contributes essentially nothing. Both methods
%       score by the negative squared residual of a linear fit to the SAME z,
%       and both fits are weak (M4 R^2 in [0.001, 0.175]), so both collapse
%       toward -(z - mean z)^2 -- a statistic using NEITHER predictor. The
%       NullScore_AUC column added below scores that quantity directly: 0.658 on
%       wellspec_linear_snr05 against M1 0.688 and M4 0.687, i.e. 84% of their
%       above-chance discrimination; and 0.164 on linearOU, anti-informative for
%       the reason in (b). Each method tracks the null score in proportion to
%       its rank correlation with it (Spearman -1.000 across the four
%       method-by-cell combinations tested), which is why they agree where both
%       are dominated by it and diverge where only M4 is (rho with null 0.776
%       for M4 vs 0.409 for M1 on linearOU).
%
%   Neither effect is a coding error, and NEITHER SHOULD BE SILENTLY REPAIRED.
%   Report the primary columns as computed and explain the mechanism.
%
% ------------------------------------------------------------------------------
% VARIANCE-NORMALISED DIAGNOSTIC ('VarianceNormalized', true)
%
%   Divides each squared residual by that connection's across-subject variance
%   in z, giving score = -(resid_ijs^2) / var_s(z_ij). This removes the
%   connection-level variance confound described in (b) while PRESERVING
%   subject-level resolution (so it is not subject to the ~0.59 ceiling in (a)).
%
%   Use this only as a disclosed supplementary analysis, applied identically to
%   M1 and M4, and report it ALONGSIDE the primary columns -- never instead of
%   them. Post-hoc rescoring of competing methods until they look reasonable is
%   exactly the practice this project has avoided elsewhere.
%
%   Caveat: this is an author-defined variant, not the published form of either
%   method. If reported, say so plainly.
%
% Requires CompetingMethods.m on the path. Methods take z_data as [S,N,N] and
% return probs as [N,N,S]; ground truth w_true is [N,N,S].
%
% Example:
%   run_comparison_table('./gnn_benchmarks','./hbcm_runs','comparison_table_section31.csv')

    if nargin < 3 || isempty(out_csv), out_csv = 'comparison_table_section31.csv'; end

    opts = inputParser;
    addParameter(opts, 'VarianceNormalized', false);
    parse(opts, varargin{:});
    do_varnorm = opts.Results.VarianceNormalized;

    bfiles = dir(fullfile(bench_dir, 'benchmark_*.mat'));
    if isempty(bfiles), error('no benchmark_*.mat in %s', bench_dir); end

    name = {}; base = [];
    A_HBCM=[]; A_M1=[]; A_M2=[]; A_M3=[]; A_M4=[];   % AUC per method
    P_HBCM=[]; P_M1=[]; P_M2=[]; P_M3=[]; P_M4=[];   % AUPRC per method
    NA_M2=[]; NA_M3=[];                              % 1 = not applicable by design
    MISS_H=[];                                       % 1 = no HBCM run found
    VN_M1=[]; VN_M4=[];                              % variance-normalised AUC
    A_NULL=[]; P_NULL=[];                            % predictor-free reference

    for b = 1:numel(bfiles)
        stem = erase(bfiles(b).name, '.mat');           % benchmark_<name>
        Bm = load(fullfile(bench_dir, bfiles(b).name));
        z = Bm.z_data;  x = Bm.x_data;                  % z: [S,N,N]
        net = double(Bm.network_assignment(:));
        S = size(z, 1);
        if isfield(Bm, 'w_true'), Wt = Bm.w_true;       % [N,N,S]
        else, Wt = repmat(double(Bm.ground_truth), [1 1 S]); end

        auc = nan(1,5); prc = nan(1,5);
        na2 = 0; na3 = 0; hbcm_missing = 0;
        vn1 = NaN; vn4 = NaN;
        anull = NaN; pnull = NaN;

        % --- Predictor-free reference score (see note (c) above) ------------
        % M1 and M4 both score by the negative squared residual of a linear fit
        % to z. Where those fits explain little of z, the residual approaches
        % z - mean(z) and the score collapses toward -(z - mean z)^2, which
        % involves neither structural predictor. Scoring that quantity on its
        % own bounds how much of each baseline's AUC is attributable to
        % dispersion in z rather than to structural information.
        %
        % This is a REFERENCE QUANTITY for interpreting the M1/M4 columns, not a
        % competing method. It is expected to fall BELOW chance wherever the
        % spike component has smaller variance than the slab (note (b)).
        try
            Nn = size(z, 2);
            utn = triu(true(Nn), 1);
            s_null = zeros(Nn, Nn, S);
            for ss = 1:S
                zs = squeeze(z(ss, :, :));
                d2 = -(zs - mean(zs(utn))).^2;
                d2(1:Nn+1:end) = 0;
                s_null(:, :, ss) = d2;
            end
            mnull = CompetingMethods.evaluateThresholdFree(s_null, Wt);
            anull = mnull.AUC; pnull = mnull.AUPRC;
        catch ME
            fprintf(2, '  null-reference score failed on %s: %s\n', stem, ME.message);
        end

        % --- M1-M4 competing methods (unsupervised; fast) ---
        % Use results.scores (third output) rather than probs (second output):
        % see revision note 2. All methods document results.scores as the raw
        % score intended for threshold-free evaluation.
        try
            [~, ~, r1] = CompetingMethods.hierarchicalLinearModel(z, x, net);
            m = CompetingMethods.evaluateThresholdFree(r1.scores, Wt);
            auc(2)=m.AUC; prc(2)=m.AUPRC;
        catch ME, fprintf(2,'  M1 failed on %s: %s\n', stem, ME.message); end

        try
            [~, ~, r2] = CompetingMethods.empiricalBayesShrinkage(z, x);
            if isfield(r2,'applicable') && ~r2.applicable
                na2 = 1;   % NaN by design: SC constant across subjects
            else
                m = CompetingMethods.evaluateThresholdFree(r2.scores, Wt);
                auc(3)=m.AUC; prc(3)=m.AUPRC;
            end
        catch ME, fprintf(2,'  M2 failed on %s: %s\n', stem, ME.message); end

        try
            [~, ~, r3] = CompetingMethods.networkStratifiedPermutation(z, x, net);
            if isfield(r3,'applicable') && ~r3.applicable
                na3 = 1;
            else
                m = CompetingMethods.evaluateThresholdFree(r3.scores, Wt);
                auc(4)=m.AUC; prc(4)=m.AUPRC;
            end
        catch ME, fprintf(2,'  M3 failed on %s: %s\n', stem, ME.message); end

        try
            [~, ~, r4] = CompetingMethods.networkCommunicability(z, x);
            m = CompetingMethods.evaluateThresholdFree(r4.scores, Wt);
            auc(5)=m.AUC; prc(5)=m.AUPRC;
        catch ME, fprintf(2,'  M4 failed on %s: %s\n', stem, ME.message); end

        % --- Optional variance-normalised diagnostic for M1 and M4 -----------
        if do_varnorm
            try
                vn1 = local_varnorm_auc(r1.scores, z, Wt);
            catch, vn1 = NaN; end
            try
                vn4 = local_varnorm_auc(r4.scores, z, Wt);
            catch, vn4 = NaN; end
        end

        % --- HBCM row (corrected sampler), if a run exists for this cell ---
        % A missing run and a genuine model failure both used to appear as a
        % bare NaN in the HBCM column, which is how the two null cells
        % random_snr03 and random_snr08 came to look like degenerate posteriors
        % when in fact HBCM was never run on them (correctly -- all three
        % random_* benchmarks contain identical data, so one null control
        % suffices). Missing runs are now warned about and flagged separately.
        hpath = fullfile(hbcm_dir, sprintf('mcmc_%s.mat', stem));
        if ~isfile(hpath)
            hbcm_missing = 1;
            fprintf(2, '  NOTE: no HBCM run found for %s (looked for %s)\n', ...
                    stem, hpath);
        else
            hbcm_missing = 0;
            R = load(hpath);
            if isfield(R,'results') && isfield(R.results,'w_indicators_mean')
                wm = R.results.w_indicators_mean;
            elseif isfield(R,'w_indicators_mean')
                wm = R.w_indicators_mean;
            else
                wm = [];
                fprintf(2, '  WARNING: %s contains no w_indicators_mean field\n', hpath);
            end
            if ~isempty(wm)
                m = CompetingMethods.evaluateThresholdFree(wm, Wt);
                auc(1)=m.AUC; prc(1)=m.AUPRC;
                if ~isfinite(m.AUC)
                    % Degenerate score vector: all indicators collapsed to a
                    % single value, so the ranking is undefined. Distinct from
                    % a missing run -- this one IS a result about the model and
                    % needs explaining rather than tabulating.
                    fprintf(2, ['  WARNING: HBCM AUC non-finite on %s ' ...
                                '(nUnique=%d, sd=%.3e) -- degenerate scores\n'], ...
                            stem, numel(unique(wm(:))), std(wm(:)));
                end
            end
        end

        % --- Base rate over SCORED entries only (upper triangle, i<j) --------
        N = size(Wt, 1);
        ut = triu(true(N), 1);
        wt_ut = zeros(sum(ut(:)) * S, 1);
        pos = 0;
        for s = 1:S
            ws = Wt(:, :, s);
            v = ws(ut);
            wt_ut(pos + (1:numel(v))) = v;
            pos = pos + numel(v);
        end
        base_rate_scored = mean(double(wt_ut > 0.5));

        name{end+1}=stem; base(end+1)=base_rate_scored; %#ok<AGROW>
        A_HBCM(end+1)=auc(1); A_M1(end+1)=auc(2); A_M2(end+1)=auc(3); A_M3(end+1)=auc(4); A_M4(end+1)=auc(5); %#ok<AGROW>
        P_HBCM(end+1)=prc(1); P_M1(end+1)=prc(2); P_M2(end+1)=prc(3); P_M3(end+1)=prc(4); P_M4(end+1)=prc(5); %#ok<AGROW>
        NA_M2(end+1)=na2; NA_M3(end+1)=na3; MISS_H(end+1)=hbcm_missing; %#ok<AGROW>
        VN_M1(end+1)=vn1; VN_M4(end+1)=vn4; %#ok<AGROW>
        A_NULL(end+1)=anull; P_NULL(end+1)=pnull; %#ok<AGROW>

        fprintf('%-34s HBCM %.3f | M1 %.3f M2 %.3f M3 %.3f M4 %.3f | null %.3f%s\n', ...
                stem, auc(1), auc(2), auc(3), auc(4), auc(5), anull, ...
                [repmat(' [M2/M3 n/a]', 1, (na2 || na3)) ...
                 repmat(' [no HBCM run]', 1, hbcm_missing)]);
    end

    T = table(name(:), base(:), A_HBCM(:), A_M1(:), A_M2(:), A_M3(:), A_M4(:), ...
                                A_NULL(:), ...
                                P_HBCM(:), P_M1(:), P_M2(:), P_M3(:), P_M4(:), ...
                                P_NULL(:), ...
                                NA_M2(:), NA_M3(:), MISS_H(:), ...
        'VariableNames', {'benchmark','base_rate', ...
            'HBCM_AUC','HierLinear_AUC','EmpBayes_AUC','NetPerm_AUC','NetComm_AUC', ...
            'NullScore_AUC', ...
            'HBCM_AUPRC','HierLinear_AUPRC','EmpBayes_AUPRC','NetPerm_AUPRC','NetComm_AUPRC', ...
            'NullScore_AUPRC', ...
            'EmpBayes_not_applicable','NetPerm_not_applicable', ...
            'HBCM_run_missing'});

    if do_varnorm
        T.HierLinear_varnorm_AUC = VN_M1(:);
        T.NetComm_varnorm_AUC    = VN_M4(:);
    end

    writetable(T, out_csv);
    fprintf('\nwrote %s (%d cells)\n', out_csv, height(T));
    fprintf('All methods unsupervised; scored on upper-triangle connections by evaluateThresholdFree.\n');
    fprintf('M1=hierarchical linear, M2=empirical-Bayes shrinkage, M3=network-stratified perm, M4=network communicability.\n');
    fprintf('base_rate is computed over the SAME entries the metrics use (i<j, pooled across subjects).\n');
    fprintf(['NullScore_AUC scores -(z - mean z)^2, which uses NO structural predictor. It is a\n' ...
             'reference for interpreting the M1/M4 columns (see note (c) in the header), not a method.\n']);
    n_missing = sum(MISS_H);
    if n_missing > 0
        fprintf(2, ['%d cell(s) have no HBCM run; their HBCM_AUC is NaN for that reason, ' ...
                    'NOT because the model failed. See HBCM_run_missing.\n'], n_missing);
    end
    if do_varnorm
        fprintf('Variance-normalised columns are a disclosed supplementary diagnostic, not the published method forms.\n');
    end
end


function a = local_varnorm_auc(score_ijs, z_data, Wt)
% Rescale a negative-squared-residual score by each connection's across-subject
% variance in z, removing the connection-level variance confound while keeping
% subject-level resolution. score_ijs is [N,N,S]; z_data is [S,N,N].
    [N, ~, S] = size(score_ijs);
    varz = squeeze(var(double(z_data), 0, 1));      % [N,N] across subjects
    varz(varz < 1e-12) = NaN;                       % undefined, not zero
    sc = score_ijs;
    for s = 1:S
        sc(:, :, s) = score_ijs(:, :, s) ./ varz;
    end
    m = CompetingMethods.evaluateThresholdFree(sc, Wt);
    a = m.AUC;
end