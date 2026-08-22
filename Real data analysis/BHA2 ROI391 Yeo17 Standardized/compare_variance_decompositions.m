%% ============================================================================
%  compare_variance_decompositions.m
%
%  Applies the SAME error-corrected two-way variance-components estimator used in
%  Stage3_visualization.m (lines 634-647) to two different quantities:
%
%    (a) w_indicators_mean         -- posterior connection probabilities,
%                                     region-averaged. This is what
%                                     variance_decomposition.csv reports
%                                     (39.9 / 46.6 / 13.5). Recomputed here to
%                                     verify that reference.
%    (b) region_coupling_strength  -- the Equation (4) regional index, already a
%       .coupling_strength            region x subject matrix.
%
%  Why: §3.3.1 reports (a) in a section whose headline metric is (b). If the two
%  decompositions differ materially, that must be stated. A crude uncorrected
%  estimate suggested (b) is interaction-dominated (residual ~75%), but that was
%  not method-matched and cannot be quoted. This makes the comparison exact.
%
%  Usage:  >> compare_variance_decompositions
%  (edit results_file if your path differs)
% ============================================================================

clear; clc;
results_file = './results_bayesian_model/mcmc_results_chain1.mat';

fprintf('Loading %s ...\n', results_file);
R = load(results_file);
res = R.results;

%% ---- (a) posterior connection probabilities --------------------------------
if isfield(res, 'w_indicators_mean')
    W = res.w_indicators_mean;                      % [N, N, S]
elseif isfield(R, 'w_indicators_mean')
    W = R.w_indicators_mean;
else
    W = [];
    warning('w_indicators_mean not found; skipping (a).');
end

if ~isempty(W)
    [Nw, ~, Sw] = size(W);
    Crs_w = zeros(Nw, Sw);
    for s = 1:Sw
        Ms = W(:, :, s);
        Ms(1:Nw+1:end) = NaN;                       % drop the diagonal
        Crs_w(:, s) = mean(Ms, 2, 'omitnan');
    end
    report('(a) posterior connection probabilities [w_indicators_mean]', Crs_w);
    fprintf('     reference from variance_decomposition.csv: 39.9 / 46.6 / 13.5\n\n');
end

%% ---- (b) Equation (4) regional coupling strength ---------------------------
Crs_c = res.region_coupling_strength.coupling_strength;   % [N, S], no averaging
report('(b) regional coupling strength [Equation 4]', Crs_c);

%% ---- what to do with the answer -------------------------------------------
fprintf(['INTERPRETATION\n' ...
    '  If (b) residual is near (a) residual, the two decompositions agree and the\n' ...
    '  third paragraph of the 3.3.1 draft is unnecessary -- DELETE it.\n' ...
    '  If (b) residual is much larger, keep that paragraph and quote (b) in it.\n' ...
    '  Either way, 3.3.1 must name which quantity Panel C decomposes.\n\n']);

%% ============================================================================
function report(label, Crs)
% Two-way random-effects variance components, expected-mean-square corrected.
% Mirrors Stage3_visualization.m lines 634-647 exactly.
    [Nw, Sw] = size(Crs);
    grand      = mean(Crs(:));
    region_mn  = mean(Crs, 2);
    subject_mn = mean(Crs, 1);
    SS_region  = Sw * sum((region_mn  - grand).^2);
    SS_subject = Nw * sum((subject_mn' - grand).^2);
    resid      = Crs - region_mn - subject_mn + grand;
    SS_error   = sum(resid(:).^2);
    MS_region  = SS_region  / (Nw - 1);
    MS_subject = SS_subject / (Sw - 1);
    MS_error   = SS_error   / ((Nw - 1) * (Sw - 1));

    var_error   = MS_error;
    var_region  = max(0, (MS_region  - MS_error) / Sw);
    var_subject = max(0, (MS_subject - MS_error) / Nw);
    var_total   = var_region + var_subject + var_error;

    fprintf('=== %s ===\n', label);
    fprintf('  matrix                 : %d regions x %d subjects\n', Nw, Sw);
    fprintf('  Between-region  : var %.3e (SD %.4f, %5.1f%%)\n', ...
        var_region,  sqrt(var_region),  100*var_region/var_total);
    fprintf('  Between-subject : var %.3e (SD %.4f, %5.1f%%)\n', ...
        var_subject, sqrt(var_subject), 100*var_subject/var_total);
    fprintf('  Residual        : var %.3e (SD %.4f, %5.1f%%)\n', ...
        var_error,   sqrt(var_error),   100*var_error/var_total);
    fprintf('  region/subject variance ratio: %.3f\n', var_region/var_subject);
    if var_region == 0 || var_subject == 0
        fprintf('  ** a component was truncated at zero by max(0,...) -- report with care\n');
    end
    fprintf('\n');
end
