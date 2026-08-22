%% ============================================================================
%  run_sdi_comparison_ts.m  —  CANONICAL (time-series) SDI vs HBCM metric (R1.4)
%
%  Same comparison as run_sdi_comparison.m, but computes the SDI the canonical
%  Preti & Van De Ville way: graph-filter each subject's BOLD TIME SERIES on that
%  subject's structural harmonics (rather than the FC matrix). This is the version
%  reviewers will expect and may correlate more strongly with the HBCM metric.
%
%  Requires on the path:
%     computeClassicalSDI.m   (updated version with 'ts' mode)
%     processed_data.mat      (Stage 1: sc_raw_reordered, subject_ids, roi_order, ...)
%     mcmc_results_chain1.mat (Stage 2: results.region_coupling_strength; chain 1 reported, chain 2 = verification)
%  and the folder of time-series files:  ts_sub-<ID>_391.txt   (T x N, tab/space).
%
%  The two paths below are relative to this script's working directory. The
%  time-series folder is resolved by hbcm_paths from HBCM_DATA_ROOT, because
%  the MPI-LEMON data is not redistributed with this repository.
%
%  Run with:  >> run_sdi_comparison_ts
% ============================================================================

clear; clc;

processed_file = './processed_data_391roi_yeo17networks_standard/processed_data.mat';
results_file   = './results_bayesian_model/mcmc_results_chain1.mat';
ts_dir         = fullfile(hbcm_paths('HBCM_DATA_ROOT'), 'ts');   % ts_sub-*_391.txt
ts_pattern     = 'ts_sub-%s_391.txt';          % %s <- subject id

% ---------------------------------------------------------------- load data ---
fprintf('Loading %s ...\n', processed_file);
P = load(processed_file);

% Raw structural connectivity -> [S x N x N]
if isfield(P, 'sc_raw_reordered')
    [SC_all, S, N] = to3D(P.sc_raw_reordered);
else
    error('sc_raw_reordered not found in processed_data.mat (needed for the SC graph).');
end

% Subject IDs (to locate the matching time-series files)
if isfield(P, 'subject_ids')
    subject_ids = P.subject_ids;
else
    error('subject_ids not found in processed_data.mat; cannot match TS files.');
end
if ~iscell(subject_ids), subject_ids = cellstr(string(subject_ids)); end

% ROI reordering applied in Stage 1 (TS columns are in ORIGINAL atlas order and
% must be reordered to match the SC/coupling region order).
if isfield(P, 'roi_order')
    roi_order = P.roi_order(:);
else
    roi_order = (1:N)';
    warning('roi_order not found; assuming TS columns already match SC region order.');
end

fprintf('  %d subjects, %d regions.\n', S, N);

% ------------------------------------------- index TS files by numeric ID ------
% Robust matching: rather than reconstruct the exact filename (which breaks if the
% stored IDs carry/omit a 'sub-' prefix, are numeric, or differ in leading zeros),
% scan the TS folder once and key each file by the digit-string in its name.
tsFiles = dir(fullfile(ts_dir, 'ts_sub-*_391.txt'));
if isempty(tsFiles)
    tsFiles = dir(fullfile(ts_dir, '*.txt'));   % fallback: any .txt in the folder
end
tsMap = containers.Map('KeyType','char','ValueType','char');
for f = 1:numel(tsFiles)
    tok = regexp(tsFiles(f).name, '(\d+)', 'tokens', 'once');
    if ~isempty(tok)
        key = normId(tok{1});
        tsMap(key) = fullfile(tsFiles(f).folder, tsFiles(f).name);
    end
end
fprintf('  indexed %d TS files in %s\n', tsMap.Count, ts_dir);

% ------------------------------------------- per-subject canonical (TS) SDI ----
fprintf('Computing canonical time-series SDI per subject ...\n');
sdi_all = nan(S, N);
C_all   = nan(S, 1);
missing = {};
for s = 1:S
    key = normId(subject_ids{s});
    if ~isKey(tsMap, key)
        missing{end+1} = subject_ids{s}; %#ok<AGROW>
        continue;
    end
    TS = load(tsMap(key));             % [T x N] tab/space-delimited
    if size(TS,2) ~= N && size(TS,1) == N
        TS = TS';                      % tolerate [N x T]
    end
    TS = TS(:, roi_order);             % reorder columns to SC/coupling region order
    TS = TS';                          % -> [N x T] region x time for the SDI

    SCs = squeeze(SC_all(s, :, :));
    [sdi_s, C_s] = computeClassicalSDI(SCs, TS, 'ts');
    sdi_all(s, :) = sdi_s(:)';
    C_all(s) = C_s;
    if mod(s,20)==0, fprintf('    %d/%d\n', s, S); end
end
if ~isempty(missing)
    fprintf('  WARNING: %d subjects had no TS file (skipped): %s\n', ...
            numel(missing), strjoin(missing(1:min(5,end)), ', '));
end
sdi_region = median(sdi_all, 1, 'omitnan')';
fprintf('  cutoff C: median=%d, range=[%d, %d] of %d modes\n', ...
        round(median(C_all,'omitnan')), min(C_all), max(C_all), N);

% ------------------------------------------- HBCM regional coupling metric -----
fprintf('Loading HBCM regional coupling metric from %s ...\n', results_file);
R = load(results_file);
coupling_region = extractHBCMcoupling(R, N);

% ---------------------------------------------------------- spatial correlation
ok = isfinite(sdi_region) & isfinite(coupling_region);
if nnz(ok) < 3
    error(['Too few valid regions (%d). Almost certainly a subject/TS matching ' ...
           'problem: %d of %d subjects had no TS file. Check that ts_dir is correct ' ...
           'and that the IDs in subject_ids match the digits in the TS filenames.'], ...
           nnz(ok), numel(missing), S);
end
r_p = corr(sdi_region(ok), coupling_region(ok), 'type', 'Pearson');
r_s = corr(sdi_region(ok), coupling_region(ok), 'type', 'Spearman');

fprintf('\n=============  R1.4  canonical (TS) SDI vs HBCM metric  =============\n');
fprintf('  regions compared         : %d\n', sum(ok));
fprintf('  Pearson  r(SDI, Coupling): %+.3f\n', r_p);
fprintf('  Spearman r(SDI, Coupling): %+.3f\n', r_s);
fprintf('  (expect NEGATIVE: high SDI = structurally liberal = low HBCM coupling)\n');
fprintf('====================================================================\n');

Ttab = table((1:N)', coupling_region, sdi_region, ...
    'VariableNames', {'region','HBCM_coupling','classical_SDI_ts'});
writetable(Ttab, 'sdi_ts_vs_hbcm_region.csv');
fprintf('Saved sdi_ts_vs_hbcm_region.csv (%d regions)\n', N);

% =============================================================================
function k = normId(x)
% Normalize a subject id to its bare digit string, so '032302', 'sub-032302',
% "032302", and 32302 all map to the same key.
    if isnumeric(x)
        k = num2str(x);
    else
        k = char(x);
    end
    tok = regexp(k, '(\d+)', 'tokens', 'once');
    if ~isempty(tok)
        k = tok{1};
    end
    k = strtrim(k);
end

function [A3, S, N] = to3D(A)
    if iscell(A)
        S = numel(A); N = size(A{1}, 1);
        A3 = zeros(S, N, N);
        for s = 1:S, A3(s, :, :) = A{s}; end
    else
        if ndims(A) ~= 3, error('Expected [S x N x N] or a cell of NxN.'); end
        A3 = A; [S, N, ~] = size(A);
    end
end

function v = extractHBCMcoupling(R, N)
    v = []; res = [];
    if isfield(R,'results'), res = R.results; elseif isfield(R,'w_post'), res = R; end
    cand = {};
    if ~isempty(res) && isfield(res,'region_coupling_strength'), cand{end+1}=res.region_coupling_strength; end
    if isfield(R,'w_post') && isfield(R.w_post,'coupling_strength'), cand{end+1}=R.w_post.coupling_strength; end
    if isfield(R,'region_coupling_strength'), cand{end+1}=R.region_coupling_strength; end
    for c = 1:numel(cand)
        v = reduceToVector(cand{c}, N);
        if ~isempty(v), return; end
    end
    error('Could not locate the HBCM regional coupling metric in the results file.');
end

function v = reduceToVector(x, N)
    v = [];
    if isstruct(x)
        if isfield(x,'mean_across_subjects'), v = x.mean_across_subjects(:);
        elseif isfield(x,'coupling_strength')
            cs = x.coupling_strength;
            if isvector(cs), v = cs(:); else, v = mean(cs,2); end
        elseif isfield(x,'mean'), v = x.mean(:);
        end
    elseif isnumeric(x)
        if isvector(x), v = x(:); else, v = mean(x,2); end
    end
    if ~isempty(v) && numel(v) ~= N, v = []; end
end