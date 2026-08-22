%% ============================================================================
%  variance_decomposition_check.m
%
%  Resolves the open question in Section 3.3.1: the published decomposition
%  (39.9% region / 46.6% subject / 13.5% residual) is of posterior connection
%  probabilities, whereas the section's headline metric is Equation~(4) regional
%  coupling strength. A crude decomposition of the latter gives 7.9 / 17.4 / 74.8,
%  which is far too different to be a scale effect.
%
%  The crude figures are not comparable to the published ones, because the
%  published estimator is error-corrected (it subtracts posterior sampling
%  variance from the residual term) while the crude one is not. This script
%  applies ONE estimator to BOTH quantities, so the comparison is like for like.
%
%  DESIGN: the script first reproduces the published 39.9 / 46.6 / 13.5 on the
%  connection-probability data. If it does, the estimator matches the one used in
%  Stage3_visualization.m and the coupling-strength figures it produces can be
%  trusted. If it does not, STOP -- the estimator differs and the numbers from
%  this script should not be used. The script says which happened.
%
%  Usage:  >> variance_decomposition_check
% ============================================================================

clear; clc;

results_file = './results_bayesian_model/mcmc_results_chain1.mat';
R = load(results_file);

%% ---- quantity 1: regional coupling strength -------------------------------
CPL = R.results.region_coupling_strength.coupling_strength;    % [N x S]
PSD = R.results.region_coupling_strength.posterior_std;        % [N x S]

%% ---- quantity 2: posterior connection probabilities, aggregated to region --
% Locate whatever Stage3 used. Probe the likely fields and report what is found.
W = [];
cands = {'w_indicators_mean','w_post_mean','w_mean','connection_prob'};
for k = 1:numel(cands)
    if isfield(R,'results') && isfield(R.results,cands{k}), W = R.results.(cands{k}); break; end
    if isfield(R,cands{k}), W = R.(cands{k}); break; end
end
if isempty(W)
    fprintf('Could not find the connection-probability field. Available:\n');
    if isfield(R,'results'), disp(fieldnames(R.results)); else, disp(fieldnames(R)); end
    fprintf(['\nPass the correct field name and rerun. Without it the validation\n' ...
             'step cannot run and the coupling-strength figures below are\n' ...
             'uncalibrated against the published numbers.\n\n']);
end

%% ---- the estimator is defined at the end of this file (MATLAB requires
%%      local functions in a script to appear last)

fprintf('=== Validation: does this estimator reproduce the published figures? ===\n\n');
if ~isempty(W)
    if ndims(W) == 3, W = squeeze(mean(W, 2)); end   % collapse if [N x N x S]
    d1 = decompose(W, [], 'Posterior connection probabilities (published: 39.9 / 46.6 / 13.5)');
    ok = abs(d1.corr(1)-39.9) < 2 && abs(d1.corr(2)-46.6) < 2;
    if ok
        fprintf('  ** MATCH. Estimator agrees with the published decomposition. **\n\n');
    else
        fprintf(['  ** NO MATCH. This estimator differs from the one in\n' ...
                 '     Stage3_visualization.m. Do NOT use the figures below;\n' ...
                 '     apply the Stage3 estimator to coupling strength instead. **\n\n']);
    end
end

fprintf('=== Applied to Equation (4) regional coupling strength ===\n\n');
d2 = decompose(CPL, PSD, 'Regional coupling strength');

fprintf(['Interpretation: if the residual share for coupling strength remains\n' ...
         'far above the 13.5%% reported for connection probabilities, the two\n' ...
         'quantities genuinely differ and Section 3.3.1 must state which one panel C\n' ...
         'describes. Report both, labelled.\n']);

%% ============================================================================
function out = decompose(M, postvar, label)
    [N, S] = size(M);
    gm   = mean(M(:), 'omitnan');
    rmu  = mean(M, 2, 'omitnan');           % region marginal means
    smu  = mean(M, 1, 'omitnan')';          % subject marginal means
    v_reg = sum((rmu - gm).^2) / (N - 1);
    v_sub = sum((smu - gm).^2) / (S - 1);
    resid = M - rmu - smu' + gm;
    v_res = sum(resid(:).^2, 'omitnan') / ((N-1)*(S-1));
    if ~isempty(postvar)
        v_res_corr = max(v_res - mean(postvar(:).^2, 'omitnan'), 0);
    else
        v_res_corr = v_res;
    end
    tot  = v_reg + v_sub + v_res;
    totc = v_reg + v_sub + v_res_corr;
    out = struct('label',label, ...
        'raw',   100*[v_reg v_sub v_res]/tot, ...
        'corr',  100*[v_reg v_sub v_res_corr]/totc, ...
        'sd',    sqrt([v_reg v_sub v_res_corr]));
    fprintf('%s\n', label);
    fprintf('  uncorrected : region %5.1f%%  subject %5.1f%%  residual %5.1f%%\n', out.raw);
    fprintf('  error-corr. : region %5.1f%%  subject %5.1f%%  residual %5.1f%%\n', out.corr);
    fprintf('  SDs         : region %.4f  subject %.4f  residual %.4f\n\n', out.sd);
end
