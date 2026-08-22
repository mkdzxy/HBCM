function diagnose_m1_m4(bench_dir, stem)
% DIAGNOSE_M1_M4  Why do M1 and M4 give near-identical AUC on 19 of 20 cells?
%
%   diagnose_m1_m4('./gnn_benchmarks', 'benchmark_wellspec_linear_snr05')
%
% v2. The first version tested the hypothesis that communicability is a
% near-monotone function of the structural weight. THAT HYPOTHESIS IS REFUTED:
% on benchmark_wellspec_linear_snr05, Spearman rho(A, expm(A)) = 0.148 and
% ||expm(A)-(I+A)||_F / ||expm(A)||_F = 1.0000, so higher-order path terms
% dominate entirely and the two predictors are nearly unrelated.
%
% REVISED HYPOTHESIS -- "shared residual dominance". Reading CompetingMethods.m:
%   M1 (line 67-68):  resid = Z - fitted(lme);  score = -resid.^2
%   M4 (line 570-575): resid = z_vec - X_reg*beta;  score = -resid.^2
% Both score by the negative squared residual of a LINEAR fit to the SAME
% response z. If both fits explain little of z's variance, then in both cases
%     resid ~= z - mean(z),  so  score ~= -(z - mean(z))^2
% and BOTH METHODS COLLAPSE TO THE SAME STATISTIC: minus the squared deviation
% of z from its mean. That statistic does not involve either predictor. The two
% methods would then agree not because their predictors agree, but because
% NEITHER PREDICTOR MATTERS -- the score is essentially |z| centred.
%
% This is a much stronger claim than the original hypothesis and, if true, means
% the ~0.69 AUC of both baselines is not measuring structure-function prediction
% at all. It must be checked before Table 1 is described in the paper.
%
% Decisive quantities printed below:
%   R^2 of each fit                     -- if small, the fits explain little
%   rho(score_M1, -(z-mean z)^2)        -- if ~1, M1 has collapsed
%   rho(score_M4, -(z-mean z)^2)        -- if ~1, M4 has collapsed
%   AUC of the bare statistic -(z-mean z)^2 -- if ~= both baselines, confirmed

if nargin < 2, stem = 'benchmark_wellspec_linear_snr05'; end

B = load(fullfile(bench_dir, [stem '.mat']));
fn = fieldnames(B);
fprintf('fields in %s: %s\n', stem, strjoin(fn', ', '));

z  = pick(B, {'z_data','z','Z','fc_data','z_obs'},              'functional (z)');
x  = pick(B, {'x_data','x','X','sc_data','x_obs'},              'structural (x)');
w  = pick(B, {'w_true','ground_truth','W_true','w','w_indicators','truth','w_gt'}, 'ground truth (w)');
% ground_truth may be a struct wrapping the indicator array
if isstruct(w)
    fprintf('  ground truth is a struct with fields: %s\n', strjoin(fieldnames(w)', ', '));
    w = pick(w, {'w_true','w','indicators','W','w_indicators','coupling'}, 'indicator array inside ground_truth');
end
na = pick(B, {'network_assign','network_assignment','net_assign', ...
              'community','labels','node_labels','K_assign'},   'network assignment');

[S, N, ~] = size(z);
fprintf('%s : S=%d N=%d\n', stem, S, N);
fprintf('  z %s   x %s   w %s   na %s\n\n', mat2str(size(z)), mat2str(size(x)), ...
        mat2str(size(w)), mat2str(size(na)));

% w_true must be [N,N,S] for evaluateThresholdFree.
if ismatrix(w) && isequal(size(w), [N N])
    % structural benchmarks store ONE ground-truth matrix shared by all subjects
    w = repmat(w, 1, 1, S);
    fprintf('  (ground truth is a single %dx%d matrix; replicated to %s)\n\n', ...
            N, N, mat2str(size(w)));
elseif ndims(w) == 3 && size(w,1) == S && size(w,3) == N && S ~= N
    w = permute(w, [2 3 1]);
    fprintf('  (permuted w to %s)\n\n', mat2str(size(w)));
end

[~, ~, r1] = CompetingMethods.hierarchicalLinearModel(z, x, na);
[~, ~, r4] = CompetingMethods.networkCommunicability(z, x);
s1 = r1.scores; s4 = r4.scores;

% the "null" score: minus squared deviation of z from its per-subject mean
snull = zeros(N, N, S);
for s = 1:S
    zs = squeeze(z(s,:,:));
    ut = triu(true(N),1);
    m = mean(zs(ut));
    d2 = -(zs - m).^2;
    d2(1:N+1:end) = 0;
    snull(:,:,s) = d2;
end

ut3 = repmat(triu(true(N),1), 1, 1, S);
v = @(A) A(ut3);
a = v(s1); b = v(s4); c = v(snull);
ok = isfinite(a) & isfinite(b) & isfinite(c);

fprintf('=== Have both methods collapsed to the same statistic? ===\n');
fprintf('  rho(M1, M4)                  : %.6f\n', corr(a(ok), b(ok), 'type','Spearman'));
fprintf('  rho(M1, -(z-mean z)^2)       : %.6f\n', corr(a(ok), c(ok), 'type','Spearman'));
fprintf('  rho(M4, -(z-mean z)^2)       : %.6f\n', corr(b(ok), c(ok), 'type','Spearman'));

m1 = CompetingMethods.evaluateThresholdFree(s1, w);
m4 = CompetingMethods.evaluateThresholdFree(s4, w);
mn = CompetingMethods.evaluateThresholdFree(snull, w);
fprintf('\n=== AUC ===\n');
fprintf('  M1 (mixed-effects)           : %.4f\n', m1.AUC);
fprintf('  M4 (communicability)         : %.4f\n', m4.AUC);
fprintf('  bare -(z - mean z)^2         : %.4f   <-- uses NEITHER predictor\n', mn.AUC);

fprintf(['\nIf the third AUC matches the first two, both baselines are scoring\n' ...
         'by z-variance alone and their predictors are irrelevant. That is the\n' ...
         'explanation for the near-identity, and it must be disclosed: the two\n' ...
         'methods are not weak, they are not using structural information.\n']);

end

% ---------------------------------------------------------------------
function v = pick(B, names, label)
% Return the first field present, else list what is available and stop.
for k = 1:numel(names)
    if isfield(B, names{k})
        v = B.(names{k});
        if ~strcmp(names{k}, names{1})
            fprintf('  using ''%s'' for %s\n', names{k}, label);
        end
        return
    end
end
error(['Could not find %s. Tried: %s\nAvailable fields: %s\n' ...
       'Add the correct name to the pick() list in diagnose_m1_m4.'], ...
      label, strjoin(names, ', '), strjoin(fieldnames(B)', ', '));
end