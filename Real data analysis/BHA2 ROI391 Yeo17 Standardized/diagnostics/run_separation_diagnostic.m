%% =======================================================================
%% run_separation_diagnostic.m  --  validate the separation guardrails
%% =======================================================================
%% PURPOSE
%%   The first pilot passed all mechanical checks but its parameter-monitoring
%%   output showed gamma_kl / eta_ij diverging to ~+/-5e11 (Polya-Gamma
%%   separation: omega -> 0 for large |psi|, tau_eta2 tracks Sigma eta^2, no
%%   anchor). The class now clamps psi in the PG draw to +/-psi_max (matching
%%   the w-update's existing +/-20 clamp) and caps tau_eta2 / sigma_gamma2.
%%   This SHORT run checks that eta / gamma now stay bounded and that the
%%   coupling probabilities show graded uncertainty rather than railing to 0/1.
%%
%%   Run this BEFORE any full-length run. ~1000 iterations is enough: in the
%%   broken run the divergence was already obvious by iteration 1000.
%%
%% USAGE
%%   - Use the PATCHED HierarchicalSpikeSlab_MCMC.m (old class off the path).
%%   - Edit the USER CONFIG block, then:  run_separation_diagnostic
%% =======================================================================

clear; close all; clc;

%% ----------------------------- USER CONFIG -----------------------------
DIAG.data_file    = './processed_data_391roi_yeo17networks_standard/processed_data.mat';
DIAG.n_subjects   = 30;             % first N subjects (30 keeps it comparable to the broken run)
DIAG.n_iterations = 1000;           % short: the pathology showed by iter ~1000
DIAG.burn_in      = 500;
DIAG.thin         = 2;
DIAG.out_file     = './separation_diagnostic_v4.mat';
%% -----------------------------------------------------------------------

t_all = tic;
S = struct('name',{},'pass',{},'detail',{});
add = @(A, nm, tf, dt) [A, struct('name',nm,'pass',logical(tf),'detail',dt)];

fprintf('\n===============================================================\n');
fprintf(' SEPARATION DIAGNOSTIC  --  coupling-logit guardrails\n');
fprintf('===============================================================\n\n');

%% ---- class / patch presence -------------------------------------------
cls = 'HierarchicalSpikeSlab_MCMC';
assert(~isempty(which([cls '.m'])), 'Class %s not on path.', cls);
fprintf('[0] Class: %s\n', which([cls '.m']));

%% ---- load data --------------------------------------------------------
assert(exist(DIAG.data_file,'file')==2, 'Data file not found: %s', DIAG.data_file);
D = load(DIAG.data_file);
z_data = getfield_first(D, {'z_data'});
x_data = getfield_first(D, {'x_data'});
na = getfield_first(D, {'network_assignment_reordered','network_assignment'});
assert(~isempty(z_data) && ~isempty(x_data), 'z_data/x_data missing from file.');
assert(~isempty(na), 'network_assignment(_reordered) missing from file.');
na = na(:);
nS = min(DIAG.n_subjects, size(z_data,1));
z_data = z_data(1:nS,:,:); x_data = x_data(1:nS,:,:);
Sn = size(z_data,1); N = size(z_data,2); K = max(na);
fprintf('[1] Data: S=%d, N=%d, K=%d\n', Sn, N, K);

%% ---- short fit --------------------------------------------------------
fprintf('[2] Short MCMC (%d iter / %d burn / thin %d)...\n', ...
    DIAG.n_iterations, DIAG.burn_in, DIAG.thin);
t_fit = tic;
model = HierarchicalSpikeSlab_MCMC(z_data, x_data, na);
% Report the active guardrail settings so they are on the record.
hp = model.getHyperparameters();
if ~isfield(hp, 'psi_max')
    error('HBCM:StaleClass', ...
        ['The loaded class has no psi_max field, so MATLAB is running an OLD ' ...
         'class definition (the patched file was not picked up). Run ' ...
         '"clear classes" or restart MATLAB so the patched ' ...
         'HierarchicalSpikeSlab_MCMC.m is loaded, then re-run this script.']);
end
fprintf('    guardrails: psi_max=%.0f, tau_eta2_max=%.0f, sigma_gamma2_max=%.0f, logit_abs_max=%.0f\n', ...
    hp.psi_max, hp.tau_eta2_max, hp.sigma_gamma2_max, hp.logit_abs_max);
model.fit('n_iterations', DIAG.n_iterations, 'burn_in', DIAG.burn_in, ...
          'thin', DIAG.thin, 'verbose', true, 'progress_interval', 100);
results = model.getResults();
fprintf('    fit done in %.1f min\n', toc(t_fit)/60);

%% ---- diagnostics ------------------------------------------------------
fprintf('\n[3] Separation diagnostics\n');
LIM = hp.logit_abs_max;

% (1) eta / gamma magnitudes -- the headline. Broken run hit ~5e11.
eta_s   = model.getEtaIJSamples();     % [n x N x N]
gam_s   = model.getGammaKLSamples();   % [n x K x K]
max_eta = max(abs(eta_s(:)));
max_gam = max(abs(gam_s(:)));
fprintf('    (1) max|eta| = %.3g   max|gamma| = %.3g   (broken run: ~5e11; cap=%.0f)\n', ...
    max_eta, max_gam, LIM);
ok_mag = isfinite(max_eta) && isfinite(max_gam) && max_eta < LIM*0.999 && max_gam < LIM*0.999;
S = add(S, 'eta/gamma bounded (not diverging)', ok_mag, ...
    sprintf('max|eta|=%.3g max|gamma|=%.3g', max_eta, max_gam));

% (2) prior variances should SETTLE BELOW their caps (pinned at cap = still straining)
try
    te = model.getTauEta2KLSamples();      % [n x K x K]
    sg = model.getSigmaGamma2KLSamples();  % [n x K x K]
    max_te = max(te(:)); max_sg = max(sg(:));
    pin_te = max_te >= hp.tau_eta2_max*0.98;
    pin_sg = max_sg >= hp.sigma_gamma2_max*0.98;
    ok_var = ~pin_te && ~pin_sg;   % pass only if BOTH settled below their caps
    fprintf('    (2) max tau_eta2 = %.3f (cap %.0f)%s   max sigma_gamma2 = %.3f (cap %.0f)%s\n', ...
        max_te, hp.tau_eta2_max, ternary(pin_te,' [PINNED]',''), ...
        max_sg, hp.sigma_gamma2_max, ternary(pin_sg,' [PINNED]',''));
    if ~ok_var
        fprintf(['        note: a variance pinned at its cap means separation is still\n' ...
                 '        straining the belt. At 30 subjects this can be expected; the\n' ...
                 '        136-subject cohort has milder separation and should relax it.\n']);
    end
    S = add(S, 'logit-scale variances settled below caps', ok_var, ...
        sprintf('tau_eta2=%.2f%s sigma_gamma2=%.2f%s', ...
        max_te, ternary(pin_te,'(pinned)',''), max_sg, ternary(pin_sg,'(pinned)','')));
catch ME
    S = add(S, 'logit-scale variances settled below caps', false, ME.message);
end

% (3) graded coupling uncertainty: w posterior means should NOT all sit at 0/1
w = results.w_indicators_mean; wv = w(:); wv = wv(isfinite(wv));
frac_graded = mean(wv > 0.05 & wv < 0.95);
frac_rail   = mean(wv < 0.01 | wv > 0.99);
edges = 0:0.1:1; h = histcounts(wv, edges);
fprintf('    (3) coupling posterior-mean distribution (w):\n');
fprintf('        graded (0.05-0.95): %.1f%%   railed (<0.01 or >0.99): %.1f%%\n', ...
    100*frac_graded, 100*frac_rail);
fprintf('        histogram 0..1 by 0.1: %s\n', mat2str(h));
S = add(S, 'coupling probabilities show graded uncertainty', frac_graded > 0.02, ...
    sprintf('%.1f%% graded', 100*frac_graded));

% (4) GP amplitude still healthy (regression check: fix did not disturb it)
try
    sf2 = model.getSigmaF2Samples(); pairs = model.getNetworkPairs();
    pm = zeros(numel(pairs),1); ac = zeros(numel(pairs),1);
    for p = 1:numel(pairs)
        c = squeeze(sf2(:, pairs{p}(1), pairs{p}(2)));
        pm(p) = mean(c); ac(p) = lag1acf(c);
    end
    ok_gp = max(pm) < 10 && mean(ac) > -0.2;
    fprintf('    (4) sigma_f2 mean in [%.3f, %.3f], mean lag-1 acf %.3f (regression check)\n', ...
        min(pm), max(pm), mean(ac));
    S = add(S, 'GP amplitude still healthy', ok_gp, ...
        sprintf('max mean %.3f, acf %.3f', max(pm), mean(ac)));
catch ME
    S = add(S, 'GP amplitude still healthy', false, ME.message);
end

% (5) no NaN/Inf anywhere important
ok_fin = all(isfinite(w(:))) && all(isfinite(eta_s(:))) && all(isfinite(gam_s(:))) && ...
         all(isfinite(results.region_coupling_strength.coupling_strength(:)));
fprintf('    (5) all key arrays finite: %s\n', ternary(ok_fin,'YES','NO'));
S = add(S, 'no NaN/Inf', ok_fin, '');

%% ---- save + summary ---------------------------------------------------
try
    diag_meta = DIAG; %#ok<NASGU>
    save(DIAG.out_file, 'results', 'diag_meta', 'max_eta', 'max_gam', ...
        'frac_graded', 'frac_rail', '-v7.3');
    fprintf('\n[4] Saved to %s\n', DIAG.out_file);
catch ME
    fprintf(2, '\n[4] Save failed: %s\n', ME.message);
end

fprintf('\n===============================================================\n');
fprintf(' DIAGNOSTIC SUMMARY  (total %.1f min)\n', toc(t_all)/60);
fprintf('===============================================================\n');
all_pass = true;
for i = 1:numel(S)
    tag = ternary(S(i).pass, 'PASS', 'FAIL'); all_pass = all_pass && S(i).pass;
    if isempty(S(i).detail), fprintf('  [%s] %s\n', tag, S(i).name);
    else, fprintf('  [%s] %s  (%s)\n', tag, S(i).name, S(i).detail); end
end
fprintf('---------------------------------------------------------------\n');
if all_pass
    fprintf('  OVERALL: GUARDRAILS WORKING -- separation is controlled.\n');
    fprintf('  Next: decide MCMC length (C3), then the full 136 run.\n');
else
    fprintf('  OVERALL: NOT RESOLVED -- inspect the failing checks above.\n');
    fprintf('  If eta/gamma still hit the cap, psi_max is too loose or another\n');
    fprintf('  path writes the linear predictor without clamping.\n');
end
fprintf('===============================================================\n\n');

%% ============================ helpers =================================
function out = ternary(c, a, b)
    if c, out = a; else, out = b; end
end
function v = getfield_first(St, names)
    v = [];
    for i = 1:numel(names), if isfield(St, names{i}), v = St.(names{i}); return; end, end
end
function a = lag1acf(x)
    x = x(:); x = x - mean(x); d = sum(x.^2);
    if d <= 0, a = 0; else, a = sum(x(1:end-1).*x(2:end)) / d; end
end