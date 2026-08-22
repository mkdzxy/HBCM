%% =======================================================================
%% run_convergence_diagnostics.m
%% =======================================================================
%% WHY v2
%%   v1 centred only the ONE global flat direction (zeta vs gamma). That fixed
%%   zeta completely (R-hat 2.41 -> 1.01) but left gamma failing (1.28) and
%%   alpha failing badly (6.28), because the model has 153 ADDITIONAL per-pair
%%   flat directions that v1 did not touch:
%%
%%     (a) coupling logit  = gamma_kl + eta_ij + zeta_s
%%         -> for each pair, moving a constant between gamma_kl and the eta_ij
%%            of that pair leaves the likelihood unchanged.
%%     (b) FC mean         = alpha_kl + f_kl(x)          [class line ~1961]
%%         -> for each pair, moving a constant between alpha_kl and the GP
%%            level f_kl leaves the likelihood unchanged.
%%
%%   Only the SUMS are identified. This script reports the identified
%%   combinations, which is what the manuscript should quote.
%%
%%   It also adds the check that matters most for the paper: direct
%%   chain-to-chain agreement on the QUANTITIES ACTUALLY REPORTED (coupling
%%   probability map, regional coupling strength, connection density). Those
%%   are functions of identified combinations, so they are the honest evidence
%%   of reproducibility.
%%
%% USAGE
%%   Edit CFG, then:  run_convergence_diagnostics
%%   Chains are loaded one at a time. Peak memory ~3.5 GB with eta enabled.
%% =======================================================================

clear; close all; clc;

%% ------------------------------- CONFIG --------------------------------
CFG.files = { './results_bayesian_model/mcmc_results_chain1.mat', ...
              './results_bayesian_model/mcmc_results_chain2.mat' };
CFG.fix_gamma_with_eta = true;   % load eta to build the identified gamma.
                                 % Adds ~1 GB peak and a few minutes.
CFG.rhat_threshold = 1.1;
CFG.ess_threshold  = 100;
CFG.eta_chunk = 2000;            % columns per chunk when averaging eta
CFG.out_file = './convergence_diagnostics_v2.mat';
%% -----------------------------------------------------------------------

nchains = numel(CFG.files);
assert(nchains >= 2, 'Need at least 2 chains.');
fprintf('\n===============================================================\n');
fprintf(' CONVERGENCE DIAGNOSTICS v2  (%d chains)\n', nchains);
fprintf('===============================================================\n\n');

P = cell(nchains,1);
REP = cell(nchains,1);

for c = 1:nchains
    f = CFG.files{c};
    assert(exist(f,'file')==2, 'File not found: %s', f);
    fprintf('[chain %d] %s\n', c, f);

    % ---- reported quantities first, then free the memory ----
    t0 = tic;
    Rl = load(f, 'results', 'connection_density');
    rep = struct();
    try
        w = Rl.results.w_indicators_mean;          % [N x N x S]
        rep.wmap = mean(w, 3);                     % subject-averaged [N x N]
        clear w;
    catch, rep.wmap = []; end
    try
        rep.cs = Rl.results.region_coupling_strength.coupling_strength;  % [N x S]
    catch, rep.cs = []; end
    try
        rep.density = Rl.connection_density;
    catch, rep.density = NaN; end
    clear Rl;
    REP{c} = rep;

    % ---- parameter samples ----
    Sl = load(f, 'model');
    mdl = Sl.model; clear Sl;
    p = struct();
    p.n      = mdl.getNumStoredSamples();
    p.pairs  = mdl.getNetworkPairs();
    p.hyper  = mdl.getHyperparameters();
    p.gamma  = mdl.getGammaKLSamples();
    p.zeta   = mdl.getZetaSamples();
    p.sigf2  = mdl.getSigmaF2Samples();
    p.ell    = mdl.getLengthscaleSamples();
    p.taueta = mdl.getTauEta2KLSamples();
    p.siggam = mdl.getSigmaGamma2KLSamples();
    p.alpha  = mdl.getAlphaKLSamples();
    try, p.sigw = mdl.getSigmaWeak2Samples(); catch, p.sigw = []; end

    npair = numel(p.pairs);

    % ---- per-pair GP level: mean f at the inducing points ----
    p.fmean = nan(p.n, npair);
    try
        FG = mdl.getGPInducingPointSamples();      % Map: 'k_l' -> [n x n_ind]
        for q = 1:npair
            key = sprintf('%d_%d', p.pairs{q}(1), p.pairs{q}(2));
            if isKey(FG, key)
                A = FG(key);
                if ~isempty(A), p.fmean(:,q) = mean(A(1:p.n,:), 2); end
            end
        end
        clear FG;
    catch ME
        fprintf('   (GP inducing samples unavailable: %s)\n', ME.message);
    end

    % ---- per-pair eta level (for the identified gamma) ----
    p.etamean = nan(p.n, npair);
    if CFG.fix_gamma_with_eta
        try
            cmap = mdl.getConnectionMap();
            E = mdl.getEtaIJSamples();             % [n x N x N]
            Nn = size(E,2);
            Eflat = reshape(E, p.n, []);           % [n x N*N] (view)
            for q = 1:npair
                key = sprintf('%d_%d', p.pairs{q}(1), p.pairs{q}(2));
                if ~isKey(cmap, key), continue; end
                conn = cmap(key);                  % [n_conn x 2] = (i,j)
                if isempty(conn), continue; end
                idx = sub2ind([Nn Nn], conn(:,1), conn(:,2));
                acc = zeros(p.n,1);
                for a = 1:CFG.eta_chunk:numel(idx)
                    b = min(a+CFG.eta_chunk-1, numel(idx));
                    acc = acc + sum(Eflat(:, idx(a:b)), 2);
                end
                p.etamean(:,q) = acc / numel(idx);
            end
            clear E Eflat cmap;
        catch ME
            fprintf('   (eta unavailable, gamma stays raw: %s)\n', ME.message);
        end
    end

    clear mdl;
    P{c} = p;
    fprintf('   %d samples, %d pairs  (%.1f s)\n', p.n, npair, toc(t0));
end

nmin = min(cellfun(@(x) x.n, P));
hp = P{1}.hyper;
npair = numel(P{1}.pairs);
K = size(P{1}.gamma,2);
lin = zeros(npair,1);
for i = 1:npair, lin(i) = sub2ind([K K], P{1}.pairs{i}(1), P{1}.pairs{i}(2)); end

fprintf('\nGuardrails: psi_max=%g, tau_eta2_max=%g, sigma_gamma2_max=%g\n\n', ...
    hp.psi_max, hp.tau_eta2_max, hp.sigma_gamma2_max);

%% -------------- build identified (non-degenerate) versions --------------
for c = 1:nchains
    z = P{c}.zeta(1:nmin,:);
    g = reshape(P{c}.gamma(1:nmin,:,:), nmin, []);   g = g(:,lin);   % [n x npair]
    a = reshape(P{c}.alpha(1:nmin,:,:), nmin, []);   a = a(:,lin);

    % (1) global: zeta to mean zero, offset into gamma
    off = mean(z,2);
    P{c}.zeta_c  = z - off;
    P{c}.gamma_g = g + off;                          % global-centred gamma

    % (2) per-pair: gamma_kl + mean(eta in pair)  -> identified coupling level
    em = P{c}.etamean(1:nmin,:);
    if all(isnan(em(:)))
        P{c}.gamma_id = [];
    else
        P{c}.gamma_id = P{c}.gamma_g + em;
    end

    % (3) per-pair: alpha_kl + mean(f_kl)  -> identified FC baseline
    fm = P{c}.fmean(1:nmin,:);
    if all(isnan(fm(:)))
        P{c}.alpha_id = [];
    else
        P{c}.alpha_id = a + fm;
    end

    P{c}.gamma_raw = g;
    P{c}.alpha_raw = a;
    P{c}.zeta_raw  = z;
end

%% ----------------------------- R-hat / ESS ------------------------------
R = struct('name',{},'rhat_max',{},'rhat_med',{},'ess_min',{},'ess_med',{},'pass',{},'note',{});

R = add_block(R,'zeta_s  RAW',              stack(P,'zeta_raw',nmin),  CFG, 'degenerate');
R = add_block(R,'zeta_s  identified',       stack(P,'zeta_c',nmin),    CFG, '');
R = add_block(R,'gamma_kl RAW',             stack(P,'gamma_raw',nmin), CFG, 'degenerate');
R = add_block(R,'gamma_kl global-centred',  stack(P,'gamma_g',nmin),   CFG, 'partial');
if ~isempty(P{1}.gamma_id)
    R = add_block(R,'gamma_kl identified',  stack(P,'gamma_id',nmin),  CFG, '');
end
R = add_block(R,'alpha_kl RAW',             stack(P,'alpha_raw',nmin), CFG, 'degenerate');
if ~isempty(P{1}.alpha_id)
    R = add_block(R,'alpha_kl identified',  stack(P,'alpha_id',nmin),  CFG, '');
end
R = add_block(R,'sigma_f2 (GP amplitude)',  stack3(P,'sigf2',nmin,lin), CFG,'slow');
R = add_block(R,'lengthscale',              stack3(P,'ell',nmin,lin),   CFG,'slow');
R = add_block(R,'tau_eta2',                 stack3(P,'taueta',nmin,lin),CFG,'');
R = add_block(R,'sigma_gamma2',             stack3(P,'siggam',nmin,lin),CFG,'');
if ~isempty(P{1}.sigw)
    R = add_block(R,'sigma_weak2',          stack(P,'sigw',nmin),       CFG,'');
end

%% -------------------------- variance caps ------------------------------
fprintf('---------------------------------------------------------------\n');
fprintf(' VARIANCE CAPS\n');
fprintf('---------------------------------------------------------------\n');
cap = struct();
for nm = {'taueta','siggam'}
    key = nm{1};
    if strcmp(key,'taueta'), cv = hp.tau_eta2_max; lb='tau_eta2';
    else,                    cv = hp.sigma_gamma2_max; lb='sigma_gamma2'; end
    v = [];
    for c = 1:nchains
        A = P{c}.(key)(1:nmin,:,:); v = [v; A(:)]; %#ok<AGROW>
    end
    v = v(isfinite(v));
    fa = mean(v >= 0.98*cv);
    fprintf('  %-13s max=%.3f (cap %.0f) median=%.3f  %.1f%% of draws at cap\n', ...
        lb, max(v), cv, median(v), 100*fa);
    cap.(lb) = struct('max',max(v),'median',median(v),'cap',cv,'frac',fa);
end
fprintf('\n');

%% ------- chain-to-chain agreement on the REPORTED quantities ------------
fprintf('---------------------------------------------------------------\n');
fprintf(' REPRODUCIBILITY OF REPORTED QUANTITIES (chain 1 vs chain 2)\n');
fprintf(' These are functions of identified combinations and are what the\n');
fprintf(' manuscript reports. This is the evidence to quote.\n');
fprintf('---------------------------------------------------------------\n');
agree = struct();
if ~isempty(REP{1}.wmap) && ~isempty(REP{2}.wmap)
    A = REP{1}.wmap; B = REP{2}.wmap;
    m = ~eye(size(A,1));
    r = corr(A(m), B(m));
    agree.wmap = struct('r',r,'mad',mean(abs(A(m)-B(m))),'maxad',max(abs(A(m)-B(m))));
    fprintf('  coupling probability map : r = %.5f | mean|diff| = %.5f | max|diff| = %.4f\n', ...
        r, agree.wmap.mad, agree.wmap.maxad);
end
if ~isempty(REP{1}.cs) && ~isempty(REP{2}.cs)
    A = REP{1}.cs(:); B = REP{2}.cs(:);
    r = corr(A,B);
    agree.cs = struct('r',r,'mad',mean(abs(A-B)),'maxad',max(abs(A-B)));
    fprintf('  regional coupling strength: r = %.5f | mean|diff| = %.5f | max|diff| = %.4f\n', ...
        r, agree.cs.mad, agree.cs.maxad);
end
d1 = REP{1}.density; d2 = REP{2}.density;
if ~isempty(d1) && ~isempty(d2)
    d1 = d1(isfinite(d1)); d2 = d2(isfinite(d2));
    if ~isempty(d1) && ~isempty(d2)
        m1 = mean(d1(:)); m2 = mean(d2(:));
        agree.density = [m1 m2];
        fprintf('  connection density (mean): %.5f vs %.5f  (diff %.6f, %.3f%%)\n', ...
            m1, m2, abs(m1-m2), 100*abs(m1-m2)/mean([m1 m2]));
        if numel(d1) == numel(d2) && numel(d1) > 1
            agree.density_r = corr(d1(:), d2(:));
            fprintf('  connection density (matrix): r = %.5f | mean|diff| = %.5f\n', ...
                agree.density_r, mean(abs(d1(:)-d2(:))));
        end
    end
end
fprintf('\n');

%% ------------------------------ summary --------------------------------
fprintf('---------------------------------------------------------------\n');
fprintf(' SUMMARY  (R-hat < %.2f, ESS > %d)\n', CFG.rhat_threshold, CFG.ess_threshold);
fprintf('---------------------------------------------------------------\n');
fprintf('  %-28s %8s %8s %8s %8s  %s\n','parameter','Rhat max','Rhat med','ESS min','ESS med','note');
for i = 1:numel(R)
    mark = '   '; if ~R(i).pass, mark = ' ! '; end
    fprintf('%s%-28s %8.3f %8.3f %8.0f %8.0f  %s\n', mark, R(i).name, ...
        R(i).rhat_max, R(i).rhat_med, R(i).ess_min, R(i).ess_med, R(i).note);
end
fprintf(['\nRows tagged "degenerate" measure likelihood-invariant directions and\n' ...
         'are EXPECTED to fail. Rows tagged "slow" are GP hyperparameters, which\n' ...
         'mix slowly by nature. Judge convergence on the "identified" rows and on\n' ...
         'the reproducibility block above.\n']);
fprintf('===============================================================\n\n');

try
    diag_table = R; cap_assessment = cap; agreement = agree; cfg_used = CFG; %#ok<NASGU>
    save(CFG.out_file,'diag_table','cap_assessment','agreement','cfg_used');
    fprintf('Saved: %s\n\n', CFG.out_file);
catch ME
    fprintf(2,'Save failed: %s\n', ME.message);
end

%% ============================== helpers ================================
function M = stack(P, field, nmin)
% [nchains x nmin x npar] from an [n x npar] field (vectors allowed)
    nch = numel(P);
    A1 = P{1}.(field); if isvector(A1), A1 = A1(:); end
    npar = size(A1,2);
    M = zeros(nch, nmin, npar);
    for c = 1:nch
        A = P{c}.(field); if isvector(A), A = A(:); end
        M(c,:,:) = reshape(A(1:nmin,:), 1, nmin, npar);
    end
end

function M = stack3(P, field, nmin, lin)
% [nchains x nmin x npair] from an [n x K x K] field restricted to valid pairs
    nch = numel(P);
    npar = numel(lin);
    M = zeros(nch, nmin, npar);
    for c = 1:nch
        A = reshape(P{c}.(field)(1:nmin,:,:), nmin, []);
        M(c,:,:) = reshape(A(:,lin), 1, nmin, npar);
    end
end

function R = add_block(R, name, M, CFG, note)
    npar = size(M,3);
    rh = nan(npar,1); es = nan(npar,1);
    for p = 1:npar
        ch = squeeze(M(:,:,p));
        if size(ch,2) == 1, ch = ch'; end
        if all(~isfinite(ch(:))), continue; end
        if std(ch(:),0,'omitnan') < 1e-12
            rh(p) = 1; es(p) = numel(ch); continue;
        end
        rh(p) = split_rhat(ch); es(p) = ess_multichain(ch);
    end
    rh = rh(isfinite(rh)); es = es(isfinite(es));
    if isempty(rh), rh = NaN; end
    if isempty(es), es = NaN; end
    pass = (max(rh) < CFG.rhat_threshold) && (min(es) > CFG.ess_threshold);
    R(end+1) = struct('name',name,'rhat_max',max(rh),'rhat_med',median(rh), ...
        'ess_min',min(es),'ess_med',median(es),'pass',pass,'note',note);
end

function r = split_rhat(ch)
    [~,n] = size(ch); h = floor(n/2);
    if h < 2, r = NaN; return; end
    s = [ch(:,1:h); ch(:,h+1:2*h)];
    W = mean(var(s,0,2));
    if W <= 0, r = 1; return; end
    B = h * var(mean(s,2),0,1);
    r = sqrt(((h-1)/h*W + B/h)/W);
end

function e = ess_multichain(ch)
    [m,n] = size(ch);
    if n < 10, e = NaN; return; end
    W = mean(var(ch,0,2));
    if W <= 0, e = m*n; return; end
    B = n * var(mean(ch,2),0,1);
    vp = (n-1)/n*W + B/n;
    maxlag = min(n-2, 400);
    ac = zeros(m, maxlag+1);
    for j = 1:m
        x = ch(j,:) - mean(ch(j,:));
        if sum(x.^2) <= 0, continue; end
        for t = 0:maxlag, ac(j,t+1) = sum(x(1:end-t).*x(1+t:end)); end
        ac(j,:) = ac(j,:)/n;
    end
    rho = zeros(maxlag+1,1);
    for t = 1:maxlag, rho(t) = 1 - (W - mean(ac(:,t+1)))/vp; end
    tot = 0;
    for t = 1:2:maxlag-1
        ps = rho(t) + rho(t+1);
        if ps < 0, break; end
        tot = tot + ps;
    end
    tau = 1 + 2*tot;
    if ~isfinite(tau) || tau < 1, tau = 1; end
    e = min(m*n/tau, m*n);
end