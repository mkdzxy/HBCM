%% =======================================================================
%% run_pair_convergence_diagnostic.m
%% =======================================================================
%% PURPOSE
%%   The v2 summary showed MEDIAN R-hat of 1.00-1.05 across the 153 network
%%   pairs but a failing MAXIMUM. So convergence is fine for most pairs and
%%   poor for a minority. This script identifies WHICH pairs and tests the
%%   obvious explanation: pairs with few constituent connections carry little
%%   information, so their pair-level parameters mix slowly.
%%
%%   If that relationship holds, the manuscript can state a specific,
%%   explainable limitation ("convergence was slower for network pairs with
%%   few connections") instead of an unexplained failure. If it does NOT
%%   hold, that is worth knowing too, and this script says so plainly.
%%
%%   Cheap: no MCMC, just re-reads the two saved chains.
%%
%% USAGE   edit CFG, then:  run_pair_convergence_diagnostic
%% =======================================================================

clear; close all; clc;

CFG.files = { './results_bayesian_model/mcmc_results_chain1.mat', ...
              './results_bayesian_model/mcmc_results_chain2.mat' };
CFG.rhat_threshold = 1.1;
CFG.n_worst = 12;                 % how many worst pairs to list
CFG.out_file = './pair_convergence_diagnostic.mat';

nch = numel(CFG.files);
fprintf('\n===============================================================\n');
fprintf(' PAIR-LEVEL CONVERGENCE DIAGNOSTIC\n');
fprintf('===============================================================\n\n');

P = cell(nch,1);
for c = 1:nch
    f = CFG.files{c};
    assert(exist(f,'file')==2,'File not found: %s',f);
    fprintf('[chain %d] loading %s\n', c, f);
    Sl = load(f,'model'); mdl = Sl.model; clear Sl;
    p = struct();
    p.n     = mdl.getNumStoredSamples();
    p.pairs = mdl.getNetworkPairs();
    p.hyper = mdl.getHyperparameters();
    p.gamma = mdl.getGammaKLSamples();
    p.alpha = mdl.getAlphaKLSamples();
    p.sigf2 = mdl.getSigmaF2Samples();
    p.ell   = mdl.getLengthscaleSamples();
    p.tau   = mdl.getTauEta2KLSamples();
    npair   = numel(p.pairs);

    % connections per pair
    cmap = mdl.getConnectionMap();
    p.nconn = zeros(npair,1);
    for q = 1:npair
        key = sprintf('%d_%d', p.pairs{q}(1), p.pairs{q}(2));
        if isKey(cmap,key), p.nconn(q) = size(cmap(key),1); end
    end

    % per-pair GP level for the identified alpha
    p.fmean = nan(p.n, npair);
    try
        FG = mdl.getGPInducingPointSamples();
        for q = 1:npair
            key = sprintf('%d_%d', p.pairs{q}(1), p.pairs{q}(2));
            if isKey(FG,key)
                A = FG(key);
                if ~isempty(A), p.fmean(:,q) = mean(A(1:p.n,:),2); end
            end
        end
        clear FG;
    catch, end

    clear mdl cmap;
    P{c} = p;
end

nmin  = min(cellfun(@(x)x.n,P));
pairs = P{1}.pairs;
npair = numel(pairs);
K     = size(P{1}.gamma,2);
hp    = P{1}.hyper;
lin   = zeros(npair,1);
for q = 1:npair, lin(q) = sub2ind([K K], pairs{q}(1), pairs{q}(2)); end
nconn = P{1}.nconn;

fprintf('\n%d pairs | connections per pair: min %d, median %d, max %d\n\n', ...
    npair, min(nconn), round(median(nconn)), max(nconn));

% ---- per-pair R-hat for four quantities ----
names = {'gamma_id','alpha_id','sigma_f2','lengthscale'};
RH = nan(npair, numel(names));
tau_at_cap = nan(npair,1);

for q = 1:npair
    % identified alpha = alpha_kl + mean f_kl
    a = zeros(nch,nmin); g = zeros(nch,nmin);
    s = zeros(nch,nmin); e = zeros(nch,nmin); t = [];
    ok_a = true;
    for c = 1:nch
        A = reshape(P{c}.alpha(1:nmin,:,:),nmin,[]); a(c,:) = A(:,lin(q))';
        G = reshape(P{c}.gamma(1:nmin,:,:),nmin,[]); g(c,:) = G(:,lin(q))';
        S2= reshape(P{c}.sigf2(1:nmin,:,:),nmin,[]); s(c,:) = S2(:,lin(q))';
        E = reshape(P{c}.ell(1:nmin,:,:),nmin,[]);   e(c,:) = E(:,lin(q))';
        T = reshape(P{c}.tau(1:nmin,:,:),nmin,[]);   t = [t; T(:,lin(q))]; %#ok<AGROW>
        fm = P{c}.fmean(1:nmin,q)';
        if all(isnan(fm)), ok_a = false; else, a(c,:) = a(c,:) + fm; end
    end
    RH(q,1) = split_rhat(g);
    if ok_a, RH(q,2) = split_rhat(a); end
    RH(q,3) = split_rhat(s);
    RH(q,4) = split_rhat(e);
    tau_at_cap(q) = mean(t >= 0.98*hp.tau_eta2_max);
end

% ---- does R-hat track pair size? ----
fprintf('---------------------------------------------------------------\n');
fprintf(' DOES POOR MIXING TRACK PAIR SIZE?\n');
fprintf('---------------------------------------------------------------\n');
fprintf('  %-13s %10s %10s   %s\n','quantity','rho(Rhat,','n_conn)','interpretation');
for k = 1:numel(names)
    v = RH(:,k);
    m = isfinite(v);
    if nnz(m) < 5, continue; end
    rho = corr(v(m), nconn(m), 'type','Spearman');
    if rho < -0.3
        interp = 'yes: small pairs mix worse';
    elseif rho > 0.3
        interp = 'inverted: LARGE pairs mix worse';
    else
        interp = 'no clear size relationship';
    end
    fprintf('  %-13s %19.3f   %s\n', names{k}, rho, interp);
end

% ---- worst pairs ----
worst_score = max(RH(:,[1 2 3 4]),[],2,'omitnan');
[~,ord] = sort(worst_score,'descend','MissingPlacement','last');
fprintf('\n---------------------------------------------------------------\n');
fprintf(' WORST %d PAIRS (by max R-hat across the four quantities)\n', CFG.n_worst);
fprintf('---------------------------------------------------------------\n');
fprintf('  %-9s %7s %9s %9s %9s %9s %9s\n', ...
    'pair','n_conn','gamma_id','alpha_id','sigma_f2','ell','tau@cap');
for ii = 1:min(CFG.n_worst,npair)
    q = ord(ii);
    fprintf('  %-9s %7d %9.3f %9.3f %9.3f %9.3f %8.0f%%\n', ...
        sprintf('%d-%d',pairs{q}(1),pairs{q}(2)), nconn(q), ...
        RH(q,1), RH(q,2), RH(q,3), RH(q,4), 100*tau_at_cap(q));
end

% ---- small vs large pairs ----
fprintf('\n---------------------------------------------------------------\n');
fprintf(' SMALL VS LARGE PAIRS (split at the median connection count)\n');
fprintf('---------------------------------------------------------------\n');
med = median(nconn);
small = nconn <= med; large = ~small;
fprintf('  %-13s %22s %22s\n','quantity','small pairs (<=med)','large pairs (>med)');
for k = 1:numel(names)
    v = RH(:,k);
    fprintf('  %-13s   med %.3f  fail %4.0f%%     med %.3f  fail %4.0f%%\n', names{k}, ...
        median(v(small & isfinite(v))), 100*mean(v(small & isfinite(v)) >= CFG.rhat_threshold), ...
        median(v(large & isfinite(v))), 100*mean(v(large & isfinite(v)) >= CFG.rhat_threshold));
end
fprintf('\n  tau_eta2 at cap: small pairs %.0f%% of draws | large pairs %.0f%%\n', ...
    100*mean(tau_at_cap(small)), 100*mean(tau_at_cap(large)));

fprintf('\n---------------------------------------------------------------\n');
fprintf('  Pairs failing R-hat >= %.2f: gamma_id %d/%d, alpha_id %d/%d,\n', ...
    CFG.rhat_threshold, nnz(RH(:,1)>=CFG.rhat_threshold), npair, ...
    nnz(RH(:,2)>=CFG.rhat_threshold), npair);
fprintf('  sigma_f2 %d/%d, lengthscale %d/%d\n', ...
    nnz(RH(:,3)>=CFG.rhat_threshold), npair, nnz(RH(:,4)>=CFG.rhat_threshold), npair);
fprintf('===============================================================\n\n');

try
    pair_rhat = RH; pair_nconn = nconn; pair_list = pairs; %#ok<NASGU>
    tau_cap_frac = tau_at_cap; quantity_names = names; %#ok<NASGU>
    save(CFG.out_file,'pair_rhat','pair_nconn','pair_list','tau_cap_frac','quantity_names');
    fprintf('Saved: %s\n\n', CFG.out_file);
catch ME
    fprintf(2,'Save failed: %s\n', ME.message);
end

%% ------------------------------ helper --------------------------------
function r = split_rhat(ch)
    [~,n] = size(ch); h = floor(n/2);
    if h < 2, r = NaN; return; end
    s = [ch(:,1:h); ch(:,h+1:2*h)];
    W = mean(var(s,0,2));
    if W <= 0 || ~isfinite(W), r = NaN; return; end
    B = h * var(mean(s,2),0,1);
    r = sqrt(((h-1)/h*W + B/h)/W);
end
