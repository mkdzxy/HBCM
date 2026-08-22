%% =======================================================================
%% run_cap_sensitivity.m
%% =======================================================================
%% PURPOSE
%%   The convergence run showed tau_eta2 sitting AT its cap for 52.9% of
%%   draws, so the bound is an active modelling assumption rather than a
%%   numerical safeguard. A reviewer is entitled to ask whether the reported
%%   coupling results depend on the value chosen.
%%
%%   This script refits the model on a subject subset at several values of
%%   tau_eta2_max and compares the resulting coupling probability maps and
%%   regional coupling strengths. Everything else (data, seed, MCMC settings)
%%   is held fixed, so any difference is attributable to the cap alone.
%%
%%   The outcome converts "we imposed a bound" into either
%%     "...and the conclusions are insensitive to it"      (agreement high), or
%%     "...and here is how the results depend on it"       (agreement low).
%%   BOTH are publishable; the second is more work but better found by us
%%   than by a referee.
%%
%% REQUIREMENT
%%   Needs the PATCHED class, in which setHyperparameters MERGES rather than
%%   replaces (the original would silently discard psi_max and the caps, and
%%   the sampler would then error). The script checks this and stops if the
%%   patch is missing.
%%
%% COST
%%   Roughly 1.8 h per cap value at 30 subjects / 1000 iterations, so about
%%   5-6 h for the default three values. Raise n_iterations for a tighter
%%   comparison at proportionally more time.
%%
%% USAGE   edit CFG, then:  run_cap_sensitivity
%% =======================================================================

clear; close all; clc;

%% ------------------------------- CONFIG --------------------------------
CFG.data_file    = './processed_data_391roi_yeo17networks_standard/processed_data.mat';
CFG.n_subjects   = 30;                 % subset keeps this affordable
CFG.caps         = [9 16 25];          % tau_eta2_max values; 16 is the current choice
CFG.n_iterations = 1000;
CFG.burn_in      = 500;
CFG.thin         = 2;
CFG.seed         = 20260722;           % identical across caps: differences are the cap
CFG.out_file     = './cap_sensitivity.mat';
%% -----------------------------------------------------------------------

fprintf('\n===============================================================\n');
fprintf(' TAU_ETA2 CAP SENSITIVITY  (caps: %s)\n', mat2str(CFG.caps));
fprintf('===============================================================\n\n');

% ---- patch check ----
assert(~isempty(which('HierarchicalSpikeSlab_MCMC.m')), 'Class not on path.');
assert(exist(CFG.data_file,'file')==2, 'Data file not found: %s', CFG.data_file);

D = load(CFG.data_file);
z = D.z_data; x = D.x_data;
if isfield(D,'network_assignment_reordered'), na = D.network_assignment_reordered;
else,                                          na = D.network_assignment; end
na = na(:);
nS = min(CFG.n_subjects, size(z,1));
z = z(1:nS,:,:); x = x(1:nS,:,:);
fprintf('Data: S=%d, N=%d, K=%d\n', size(z,1), size(z,2), max(na));
fprintf('MCMC: %d iterations (%d burn-in, thin %d), seed %d\n\n', ...
    CFG.n_iterations, CFG.burn_in, CFG.thin, CFG.seed);

ncap = numel(CFG.caps);
W  = cell(ncap,1);      % subject-averaged coupling probability map
CS = cell(ncap,1);      % regional coupling strength
TA = zeros(ncap,1);     % fraction of tau draws at that cap
DN = zeros(ncap,1);     % mean coupling probability
tim = zeros(ncap,1);

for ii = 1:ncap
    capval = CFG.caps(ii);
    fprintf('---------------------------------------------------------------\n');
    fprintf(' [%d/%d] tau_eta2_max = %g\n', ii, ncap, capval);
    fprintf('---------------------------------------------------------------\n');
    t0 = tic;

    rng(CFG.seed,'twister');                    % identical start for every cap
    model = HierarchicalSpikeSlab_MCMC(z, x, na);

    % verify the merge patch before relying on it
    model.setHyperparameters('tau_eta2_max', capval);
    hp = model.getHyperparameters();
    if ~isfield(hp,'psi_max') || ~isfield(hp,'tau_eta2_max')
        error(['setHyperparameters dropped the guardrails: the class is NOT ' ...
               'the patched version. Update the class before running this.']);
    end
    if abs(hp.tau_eta2_max - capval) > 1e-9
        error('tau_eta2_max was not applied (got %g, wanted %g).', hp.tau_eta2_max, capval);
    end
    fprintf('  guardrails: psi_max=%g tau_eta2_max=%g sigma_gamma2_max=%g\n', ...
        hp.psi_max, hp.tau_eta2_max, hp.sigma_gamma2_max);

    model.fit('n_iterations',CFG.n_iterations,'burn_in',CFG.burn_in, ...
              'thin',CFG.thin,'verbose',true,'progress_interval',200);
    res = model.getResults();

    W{ii}  = mean(res.w_indicators_mean,3);
    CS{ii} = res.region_coupling_strength.coupling_strength;
    DN(ii) = mean(W{ii}(~eye(size(W{ii},1))));
    t = model.getTauEta2KLSamples();
    TA(ii) = mean(t(isfinite(t)) >= 0.98*capval);
    tim(ii) = toc(t0)/60;

    fprintf('  done in %.1f min | mean coupling prob %.4f | tau at cap %.1f%%\n\n', ...
        tim(ii), DN(ii), 100*TA(ii));
    clear model res t;
end

%% ------------------------------ compare --------------------------------
fprintf('===============================================================\n');
fprintf(' SENSITIVITY OF THE REPORTED QUANTITIES TO THE CAP\n');
fprintf('===============================================================\n\n');

fprintf('  %-12s %14s %14s %10s\n','tau_eta2_max','mean coupling','tau at cap','runtime');
for ii = 1:ncap
    fprintf('  %-12g %14.4f %13.1f%% %9.1f m\n', CFG.caps(ii), DN(ii), 100*TA(ii), tim(ii));
end

ref = find(CFG.caps == 16, 1);
if isempty(ref), ref = ceil(ncap/2); end
fprintf('\n  Pairwise agreement of the coupling probability map (reference: cap %g)\n', CFG.caps(ref));
fprintf('  %-22s %10s %12s %12s\n','comparison','r','mean|diff|','max|diff|');
agr = struct('cap',{},'r',{},'mad',{},'maxad',{},'r_cs',{},'mad_cs',{});
m = ~eye(size(W{ref},1));
for ii = 1:ncap
    if ii == ref, continue; end
    A = W{ref}(m); B = W{ii}(m);
    r = corr(A,B); mad = mean(abs(A-B)); mx = max(abs(A-B));
    a2 = CS{ref}(:); b2 = CS{ii}(:);
    r2 = corr(a2,b2); mad2 = mean(abs(a2-b2));
    fprintf('  cap %-4g vs cap %-4g %10.5f %12.5f %12.4f\n', CFG.caps(ii), CFG.caps(ref), r, mad, mx);
    agr(end+1) = struct('cap',CFG.caps(ii),'r',r,'mad',mad,'maxad',mx, ...
                        'r_cs',r2,'mad_cs',mad2); %#ok<AGROW>
end
fprintf('\n  Regional coupling strength\n');
for ii = 1:numel(agr)
    fprintf('  cap %-4g vs cap %-4g   r = %.5f | mean|diff| = %.5f\n', ...
        agr(ii).cap, CFG.caps(ref), agr(ii).r_cs, agr(ii).mad_cs);
end

worst_r = min([agr.r]);
fprintf('\n---------------------------------------------------------------\n');
if worst_r >= 0.99
    fprintf('  VERDICT: results are INSENSITIVE to the cap (worst r = %.5f).\n', worst_r);
    fprintf('  Report the bound as weakly informative and cite this analysis.\n');
elseif worst_r >= 0.95
    fprintf('  VERDICT: mild sensitivity (worst r = %.5f). Report the analysis\n', worst_r);
    fprintf('  and state the range over which conclusions are stable.\n');
else
    fprintf('  VERDICT: MATERIAL sensitivity (worst r = %.5f). The cap affects\n', worst_r);
    fprintf('  the reported coupling. This must be discussed openly, and the\n');
    fprintf('  choice of bound justified on grounds other than convenience.\n');
end
fprintf('===============================================================\n\n');

try
    caps = CFG.caps; wmaps = W; coupling_strengths = CS; %#ok<NASGU>
    tau_at_cap = TA; mean_coupling = DN; agreement = agr; cfg_used = CFG; %#ok<NASGU>
    save(CFG.out_file,'caps','wmaps','coupling_strengths','tau_at_cap', ...
         'mean_coupling','agreement','cfg_used','-v7.3');
    fprintf('Saved: %s\n\n', CFG.out_file);
catch ME
    fprintf(2,'Save failed: %s\n', ME.message);
end
