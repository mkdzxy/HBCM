function B = generate_nonlinear_benchmark(varargin)
% GENERATE_NONLINEAR_BENCHMARK  Synthetic SC-FC data from a NONLINEAR
% generative network model with sigmoidal synaptic coupling, for benchmarking
% HBCM in response to Reviewer 2, Comment 3.
%
% The generator is a stochastic network model that extends the linear model
% of Eq. 5 (a multivariate Ornstein-Uhlenbeck process) by replacing the LINEAR
% coupling C*x with SIGMOIDAL coupling C*phi(x), phi = tanh:
%
%     dx_i = ( -x_i/tau + G * sum_j C_ij * phi(x_j) ) dt + sigma dW_i
%
% This is exactly the "sigmoid (synaptic) coupling" the reviewer asked for: a
% generative process that is genuinely nonlinear and does NOT match HBCM's
% Gaussian/parametric assumptions. FC is the (Fisher-z) correlation of the
% simulated time series. Coupled connections take their FC from these dynamics;
% uncoupled connections take null noise, giving a per-connection ground truth
% for the spike-and-slab, exactly as in the Section 3.1 validation.
%
% Name-value options (all optional):
%   'N'        number of regions            (default 40)
%   'K'        number of networks           (default 4)
%   'S'        number of subjects           (default 30)
%   'rho'      fraction of coupled connections (default 0.5)
%   'G'        global coupling gain         (default 1.2; >~1 needs tanh to be stable)
%   'sigma'    noise s.d.                   (default 0.5)
%   'tau'      decay time constant          (default 1.0)
%   'dt'       integration step             (default 0.01)
%   'T'        simulated duration           (default 200)
%   'transient' steps dropped before FC     (default 2000)
%   'sub_step' downsample for FC (steps)    (default 50)
%   'nonlinear' true=tanh, false=linear     (default true)  % linear = Eq.5 contrast
%   'sc_var'   subject SC perturbation s.d. (default 0.05)
%   'noise_z'  uncoupled FC noise s.d.      (default 0.15)
%   'seed'     RNG seed                     (default 1)
%
% Returns struct B with:
%   B.z_data              [S x N x N] Fisher-z FC (HBCM input)
%   B.x_data              [S x N x N] structural connectivity (HBCM input)
%   B.network_assignment  [N x 1] network labels 1..K
%   B.ground_truth        [N x N] logical, true = coupled connection
%   B.coupled_frac, B.corr_sc_fc_coupled, B.corr_sc_fc_uncoupled, B.params
%
% Feed z_data/x_data/network_assignment to HierarchicalSpikeSlab_MCMC, then
% score the recovered coupling (results.w_indicators_mean, averaged over
% subjects) against B.ground_truth with an ROC/AUC. Run with 'nonlinear',false
% to get the matched linear (Eq. 5) baseline for contrast.

p = inputParser;
p.addParameter('N',40); p.addParameter('K',4); p.addParameter('S',30);
p.addParameter('rho',0.5); p.addParameter('G',1.2); p.addParameter('sigma',0.5);
p.addParameter('tau',1.0); p.addParameter('dt',0.01); p.addParameter('T',200);
p.addParameter('transient',2000); p.addParameter('sub_step',50);
p.addParameter('nonlinear',true); p.addParameter('sc_var',0.05);
p.addParameter('noise_z',0.15); p.addParameter('seed',1);
p.parse(varargin{:}); o = p.Results;

rng(o.seed, 'twister');
N = o.N; K = o.K; S = o.S;
if mod(N,K) ~= 0, error('N must be divisible by K.'); end

% coupling nonlinearity
if o.nonlinear, phi = @(v) tanh(v); else, phi = @(v) v; end

% ---- network assignment (K equal blocks) ----
netid = reshape(repmat(1:K, N/K, 1), [], 1);   % [N x 1]

% ---- template SC: dense within-network, sparse between ----
C = zeros(N);
for i = 1:N
    for j = i+1:N
        pedge = 0.6*(netid(i)==netid(j)) + 0.1*(netid(i)~=netid(j));
        if rand < pedge
            wgt = rand;
            C(i,j) = wgt; C(j,i) = wgt;
        end
    end
end
% row-normalized copy drives the dynamics (bounds network input)
rs = sum(C,2); rs(rs==0) = 1;
Crn = C ./ rs;

% ---- fixed coupled/uncoupled labels on the upper triangle ----
iu = find(triu(true(N),1));                 % linear indices, upper triangle
coupled_vec = rand(numel(iu),1) < o.rho;
GT = false(N); GT(iu) = coupled_vec; GT = GT | GT';

nsteps = round(o.T/o.dt);
sq = sqrt(o.dt);

z_data = zeros(S,N,N);
x_data = zeros(S,N,N);
cc_all = []; cu_all = [];

for s = 1:S
    % subject-specific SC perturbation (symmetric, zero diagonal)
    Cs = Crn .* (1 + o.sc_var*randn(N));
    Cs = (Cs + Cs')/2; Cs(1:N+1:end) = 0;

    % integrate the SDE (Euler-Maruyama)
    x = zeros(N,1);
    rec = zeros(nsteps, N);
    for t = 1:nsteps
        x = x + o.dt*(-x/o.tau + o.G*(Cs*phi(x))) + o.sigma*sq*randn(N,1);
        rec(t,:) = x';
    end

    % FC = Fisher-z correlation of the downsampled post-transient series
    keep = rec(o.transient+1:o.sub_step:end, :);
    FC = corr(keep);
    FC(1:N+1:end) = 0;
    FCz = atanh(min(max(FC,-0.999),0.999));

    % build observed FC: coupled -> dynamical FC; uncoupled -> null noise
    zmat = zeros(N);
    zc = FCz(iu);
    zu = o.noise_z*randn(numel(iu),1);
    vals = zc; vals(~coupled_vec) = zu(~coupled_vec);
    zmat(iu) = vals; zmat = zmat + zmat';

    % observed SC (raw template; synthetic SC is NOT log-transformed, per C5)
    xmat = C;

    z_data(s,:,:) = zmat;
    x_data(s,:,:) = xmat;

    % diagnostics: across-connection SC-FC relationship this subject
    scv = C(iu);
    cc_all(end+1) = corr(scv(coupled_vec),  zc(coupled_vec));   %#ok<AGROW>
    cu_all(end+1) = corr(scv(~coupled_vec), zu(~coupled_vec));  %#ok<AGROW>
end

B.z_data = z_data;
B.x_data = x_data;
B.network_assignment = netid;
B.ground_truth = GT;
B.coupled_frac = mean(coupled_vec);
B.corr_sc_fc_coupled   = mean(cc_all);
B.corr_sc_fc_uncoupled = mean(cu_all);
B.params = o;

fprintf(['[benchmark] %s model | N=%d K=%d S=%d | coupled %.0f%% | ' ...
         'corr(SC,FC): coupled %+.3f, uncoupled %+.3f\n'], ...
    ternary(o.nonlinear,'NONLINEAR tanh','LINEAR (Eq.5)'), N, K, S, ...
    100*B.coupled_frac, B.corr_sc_fc_coupled, B.corr_sc_fc_uncoupled);
end

function out = ternary(c,a,b)
    if c, out = a; else, out = b; end
end
