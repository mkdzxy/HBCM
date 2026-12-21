function [z,x,network,truth] = hbcm_simulate(form,snr)
% Table 1. The order of the random draws is part of the simulation design.
% truth is pair by participant, in MATLAB upper-triangle order.
forms = {'linear','sigmoid','quadratic','exponential','sinusoidal','cosine'};
assert(ismember(string(form),["linear","sigmoid","quadratic","sinusoidal","mixed","random"]));
assert(isscalar(snr) && ismember(snr,[.3 .5 .8]));
old = rng; cleanup = onCleanup(@()rng(old));
rng(1,'twister');
S = 30; N = 40; K = 4;
network = repelem((1:K)',N/K);
alpha = zeros(K);
for k=1:K
    for l=k:K
        alpha(k,l) = .3+.1*randn;
        alpha(l,k) = alpha(k,l);
    end
end
noise = sqrt((mean(alpha(:))+.5)^2*.5*(1/snr-1));
curves = repmat({char(form)},K,K);
if strcmp(form,'mixed')
    for k=1:K
        for l=k:K
            curves{k,l} = forms{randi(6)};
        end
    end
end
gamma = zeros(K,K,S);
for s=1:S
    for k=1:K
        for l=k:K
            gamma(k,l,s) = (k==l)-.5+sqrt(.5)*randn;
        end
    end
end
% Generate pairs in row order, then map them into the sampler's order.
[j,i] = find(tril(true(N),-1));
E = numel(i); k = network(i); l = network(j);
idx = sub2ind([K K],k,l);
eta = .5*randn(E,S);
zeta = .3*randn(S,1);
g = reshape(gamma,K*K,S);
w = rand(E,S) < 1./(1+exp(-(g(idx,:)+eta+zeta')));
sc = .1+.5*(k==l)+.3*rand(E,S);
fc = zeros(E,S); signal = fc;
for s=1:S
    for e=1:E
        if w(e,s) && ~strcmp(form,'random')
            t = sc(e,s);
            switch curves{idx(e)}
                case 'linear',      f = .8*t;
                case 'sigmoid',     f = .6/(1+exp(-3*(t-.6)))+.1;
                case 'quadratic',   f = .3*t^2+.4*t+.05;
                case 'exponential', f = .5*(1-exp(-2*t))+.1;
                case 'sinusoidal',  f = .2*abs(sin(1.5*t))+.2;
                case 'cosine',      f = .2*abs(cos(1.5*t))+.2;
            end
            signal(e,s) = alpha(idx(e))+f;
            fc(e,s) = signal(e,s)+noise*randn;
        else
            fc(e,s) = sqrt(.5)*randn;
        end
    end
end
if ~strcmp(form,'random')
    vs = var(signal(w)); vf = var(fc(w));
    if abs(vs/vf-snr)>.05
        scale = vs*(1/snr-1);
        if vf-vs>1e-10, scale = scale/(vf-vs); end
        fc(w) = signal(w)+(fc(w)-signal(w))*sqrt(scale);
    end
end
x = zeros(S,N,N); z = x;
edge = sub2ind([N N],i,j);
[~,order] = sort(edge);
truth = w(order,:);
for s=1:S
    a = zeros(N); a(edge) = sc(:,s); x(s,:,:) = a+a';
    a(edge) = fc(:,s); z(s,:,:) = a+a';
end
end
