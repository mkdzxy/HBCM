function result = hbcm_fit(z,x,network,seed,iterations,burn,thin,knots,coords)
% Run one corrected chain. Use explicit lengths to avoid accidental large runs.
% Inputs are participant x region x region, Fisher FC first, log SC second.
% Keep the two fits separate. Use hbcm_demo for a small regression test.
validateattributes(seed,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(iterations,{'numeric'},{'scalar','integer','positive','finite'});
validateattributes(burn,{'numeric'},{'scalar','integer','nonnegative','<',iterations});
validateattributes(thin,{'numeric'},{'scalar','integer','positive','<=',iterations-burn});
assert(mod(iterations-burn,thin)==0,'Choose an integral number of retained draws.');
assert(isa(z,'double') && isa(x,'double') && isreal(z) && isreal(x));
assert(all(isfinite(z(:))),'Reporting epsilon requires the complete finite FC array.');
epsilon = 0.01*std(z(:),0);
assert(isfinite(epsilon) && epsilon>0,'FC has zero or invalid scale.');
model = HBCMChain(z,x,network,'Seed',seed,'NInducing',knots);
d = model.data;
T = (iterations-burn)/thin;
% Supplying study coordinates enables the human-data sensitivity summaries.
regionalChecks=nargin>=9 && ~isempty(coords);
if regionalChecks, update=hbcm_regions(d,epsilon,T,coords); end
counts = zeros(d.N,d.S);
fit = counts;
allocation = zeros(size(d.mask));
[~,names] = parameters(model.state);
draws = zeros(numel(names),T);
for iter = 1:iterations
    model.sweep();
    if mod(iter,100)==0, fprintf('Seed %d, sweep %d of %d\n',seed,iter,iterations); end
    if iter<=burn || mod(iter-burn,thin)~=0, continue; end
    st = model.state;
    draws(:,(iter-burn)/thin) = parameters(st);
    [~,pred] = cost_predict_state(model,st);
    regional = r2_region_outputs(d,pred,st.w,epsilon);
    counts = counts + regional.selected_count;
    fit = fit + regional.regional_index;
    allocation = allocation + st.w;
    if regionalChecks
        extra = update((iter-burn)/thin,pred,st.w,regional,allocation);
    end
end
% The FC floor restricts regional reporting only. Preserve missing edges as NaN.
rho = allocation/T;
rho(~d.mask) = NaN;
available = regional.eligible_count;
if any(available(:)==0)
    warning('HBCM:Coverage','Empty reporting sets. P is undefined for affected regions.');
end
N = mean(counts/T,2);
if regionalChecks, result = extra; end
result.Pis = (counts/T)./available;
P = mean(result.Pis,2);
C = mean(fit/T,2);
region = table((1:d.N)',network(:),N,P,C,'VariableNames',{'Region','Network','N','P','C'});
ids = unique(network(:));
medians = zeros(numel(ids),3);
for k = 1:numel(ids)
    medians(k,:) = median([N(network==ids(k)),P(network==ids(k)),C(network==ids(k))],1);
end
result.region = region;
result.network = array2table([ids,medians],'VariableNames',{'Network','N','P','C'});
result.edges = [d.i,d.j];
result.rho = rho;
result.reporting_neighbors = available;
result.epsilon = epsilon;
result.config = model.config;
result.iterations = burn+thin:thin:iterations;
result.parameters = names;
result.draws = draws;
result.knots = model.knots;
end

function [v,names] = parameters(st)
% Same continuous coordinates and order as the archived primary chains.
fields = {'mu','gamma','gamma_var','eta','zeta','eta_var','zeta_var', ...
          'alpha','alpha_var','strong_var','weak_var','sf2','ell'};
parts = [cellfun(@(f) st.(f),fields,'UniformOutput',false),st.u(:)'];
v = vertcat(parts{:});
if nargout>1
    fields = [fields,cellstr(compose("u_pair%d",1:numel(st.u)))];
    names = strings(numel(v),1);
    pos = 0;
    for k = 1:numel(parts)
        n = numel(parts{k});
        names(pos+(1:n)) = string(fields{k})+"["+(1:n)+"]";
        pos = pos+n;
    end
end
end
