function result = hbcm_demo
% A small deterministic example. The short run checks code, not convergence.
stream = RandStream('mt19937ar','Seed',42);
network = [1;1;1;2;2;2];
x = zeros(8,6,6); z = x;
for s = 1:8
    sc = triu(-6*rand(stream,6),1);
    fc = triu(0.3*sin(sc)+0.12*randn(stream,6),1);
    fc(triu(abs(fc)<0.01,1)) = 0.01;
    x(s,:,:) = sc+sc';
    z(s,:,:) = fc+fc';
end
x(1:4,1,2) = -20; x(1:4,2,1) = -20;
x(:,5,6) = -20; x(:,6,5) = -20;
z(1,2,3) = 0; z(1,3,2) = 0;
result = hbcm_fit(z,x,network,97001,16,4,2,4);
assert(isequal(result.iterations,6:2:16));
assert(nnz(isfinite(result.rho))==108 && sum(result.reporting_neighbors(:))==2*107);
assert(all(isfinite(result.draws(:))) && all(isfinite(result.region.C)));
assert(all(result.region.P>=0 & result.region.P<=1));
% Changing FC on excluded observations must not affect the Markov transitions.
% The reporting floor depends on full FC and is intentionally not compared.
z(1:4,1,2) = 2; z(1:4,2,1) = 2;
other = hbcm_fit(z,x,network,97001,16,4,2,4);
assert(isequal(result.draws,other.draws) && isequaln(result.rho,other.rho));
disp(result.region);
disp('Passed the mask and retained-state checks.');
end
