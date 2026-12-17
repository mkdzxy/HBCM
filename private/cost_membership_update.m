function st=cost_membership_update(rngs,d,st,knots,c,cache)
% Conditional on gamma_var and emission parameters. Every discarded latent
% variable is restored before returning to any augmented eta/zeta update.
st.omega(:)=0;
for b=1:d.B
    r=d.rows{b};mask=d.mask(r,:);xb=d.x(r,:);zb=d.z(r,:);
    offset=st.eta(r)+st.zeta';off=offset(mask);off=off(:);z=zb(mask);z=z(:);
    if strcmp(c.Mode,'full')
        xv=xb(mask);f=cache.get(b,xv(:),knots{b},st.ell(b),c.Nugget,st.u{b});
    else,f=zeros(nnz(mask),1);end
    ls=HBCMChain.logNormal(z,st.alpha(b)+f,st.strong_var(b));
    lw=HBCMChain.logNormal(z,0,st.weak_var);
    [st.gamma(b),st.mu(b),w,omega]=r2_marginal_logit_block(rngs,st.gamma(b), ...
        c.prior.mu0,c.prior.s0^2,st.gamma_var(b),off,ls,lw);
    wb=false(size(mask));wb(mask)=w;st.w(r,:)=wb;
    om=zeros(size(mask));om(mask)=omega;st.omega(r,:)=om;
end
end

function [gamma,mu,w,omega,evaluations]=r2_marginal_logit_block(rngs,gamma,mu0,s0sq,gamma_var,offset,log_strong,log_weak)
% Marginal block for the network-pair intercept.
% Marginalize mu, w and omega; ESS updates gamma with N(mu0,s0sq+gamma_var).
% Restore mu, w AND omega before any downstream augmented update.
offset=offset(:);log_strong=log_strong(:);log_weak=log_weak(:);
assert(isequal(size(offset),size(log_strong),size(log_weak)));
assert(all(isfinite([gamma;mu0;s0sq;gamma_var;offset;log_strong;log_weak]))&&s0sq>0&&gamma_var>0);
ll=@(g)r2_marginal_logit_likelihood(g,offset,log_strong,log_weak);
nu=sqrt(s0sq+gamma_var)*randn(rngs); centered=gamma-mu0;
threshold=ll(gamma)+log(rand(rngs));
angle=2*pi*rand(rngs);lo=angle-2*pi;hi=angle;
evaluations=0;
while true
    proposal=mu0+centered*cos(angle)+nu*sin(angle);
    evaluations=evaluations+1;
    if ll(proposal)>=threshold, gamma=proposal;break;end
    assert(evaluations<10000,'HBCM:SliceLimit','Slice bracket failed; no silent fallback');
    if angle<0, lo=angle;else, hi=angle;end
    angle=lo+(hi-lo)*rand(rngs);
end
prec=1/s0sq+1/gamma_var;
mu=(mu0/s0sq+gamma/gamma_var)/prec+randn(rngs)/sqrt(prec);
delta=gamma+offset+log_strong-log_weak;
logp=-(max(-delta,0)+log1p(exp(-abs(delta))));
w=log(rand(rngs,size(delta)))<logp;
seeds=randi(rngs,[0,2^32-1],1,2,'uint32');
omega=pg1_devroye_mex(gamma+offset,seeds);
end

function value=r2_marginal_logit_likelihood(gamma,offset,log_strong,log_weak)
% Membership marginalized, conditional on fixed emission parameters/offsets.
% A weak-component log density constant is removed. Inputs are valid records.
psi=gamma+offset;
sp=@(x)max(x,0)+log1p(exp(-abs(x)));
value=sum(sp(psi+log_strong-log_weak)-sp(psi));
end
