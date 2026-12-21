function st=cost_subject_update(rngs,d,st,knots,c,cache,iteration)
% Fixed gamma/eta and observation parameters; old w/omega are discarded.
ls=zeros(size(d.z));lw=zeros(size(d.z));
for b=1:d.B
    r=d.rows{b};mask=d.mask(r,:);xb=d.x(r,:);zb=d.z(r,:);
    z=zb(mask);z=z(:);
    if strcmp(c.Mode,'full')
        xv=xb(mask);f=cache.get(b,xv(:),knots{b},st.ell(b),c.Nugget,st.u{b});
    else
        f=zeros(nnz(mask),1);
    end
    strong=zeros(size(mask));weak=zeros(size(mask));
    strong(mask)=HBCMChain.logNormal(z,st.alpha(b)+f,st.strong_var(b));
    weak(mask)=HBCMChain.logNormal(z,0,st.weak_var);
    ls(r,:)=strong;lw(r,:)=weak;
end
offset=repmat(st.gamma(d.group)+st.eta,1,d.S);
h=c.prior;
[st.zeta,st.zeta_var,st.w,st.omega]=subject_candidate(rngs,st.zeta, ...
    st.zeta_var,offset,ls,lw,d.mask,h.a_zeta,h.b_zeta,'interwoven',c.ModifiedWarmup,iteration);
end

function [zeta,v,w,omega,info]=subject_candidate(rngs,zeta,v,offset,ls,lw,mask,a,b,method,modified,iteration)
% Interwoven update of participant effects and their variance.
assert(ismember(method,{'nc_slice','interwoven'}));evals=0;
if strcmp(method,'interwoven')
    % Exact augmented centered sweep, starting with fresh auxiliaries.
    [w,omega]=restore(rngs,zeta,offset,ls,lw,mask);
    clean=offset;clean(~mask)=0;kap=double(w)-.5;kap(~mask)=0;
    precision=1/v+sum(omega,1)';linear=sum(kap-omega.*clean,1)';
    zeta=linear./precision+randn(rngs,numel(zeta),1)./sqrt(precision);
    v=r2_ig(rngs,a+numel(zeta)/2,b+.5*sum(zeta.^2));
end
% Discard auxiliaries before the marginal moves in noncentered coordinates.
u=zeta(:)/sqrt(v);ll=@(z)subject_marginal_loglik(z,offset,ls,lw,mask,modified);
[u,ne]=subject_ess(rngs,u,1,@(q)ll(sqrt(v)*q));evals=evals+ne;
[rho,nv]=logvariance_slice(rngs,log(v),@(r)variance_logtarget(r,u,ll,a,b),modified && iteration<=20);
v=exp(rho);zeta=sqrt(v)*u;
% Restore auxiliaries immediately; no old augmented values are reused.
[w,omega]=restore(rngs,zeta,offset,ls,lw,mask);
info=struct('effect_likelihood_evaluations',evals,'variance_target_evaluations',nv);
end
function [w,omega]=restore(rngs,zeta,offset,ls,lw,mask)
psi=offset+zeta(:)';delta=psi(mask)+ls(mask)-lw(mask);
w=false(size(mask));w(mask)=log(rand(rngs,size(delta)))<-HBCMChain.softplus(-delta);
omega=zeros(size(mask));seeds=randi(rngs,[0,2^32-1],1,2,'uint32');omega(mask)=pg1_devroye_mex(psi(mask),seeds);
end

function [x,evaluations]=subject_ess(rngs,x,prior_sd,likelihood)
% Elliptical slice transition with zero-mean isotropic Gaussian prior.
nu=prior_sd*randn(rngs,size(x));level=likelihood(x)+log(rand(rngs));
angle=2*pi*rand(rngs);lo=angle-2*pi;hi=angle;evaluations=0;
while true
    proposal=x*cos(angle)+nu*sin(angle);evaluations=evaluations+1;
    if likelihood(proposal)>=level,x=proposal;return;end
    assert(evaluations<10000,'HBCM:SubjectSlice','No silent slice fallback');
    if angle<0,lo=angle;else,hi=angle;end
    angle=lo+rand(rngs)*(hi-lo);
end
end

function value=subject_marginal_loglik(zeta,offset,ls,lw,mask,modified)
% Observed mixture log likelihood, with w/omega integrated and sum(lw) removed.
assert(isequal(size(offset),size(ls),size(lw),size(mask))&&size(offset,2)==numel(zeta));
psi=offset+zeta(:)';ps=psi(mask);lr=ls(mask)-lw(mask);
sp=@(v)max(v,0)+log1p(exp(-abs(v)));
terms=sp(ps+lr)-sp(ps);
if modified && max(ps)>2^16
    % Avoid cancellation between two large positive softplus arguments.
    hit=ps>2^16 & ps+lr>0;
    terms(hit)=lr(hit)+log1p(exp(-(ps(hit)+lr(hit))))-log1p(exp(-ps(hit)));
end
value=sum(terms);
end

function [rho,evals]=logvariance_slice(rngs,rho,target,limited)
% Unit width. Only the modified warmup limits expansion (not variance support).
width=1;evals=1;level=target(rho)+log(rand(rngs));assert(isfinite(level));
left=rho-width*rand(rngs);right=left+width;
J=Inf; K=Inf;
if limited, J=floor(8*rand(rngs)); K=7-J; end
while J>0 && target(left)>level
    J=J-1;
    left=left-width;evals=evals+1;assert(evals<10000,'HBCM:SliceBudget','No silent fallback');
end
evals=evals+1;
while K>0 && target(right)>level
    K=K-1;
    right=right+width;evals=evals+1;assert(evals<10000,'HBCM:SliceBudget','No silent fallback');
end
evals=evals+1;
while true
    proposed=left+rand(rngs)*(right-left);evals=evals+1;
    if target(proposed)>=level,rho=proposed;return;end
    assert(evals<10000,'HBCM:SliceBudget','No silent fallback');
    if proposed<rho,left=proposed;else,right=proposed;end
end
end

function value=variance_logtarget(rho,u,ll,a,b)
% p(rho | u,y) proportional to L(exp(rho/2)*u) exp(-a*rho-b*exp(-rho)).
% Includes v -> log(v) Jacobian; no artificial support bounds.
v=exp(rho);z=exp(rho/2)*u;
if ~isfinite(v)||v<=0||any(~isfinite(z))||~isfinite(exp(-rho)),value=-Inf;return;end
value=ll(z)-a*rho-b*exp(-rho);
assert(~isnan(value));
end
