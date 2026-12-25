function hbcm_holdout(file)
% Train the two reference specifications on the same 24 participants.
if nargin<1
    file = fullfile('processed_data_391roi_yeo17networks_standard','processed_data.mat');
end
a = load(file,'z_data','x_data','network_assignment_reordered','roi_coords');
assert(isequal(size(a.z_data),[136 378 378]));
old = maxNumCompThreads(1);
cleanup = onCleanup(@()maxNumCompThreads(old));
folder = fullfile('results','holdout');
if ~isfolder(folder), mkdir(folder); end
ids = floor(((1:24)-.5)*136/24)+1;
% Export the observed pairs in MATLAB order for predictive scoring only.
net = a.network_assignment_reordered(:);
[i,j] = find(triu(true(numel(net),numel(net)),1));
[~,~,group] = unique(sort([net(i),net(j)],2),'rows');
assert(isequal(size(a.roi_coords),[378 3]) && all(isfinite(a.roi_coords(:))), ...
    'Expected MNI centroids in study ROI order.');
coords = double(a.roi_coords);
ix = sub2ind([numel(net),numel(net)],i,j);
x = reshape((a.x_data+permute(a.x_data,[1 3 2]))/2,136,[]);
z = reshape((a.z_data+permute(a.z_data,[1 3 2]))/2,136,[]);
x = x(:,ix)'; z = z(:,ix)';
mask = isfinite(x) & isfinite(z) & x>-15;
assert(nnz(mask)==3807443 && nnz(mask(:,ids))==672318);
pairs = fullfile(folder,'pairs.mat');
if isfile(pairs)
    prev = load(pairs);
    assert(isequal(prev.ids,ids) && isequal(prev.group,group) && isequal(prev.mask,mask) ...
        && isequaln(prev.x,x) && isequaln(prev.z,z),'Use a fresh folder for different inputs.');
    if ~isfield(prev,'coords')
        save(pairs,'coords','-append');
    else
        assert(isequal(prev.coords,coords),'Centroids differ. Use a fresh folder.');
    end
    clear prev
else
    save(pairs,'ids','group','mask','x','z','coords','-v7');
end
clear x z
for seed = [94001 94002]
    for free = [0 1]
        target = fullfile(folder,sprintf('fit_%d_%d.mat',seed,free));
        if isfile(target), continue; end
        model = HBCMChain(a.z_data(ids,:,:),a.x_data(ids,:,:),net, ...
            'Seed',seed,'NInducing',12,'FusedKernel',false);
        d = model.data;
        assert(isequal(d.mask,mask(any(mask(:,ids),2),ids)) && d.B==153);
        knots = cell2mat(model.knots(:)');
        st = model.state; st.beta = zeros(d.B,1);
        betaStream = RandStream('mt19937ar','Seed',100000+seed);
        eta = zeros(d.E,30,'single'); ev = zeros(d.B,30);
        uu = zeros(12,d.B,30); ell = ev;
        trace = zeros(30,2+4*d.B);
        for iter=1:1200
            st = referenceStep(model,st,free,betaStream);
            if mod(iter,100)==0, fprintf('%d reference %d: %d/1200\n',seed,free,iter); end
            if iter<=600 || mod(iter,20)~=0, continue; end
            t = (iter-600)/20;
            trace(t,:) = [st.weak_var,st.zeta_var,st.beta',st.gamma',st.alpha',st.strong_var'];
            eta(:,t) = st.eta; ev(:,t) = st.eta_var;
            uu(:,:,t) = cell2mat(st.u(:)'); ell(:,t) = st.ell;
        end
        tmp = [tempname(folder) '.mat'];
        save(tmp,'ids','seed','free','knots','eta','ev','uu','ell','trace','-v7');
        movefile(tmp,target);
    end
end
end

% The smaller predictive fits used conditional updates for both references.
function st = referenceStep(obj,st,free,betaStream)
d=obj.data; h=obj.config.prior; rngs=obj.stream;
% Only observed training indicators receive PG factors.
psi=st.gamma(d.group)+st.eta+st.zeta';
seeds=randi(rngs,[0,2^32-1],1,2,'uint32');
st.omega(:)=0; st.omega(d.mask)=pg1_devroye_mex(psi(d.mask),seeds);
kap=zeros(size(d.z)); kap(d.mask)=double(st.w(d.mask))-.5;
prec=1/h.s0^2+1./st.gamma_var;
st.mu=(h.mu0/h.s0^2+st.gamma./st.gamma_var)./prec+randn(rngs,d.B,1)./sqrt(prec);
st.gamma_var=r2_ig(rngs,h.a_gamma+.5,h.b_gamma+.5*(st.gamma-st.mu).^2,obj.config.Upper);
for b=1:d.B
    r=d.rows{b}; om=st.omega(r,:);
    p=1/st.gamma_var(b)+sum(om(:));
    q=st.mu(b)/st.gamma_var(b)+sum(kap(r,:)-om.*(st.eta(r)+st.zeta'),'all');
    st.gamma(b)=q/p+randn(rngs)/sqrt(p);
end
prec=1./st.eta_var(d.group)+sum(st.omega,2);
q=sum(kap-st.omega.*(st.gamma(d.group)+st.zeta'),2);
st.eta=q./prec+randn(rngs,d.E,1)./sqrt(prec);
prec=1/st.zeta_var+sum(st.omega,1)';
q=sum(kap-st.omega.*(st.gamma(d.group)+st.eta),1)';
st.zeta=q./prec+randn(rngs,d.S,1)./sqrt(prec);
for b=1:d.B
    r=d.rows{b};st.eta_var(b)=r2_ig(rngs,h.a_eta+numel(r)/2,h.b_eta+.5*sum(st.eta(r).^2),obj.config.Upper);
end
st.zeta_var=r2_ig(rngs,h.a_zeta+d.S/2,h.b_zeta+.5*sum(st.zeta.^2));
psi=st.gamma(d.group)+st.eta+st.zeta';
for b=1:d.B
    r=d.rows{b}; mask=d.mask(r,:); xb=d.x(r,:);zb=d.z(r,:);ps=psi(r,:);
    xv=xb(mask);xv=xv(:);zv=zb(mask);zv=zv(:);psv=ps(mask);psv=psv(:);
    [A,L]=r2_gp(xv,obj.knots{b},st.ell(b),obj.config.Nugget);
    fv=A*st.u{b};
    delta=psv+HBCMChain.logNormal(zv,st.alpha(b)+fv,st.strong_var(b)) ...
        -HBCMChain.logNormal(zv,st.beta(b),st.weak_var);
    assert(all(isfinite(delta)),'HBCM:Delta','Nonfinite log odds');
    logp=-HBCMChain.softplus(-delta);
    w=log(rand(rngs,size(delta)))<logp;
    wb=false(size(mask));wb(mask)=w;st.w(r,:)=wb;
    n=nnz(w); p=1/st.alpha_var+n/st.strong_var(b);
    q=sum(zv(w)-fv(w))/st.strong_var(b);
    st.alpha(b)=q/p+randn(rngs)/sqrt(p);
    st.u{b}=r2_draw_gp(rngs,A(w,:),L,st.sf2(b),zv(w)-st.alpha(b),st.strong_var(b));
    fv=A*st.u{b};
    residual=zv(w)-st.alpha(b)-fv(w);
    st.strong_var(b)=r2_ig(rngs,h.a_s+n/2,h.b_s+.5*sum(residual.^2));
    q=L\st.u{b};
    st.sf2(b)=r2_ig(rngs,h.a_f+numel(q)/2,h.b_f+.5*(q'*q),obj.amplitude_bound(b));
    proposal=st.ell(b)+obj.config.EllStep*randn(rngs);
    if proposal>=h.ell(1)&&proposal<=h.ell(2)
        old=r2_ell_logtarget(st.ell(b),st.u{b},st.sf2(b),xv(w),zv(w)-st.alpha(b), ...
            obj.knots{b},st.strong_var(b),obj.config.Nugget,h.ell);
        new=r2_ell_logtarget(proposal,st.u{b},st.sf2(b),xv(w),zv(w)-st.alpha(b), ...
            obj.knots{b},st.strong_var(b),obj.config.Nugget,h.ell);
        if log(rand(rngs))<new-old
            st.ell(b)=proposal;
        end
    end
end
if free
    M=zeros(d.B,1); V=M;
    for b=1:d.B
        r=d.rows{b}; z=d.z(r,:); weak=d.mask(r,:)&~st.w(r,:);
        V(b)=1/(4+nnz(weak)/st.weak_var);
        M(b)=V(b)*sum(z(weak))/st.weak_var;
    end
    st.beta=M+sqrt(V).*randn(betaStream,d.B,1);
end
weak=d.mask&~st.w; centered=d.z-st.beta(d.group);
residual=centered(weak);
st.weak_var=r2_ig(rngs,h.a_w+numel(residual)/2,h.b_w+.5*sum(residual.^2));
st.alpha_var=r2_ig(rngs,h.a_alpha+d.B/2,h.b_alpha+.5*sum(st.alpha.^2));
end

function [A,L,R]=r2_gp(x,knots,ell,delta)
% Unit-amplitude Matern 3/2, fixed relative nugget, deterministic interpolation.
assert(isfinite(ell)&&ell>0&&isfinite(delta)&&delta>0);
r=sqrt(3)*abs(knots(:)-knots(:)')/ell;
R=(1+r).*exp(-r)+delta*eye(numel(knots));
L=chol(R,'lower');
d=sqrt(3)*abs(x(:)-knots(:)')/ell;
cross=(1+d).*exp(-d);
A=(cross/L')/L;
assert(all(isfinite(A(:))),'HBCM:GP','Nonfinite interpolation');
end

function [u,mean_u,cov_u]=r2_draw_gp(stream,A,L,sf2,y,noise)
% Whiten only this conditional Gaussian solve; state is stored as centered u.
B=sqrt(sf2)*L;
D=A*B;
P=eye(size(L))+D'*D/noise;
C=chol(P,'lower');
mean_v=C'\(C\(D'*y/noise));
u=B*(mean_v+C'\randn(stream,size(L,1),1));
if nargout>1, mean_u=B*mean_v; end
if nargout>2, cov_u=(B/C')*(B/C')'; end
end

function target=r2_ell_logtarget(ell,u,sf2,x,y,knots,noise,delta,prior)
% y contains z-alpha for TRAINING observations currently assigned w=1.
if ell<prior(1)||ell>prior(2), target=-Inf; return; end
[A,L]=r2_gp(x,knots,ell,delta);
q=L\u;
target=-sum(log(diag(L)))-.5*(q'*q)/sf2 ...
       -.5*sum((y-A*u).^2)/noise ...
       -.5*((ell-prior(3))/prior(4))^2;
end
