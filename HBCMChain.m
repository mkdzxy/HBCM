classdef HBCMChain < handle
% Corrected HBCM sampler. Inputs are transformed FC and SC [subject, ROI, ROI].
% Latent state uses active unique edges and active network pairs only.
properties (SetAccess=private)
    data
    config
    state
    stream
    knots
    amplitude_bound
    iteration=0
    accepted
    proposed
    cache_audit=struct()
    kernel
end
methods
    function obj=HBCMChain(z,x,network,varargin)
        % The release exposes only the full, jointly updated GP model.
        p=inputParser;
        addParameter(p,'Seed',1001); addParameter(p,'KnotSeed',62001);
        addParameter(p,'TrainingMask',true(size(z)));
        addParameter(p,'SCThreshold',-15); addParameter(p,'FilterSC',true);
        addParameter(p,'Upper',16); addParameter(p,'Mode','full');
        addParameter(p,'Nugget',1e-8); addParameter(p,'NInducing',[]);
        addParameter(p,'EllStep',sqrt(.1));
        addParameter(p,'JointAlphaGP',true,@(v)islogical(v)&&isscalar(v));
        addParameter(p,'CollapsedGPHyper',true,@(v)islogical(v)&&isscalar(v));
        addParameter(p,'HyperStep',[1.2 .7],@(v)isnumeric(v)&&numel(v)==2&&all(isfinite(v))&&all(v>0));
        addParameter(p,'FusedKernel',true,@(v)islogical(v)&&isscalar(v));
        % Options for the dynamical simulations in Supplementary Section S8.
        addParameter(p,'VarianceScales',[1 1],@(v)isnumeric(v)&&numel(v)==2&&all(isfinite(v(:))&v(:)>0));
        addParameter(p,'ModifiedWarmup',false,@(v)islogical(v)&&isscalar(v));
        parse(p,varargin{:}); c=p.Results;
        % Preserve the arithmetic used for each dataset in the paper.
        if c.FusedKernel
            obj.kernel = @matern32_fused_mex;
        else
            obj.kernel = @matlabKernel;
        end
        assert(~c.CollapsedGPHyper||c.JointAlphaGP,'Collapsed GP block requires joint alpha/GP draw');
        assert(strcmp(c.Mode,'full') && c.JointAlphaGP && c.CollapsedGPHyper);
        assert(isfinite(c.Upper)&&c.Upper>0&&c.Nugget>0&&c.EllStep>0);
        assert(isequal(size(z),size(x),size(c.TrainingMask))&&ndims(z)==3);
        [S,N,N2]=size(z); assert(N==N2&&numel(network)==N);
        assert(islogical(c.TrainingMask));
        network=network(:); assert(all(isfinite(network)&network>=1&network==fix(network)));
        [ii,jj]=find(triu(true(N),1)); E=numel(ii);
        xx=zeros(E,S); zz=xx; valid=false(E,S);
        for s=1:S
            xs=squeeze(x(s,:,:)); zs=squeeze(z(s,:,:)); ms=squeeze(c.TrainingMask(s,:,:));
            assert(isequal(ms,ms'),'HBCM:Mask','Training mask must be symmetric');
            xs=(xs+xs')/2; zs=(zs+zs')/2;
            ind=sub2ind([N,N],ii,jj);
            xx(:,s)=xs(ind); zz(:,s)=zs(ind);
            valid(:,s)=ms(ind)&isfinite(xs(ind))&isfinite(zs(ind));
            if c.FilterSC, valid(:,s)=valid(:,s)&xx(:,s)>c.SCThreshold; end
        end
        active=any(valid,2); assert(any(active),'HBCM:Data','No valid training records');
        ii=ii(active); jj=jj(active); xx=xx(active,:);zz=zz(active,:);valid=valid(active,:);
        % Never carry masked values into initialization, prior scales or arithmetic.
        xx(~valid)=0; zz(~valid)=0;
        pairs=sort([network(ii),network(jj)],2);
        [pair_names,~,group]=unique(pairs,'rows'); B=size(pair_names,1);
        rows=cell(B,1); for b=1:B, rows{b}=find(group==b); end
        obj.data=struct('N',N,'S',S,'E',numel(ii),'B',B,'i',ii,'j',jj, ...
            'network',network,'pairs',pair_names,'group',group,'rows',{rows}, ...
            'x',xx,'z',zz,'mask',valid);
        c=rmfield(c,'TrainingMask');
        % Effective constructor priors in R1, not the optional setter's S-dependent rule.
        c.prior=struct('mu0',0,'s0',2,'a_gamma',2,'b_gamma',1, ...
            'a_eta',5,'b_eta',1,'a_zeta',5,'b_zeta',1, ...
            'a_alpha',10,'b_alpha',.2,'a_s',1,'b_s',c.VarianceScales(2),'a_w',1,'b_w',c.VarianceScales(1), ...
            'a_f',2.5,'b_f',.15,'ell',[1,8,3.5,1.2]);
        if isempty(c.NInducing)
            avg=(N*(N-1)/2)/(max(network)*(max(network)+1)/2)*S;
            if avg<50, m=20; elseif avg<200, m=30; elseif avg<500, m=40;
            elseif avg<1000, m=50; else, m=150; end
            c.NInducing=m;
        end
        assert(c.NInducing>=1&&c.NInducing==fix(c.NInducing));
        obj.config=c;
        obj.stream=RandStream('mt19937ar','Seed',c.Seed);
        obj.knots=cell(B,1); obj.amplitude_bound=nan(B,1);
        st=struct('mu',zeros(B,1),'gamma',zeros(B,1),'gamma_var',ones(B,1)*min(1,c.Upper/2), ...
            'eta',zeros(obj.data.E,1),'zeta',zeros(S,1),'eta_var',ones(B,1)*min(.25,c.Upper/2), ...
            'zeta_var',.25,'alpha',zeros(B,1),'alpha_var',.2/9, ...
            'strong_var',ones(B,1),'weak_var',1,'sf2',nan(B,1), ...
            'ell',nan(B,1),'u',{cell(B,1)},'w',false(size(zz)),'omega',zeros(size(zz)));
        % Independent chain initial states, with no labels or masked FC input.
        st.gamma=.1*randn(obj.stream,B,1); st.eta=.1*randn(obj.stream,obj.data.E,1);
        st.zeta=.1*randn(obj.stream,S,1);
        st.w(valid)=rand(obj.stream,nnz(valid),1)<.5;
        for b=1:B
            r=rows{b}; mask=valid(r,:); xb=xx(r,:);zb=zz(r,:);
            xv=xb(mask);xv=xv(:);zv=zb(mask);zv=zv(:); st.alpha(b)=mean(zv);
            if strcmp(c.Mode,'full')
                sd=std(zv,0);
                assert(numel(zv)>1&&isfinite(sd)&&sd>0,'HBCM:Scale','Degenerate training FC scale in pair %d',b);
                obj.amplitude_bound(b)=(2*sd)^2;
                unique_x=unique(xv); m=min(c.NInducing,numel(unique_x));
                if m==numel(unique_x), knot=unique_x;
                else
                    ks=RandStream('mt19937ar','Seed',c.KnotSeed+b);
                    starts=unique_x(randperm(ks,numel(unique_x),m));
                    args = {'Start',starts(:),'Replicates',1,'MaxIter',1000};
                    try
                        [~,knot]=kmeans(xv,m,args{:},'EmptyAction','error');
                    catch ex
                        if ~contains(ex.message,'Empty cluster created'), rethrow(ex); end
                        % Repeat the same starts with the benchmark's empty-cluster rule.
                        prev = rng; reset = onCleanup(@()rng(prev));
                        rng(c.KnotSeed+b,'twister');
                        [~,knot]=kmeans(xv,m,args{:},'EmptyAction','singleton');
                        clear reset
                    end
                    assert(numel(unique(knot))==m && all(isfinite(knot)));
                    knot=sort(knot);
                end
                obj.knots{b}=knot(:); st.u{b}=zeros(m,1);
                st.sf2(b)=(.5*sd)^2;
                st.ell(b)=c.prior.ell(3);
            end
        end
        obj.state=st;obj.accepted=zeros(B,1);obj.proposed=zeros(B,1);
        obj.assertState();
    end
    function sweep(obj)
        d=obj.data; st=obj.state; h=obj.config.prior; rngs=obj.stream;
        assert(obj.config.CollapsedGPHyper&&obj.config.JointAlphaGP,'Fast:Scope');
        cache=HBCMCache(d.B,obj.kernel); % invocation-local; never serialized or reused across sweeps
        % First condition on the current gamma/mu to update the fixed-target variance.
        st.gamma_var=r2_ig(rngs,h.a_gamma+.5,h.b_gamma+.5*(st.gamma-st.mu).^2,obj.config.Upper);
        % Integrate mu/w/omega for gamma, then restore all three immediately.
        % No downstream augmented update may use the old indicators or PG draws.
        st=cost_membership_update(rngs,d,st,obj.knots,obj.config,cache);
        kap=zeros(size(d.z));kap(d.mask)=double(st.w(d.mask))-.5;
        prec=1./st.eta_var(d.group)+sum(st.omega,2);
        q=sum(kap-st.omega.*(st.gamma(d.group)+st.zeta'),2);
        st.eta=q./prec+randn(rngs,d.E,1)./sqrt(prec);
        % Marginalize w/omega for noncentered zeta/variance moves, then restore
        % both before downstream augmented updates. The prior is unchanged.
        st=cost_subject_update(rngs,d,st,obj.knots,obj.config,cache,obj.iteration+1);
        for b=1:d.B
            r=d.rows{b};st.eta_var(b)=r2_ig(rngs,h.a_eta+numel(r)/2,h.b_eta+.5*sum(st.eta(r).^2),obj.config.Upper);
        end
        psi=st.gamma(d.group)+st.eta+st.zeta';
        for b=1:d.B
            r=d.rows{b}; mask=d.mask(r,:); xb=d.x(r,:);zb=d.z(r,:);ps=psi(r,:);
            xv=xb(mask);xv=xv(:);zv=zb(mask);zv=zv(:);psv=ps(mask);psv=psv(:);
            fv=cache.get(b,xv,obj.knots{b},st.ell(b),obj.config.Nugget,st.u{b});
            delta=psv+HBCMChain.logNormal(zv,st.alpha(b)+fv,st.strong_var(b)) ...
                -HBCMChain.logNormal(zv,0,st.weak_var);
            assert(all(isfinite(delta)),'HBCM:Delta','Nonfinite log odds');
            logp=-HBCMChain.softplus(-delta);
            w=log(rand(rngs,size(delta)))<logp;
            wb=false(size(mask));wb(mask)=w;st.w(r,:)=wb;
            n=nnz(w);
            % Marginal hyperparameter move MUST precede restoring alpha/u.
            % No dependent variance update is inserted between these steps.
            [st.ell(b),st.sf2(b),beta,pred_selected,acc]=cost_collapsed_block( ...
                rngs,st.ell(b),st.sf2(b),xv(w),zv(w),obj.knots{b}, ...
                st.strong_var(b),st.alpha_var,obj.config.Nugget,h,obj.amplitude_bound(b),obj.config.HyperStep,obj.kernel);
            st.alpha(b)=beta(1);st.u{b}=beta(2:end);
            cache.invalidate(b); % immediately after any GP mutation
            obj.proposed(b)=obj.proposed(b)+1;obj.accepted(b)=obj.accepted(b)+acc;
            residual=zv(w)-pred_selected;
            st.strong_var(b)=r2_ig(rngs,h.a_s+n/2,h.b_s+.5*sum(residual.^2));
        end
        weak=d.mask&~st.w; residual=d.z(weak);
        st.weak_var=r2_ig(rngs,h.a_w+numel(residual)/2,h.b_w+.5*sum(residual.^2));
        st.alpha_var=r2_ig(rngs,h.a_alpha+d.B/2,h.b_alpha+.5*sum(st.alpha.^2));
        if strcmp(obj.config.Mode,'full'),cache.assertCounts(d.B);end
        obj.cache_audit=cache.audit();
        obj.state=st;obj.iteration=obj.iteration+1;obj.assertState();
    end
    function assertState(obj)
        s=obj.state;
        positive=[s.gamma_var;s.eta_var;s.zeta_var;s.alpha_var;s.strong_var;s.weak_var];
        assert(all(isfinite(positive)&positive>0),'HBCM:State','Invalid variance');
        assert(all(s.gamma_var<=obj.config.Upper)&all(s.eta_var<=obj.config.Upper));
        vals=[s.mu;s.gamma;s.eta;s.zeta;s.alpha];assert(all(isfinite(vals)));
        assert(~any(s.w(~obj.data.mask))&&all(s.omega(~obj.data.mask)==0));
        if strcmp(obj.config.Mode,'full')
            assert(all(isfinite(s.sf2)&s.sf2>0&s.sf2<=obj.amplitude_bound));
            assert(all(s.ell>=obj.config.prior.ell(1)&s.ell<=obj.config.prior.ell(2)));
            assert(all(isfinite(vertcat(s.u{:}))));
        end
    end
end
methods (Static)
    function y=softplus(x), y=max(x,0)+log1p(exp(-abs(x))); end
    function y=logNormal(x,mu,v), y=-.5*log(2*pi*v)-.5*(x-mu).^2./v; end
end
end

function cross = matlabKernel(x,knots,ell)
d = sqrt(3)*abs(x(:)-knots(:)')/ell;
cross = (1+d).*exp(-d);
end
