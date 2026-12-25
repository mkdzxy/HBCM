function update = hbcm_regions(d,epsilon,T,coords)
% S9/S12/S15. Accumulate summaries without storing the edge states or changing the fit.
assert(isequal(size(coords),[d.N,3]) && all(isfinite(coords(:))));
assert(mod(T,2)==0,'Regional windows require an even number of retained draws.');
inc = sparse([d.i;d.j],repmat((1:d.E)',2,1),1,d.N,d.E);
z = abs(d.z);
gate = d.mask & z>=epsilon;
den = inc*double(gate);
assert(all(den(:)>0),'Empty reporting set.');
% The fixed scale uses all structurally eligible observations before FC screening.
sd = zeros(d.B,1);
for b=1:d.B
    r=d.rows{b}; v=d.z(r,:);
    sd(b)=std(v(d.mask(r,:)),0);
end
assert(all(isfinite(sd) & sd>0));
scale=sd(d.group);
maps=zeros(d.N,d.S,6,2);
trace=zeros(d.N,4,T);
selected=zeros(d.N,d.S,2); paired=zeros(d.N,d.S);
half=[];
update=@accumulate;

    function out=accumulate(t,pred,w,regional,allocation)
        out=[];
        % Reuse the V0 result. Only change the set or denominator within a draw.
        err=abs(d.z-pred);
        rel=err./z;
        scaled=err./scale;
        active=w & gate;
        C=cat(3,regional.regional_index, ...
            index(inc,rel,w & d.mask & z>=epsilon/2), ...
            index(inc,rel,active & z>=2*epsilon), ...
            index(inc,rel,gate),index(inc,scaled,active),index(inc,scaled,gate));
        h=1+(t>T/2);
        maps(:,:,:,h)=maps(:,:,:,h)+C;
        N=regional.selected_count;
        trace(:,:,t)=[mean(N,2),mean(N./den,2),mean(C(:,:,1),2),mean(C(:,:,5),2)];

        % One midpoint per eighth of the retained chain (63,188,...,938).
        if T>=8 && any(t==floor((0.5:7.5)*T/8)+1)
            p=profile(d,active);
            ok=isfinite(p);
            p(~ok)=0;
            paired=paired+ok;
            selected=selected+cat(3,p,ok.*C(:,:,1));
        end
        if t==T/2, half=allocation; end
        if t~=T, return; end
        maps(:,:,:,1)=sum(maps,4)/T;
        maps(:,:,:,2)=maps(:,:,:,2)/(T/2);
        out.coords=double(coords);
        out.Cmaps=maps;
        [out.fixed_maps,out.residual_share]=fixed_maps(d,inc,gate,allocation/T,out.coords);
        out.region_trace=trace;
        out.profile=profile(d,gate);
        out.selected_profile=selected./paired;
        out.paired_count=paired;
        out.pair_sd=sd;
        thresholds=epsilon*[1 .5 2];
        for window=1:2
            freq=allocation/T;
            if window==2, freq=(allocation-half)/(T/2); end
            % Weight magnitudes within each participant before averaging.
            mass=inc*(freq.*gate);
            mag=(inc*(freq.*gate.*z))./mass;
            out.weighted_fc(:,window)=mean(mag,2,'omitnan');
            out.standardized_fc(:,window)=mean((inc*(freq.*gate.*z./scale))./mass,2,'omitnan');
            for k=1:3
                mask=d.mask & z>=thresholds(k);
                out.neighbors(:,k,window)=mean(inc*(freq.*mask),2);
                out.eligible(:,k)=mean(inc*double(mask),2);
            end
        end
    end
end

function C=index(inc,err,keep)
err(~keep)=0;
n=inc*double(keep);
C=exp(-(inc*err)./max(n,1));
C(n==0)=0;
end

function P=profile(d,keep)
% Tied ranks on the same neighbors at both endpoints. Missing pairs stay missing.
P=nan(d.N,d.S);
for s=1:d.S
    r=keep(:,s);
    a=sub2ind([d.N d.N],d.i(r),d.j(r));
    b=sub2ind([d.N d.N],d.j(r),d.i(r));
    X=nan(d.N); Z=X;
    X(a)=d.x(r,s); X(b)=X(a);
    Z(a)=d.z(r,s); Z(b)=Z(a);
    n=sum(isfinite(X),1);
    X=tiedrank(X)-(n+1)/2; Z=tiedrank(Z)-(n+1)/2;
    X(isnan(X))=0; Z(isnan(Z))=0;
    rho=sum(X.*Z,1)./sqrt(sum(X.^2,1).*sum(Z.^2,1));
    rho(n<3)=NaN;
    P(:,s)=rho';
end
end

function [maps,share]=fixed_maps(d,inc,gate,freq,coords)
% S14 fixed-fit checks and S15 additive endpoint projection.
bin=1+floor(vecnorm(coords(d.i,:)-coords(d.j,:),2,2)/5);
maps=zeros(d.N,3,d.S); share=zeros(d.S,1);
for s=1:d.S
    r=gate(:,s); B=inc(:,r);
    y=freq(r,s);
    mu=accumarray(bin(r),y,[],@mean);
    maps(:,1,s)=(B*(y-mu(bin(r))))./sum(B,2);
    coef=full(B*B')\(B*y);
    share(s)=sum((y-B'*coef).^2)/sum((y-mean(y)).^2);
    % Linear sample quantiles of all positive-SC weights, before the FC floor.
    x=sort(d.x(d.mask(:,s),s));
    cuts=interp1(1:numel(x),x,1+(numel(x)-1)*[.10 .25]);
    for k=1:2
        keep=r & d.x(:,s)>cuts(k);
        maps(:,k+1,s)=(inc(:,keep)*freq(keep,s))./sum(inc(:,keep),2);
    end
end
maps=mean(maps,3);
end
