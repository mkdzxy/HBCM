function v=r2_ig(stream,a,b,upper,sz)
% IG(a,b) on (0,upper], using Gamma survival inversion, no clipping.
if nargin<4, upper=Inf; end
if nargin<5, sz=size(b); end
assert(isscalar(a)&&isfinite(a)&&a>0,'HBCM:IGShape','Invalid IG shape');
assert(all(isfinite(b(:))&b(:)>0)&&isscalar(upper)&&upper>0,'HBCM:IGScale','Invalid scale/bound');
if isscalar(b), b=repmat(b,sz); else, assert(isequal(size(b),sz)); end
v=zeros(sz);
for j=1:numel(b)
    threshold=b(j)/upper;
    q=gammainc(threshold,a,'upper');
    r=rand(stream); while r==0, r=rand(stream); end
    if q>realmin && r*q>0
        y=gammaincinv(r*q,a,'upper');
    else
        % For a far right tail, a shifted exponential dominates the Gamma.
        assert(threshold>max(a-1,0),'HBCM:IGTail','Tail sampler outside valid domain');
        rate=1-max(a-1,0)/threshold;
        accepted=false;
        for k=1:1000000
            u=rand(stream); if u==0, continue; end
            e=-log(u)/rate;
            log_accept=(a-1)*log1p(e/threshold)-(1-rate)*e;
            if log(rand(stream))<=log_accept
                y=threshold+e; accepted=true; break;
            end
        end
        assert(accepted,'HBCM:IGTail','Tail sampler failed; no clipped draw returned');
    end
    v(j)=b(j)/y;
end
assert(all(isfinite(v(:))&v(:)>0&v(:)<upper),'HBCM:IGDraw', ...
    'IG draw outside support or unresolved at upper boundary; no replacement returned');
end
