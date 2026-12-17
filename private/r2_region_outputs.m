function out=r2_region_outputs(d,pred,selected,epsilon)
% Eq.(4) draw-level index. Empty selection -> 0 (R1 convention), with coverage.
% epsilon is explicitly frozen by caller; never inferred from hidden/test FC.
assert(isscalar(epsilon)&&isfinite(epsilon)&&epsilon>0);
assert(isequal(size(pred),size(selected),size(d.mask)));
eligible=d.mask&abs(d.z)>=epsilon;active=eligible&selected;
assert(all(isfinite(pred(d.mask))));
rel=zeros(size(d.z));rel(active)=abs(d.z(active)-pred(active))./abs(d.z(active));
inc=sparse([d.i;d.j],[(1:d.E)';(1:d.E)'],1,d.N,d.E);
count=inc*double(active);err=inc*rel;index=zeros(d.N,d.S);nz=count>0;
index(nz)=exp(-err(nz)./count(nz));
eligible_count=inc*double(eligible);valid_count=inc*double(d.mask);
selected_count=inc*double(selected&d.mask);
membership_fraction=selected_count./valid_count;membership_fraction(valid_count==0)=NaN;
network=zeros(d.B,d.S);network_valid=network;
for b=1:d.B
    rows=d.rows{b};network_valid(b,:)=sum(d.mask(rows,:),1);
    network(b,:)=sum(selected(rows,:)&d.mask(rows,:),1)./network_valid(b,:);
end
network(network_valid==0)=NaN;
out=struct('regional_index',index,'eligible_count',eligible_count,'selected_count',count, ...
    'valid_count',valid_count,'selection_defined',nz,'regional_membership_fraction',membership_fraction, ...
    'network_indicator_density',network,'network_valid_count',network_valid,'epsilon',epsilon);
end
