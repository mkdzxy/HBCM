function [p,pred,psi_range]=cost_predict_state(fixed,st)
% Deterministic reconstruction from saved continuous parameters and fixed data.
d=fixed.data;p=nan(size(d.z));pred=p;psi=st.gamma(d.group)+st.eta+st.zeta';
psi_range=[min(psi(d.mask)),max(psi(d.mask))];
for b=1:d.B
    r=d.rows{b};m=d.mask(r,:);x=d.x(r,:);z=d.z(r,:);ps=psi(r,:);
    if strcmp(fixed.config.Mode,'full'),fv=cost_predict(x(m),fixed.knots{b},st.ell(b),fixed.config.Nugget,st.u{b},fixed.kernel);
    else,fv=zeros(nnz(m),1);end
    y=st.alpha(b)+fv;zv=z(m);zv=zv(:);pv=ps(m);pv=pv(:);
    delta=pv+HBCMChain.logNormal(zv,y,st.strong_var(b))-HBCMChain.logNormal(zv,0,st.weak_var);
    pp=nan(size(m));pp(m)=exp(-HBCMChain.softplus(-delta));p(r,:)=pp;
    yy=nan(size(m));yy(m)=y;pred(r,:)=yy;
end
end
