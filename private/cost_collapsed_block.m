function [ell,sf2,beta,pred,accepted]=cost_collapsed_block(stream,ell,sf2,x,y,knots,noise,alpha_var,delta,h,upper,step,kernel)
% A joint (ell,log(sf2)) symmetric random-walk MH move on the marginal,
% immediately followed by the unchanged exact joint alpha/u conditional.
% This whole block preserves p(ell,sf2,alpha,u | remaining variables).
% Do not condition another update on stale alpha/u after the marginal move.
[old,~,gaussian,D]=cost_marginal(ell,log(sf2),x,y,knots,noise,alpha_var,delta,h,upper,kernel);
assert(isfinite(old),'HBCM:MarginalTarget','Current marginal target is not finite');
proposal=[ell;log(sf2)]+step(:).*randn(stream,2,1);
[new,~,gp,Dp]=cost_marginal(proposal(1),proposal(2),x,y,knots,noise,alpha_var,delta,h,upper,kernel);
accepted=log(rand(stream))<new-old;
if accepted,ell=proposal(1);sf2=exp(proposal(2));D=Dp;gaussian=gp;end
v=gaussian.mean_v+gaussian.C'\randn(stream,numel(knots)+1,1);
beta=gaussian.B*v;
pred=D*v; % same conditional prediction, without constructing A
end

function [target,loglik,g,D]=cost_marginal(ell,logsf2,x,y,knots,noise,alpha_var,delta,h,upper,kernel)
% Same integrated density. A*L = Kxz/L' avoids full A and A*L rebuild.
target=-Inf;loglik=-Inf;g=[];D=[];
if ~isfinite(ell)||~isfinite(logsf2)||ell<h.ell(1)||ell>h.ell(2)||logsf2>log(upper),return;end
sf2=exp(logsf2);if sf2==0||~isfinite(sf2),return;end
y=y(:);assert(numel(x)==numel(y)&&noise>0&&alpha_var>0);
r=sqrt(3)*abs(knots(:)-knots(:)')/ell;R=(1+r).*exp(-r)+delta*eye(numel(knots));L=chol(R,'lower');
cross=kernel(x,knots,ell);
D=[sqrt(alpha_var)*ones(numel(y),1),sqrt(sf2)*(cross/L')];
B=blkdiag(sqrt(alpha_var),sqrt(sf2)*L);
C=chol(eye(size(B,1))+D'*D/noise,'lower');vmean=C'\(C\(D'*y/noise));
residual=y-D*vmean;quadratic=sum(residual.^2)/noise+sum(vmean.^2);
loglik=-.5*(numel(y)*log(2*pi*noise)+2*sum(log(diag(C)))+quadratic);
logprior=-h.a_f*logsf2-h.b_f/sf2-.5*((ell-h.ell(3))/h.ell(4))^2;
target=loglik+logprior;g=struct('B',B,'C',C,'mean_v',vmean);
end
