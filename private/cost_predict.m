function [f,L]=cost_predict(x,knots,ell,delta,u)
% Same f = Kxz R^{-1}u; only change multiplication/solve order.
assert(isfinite(ell)&&ell>0&&isfinite(delta)&&delta>0);
r=sqrt(3)*abs(knots(:)-knots(:)')/ell;
R=(1+r).*exp(-r)+delta*eye(numel(knots));L=chol(R,'lower');
cross=matern32_fused_mex(x,knots,ell);
f=cross*(L'\(L\u));assert(all(isfinite(f)));
end
