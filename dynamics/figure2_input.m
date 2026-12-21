function [z,x,network,fc,sc,finish] = figure2_input(k)
% Regenerate the 20 simulated datasets underlying 27 Figure 2 fits.
% D (19:26) varies only the prior. E-F (27) uses two groups of 15.
validateattributes(k,{'numeric'},{'scalar','integer','>=',1,'<=',27});
old=rng; cleanup=onCleanup(@()rng(old));
rng(42,'twister');
[sc,network]=template();
if k>=19 && k<=26, k=19; end
if k>1
    % The original fits consumed the same stream as the next simulation.
    state=rng;
    states=load(fullfile(fileparts(mfilename('fullpath')),'streams.mat'),'afterFit');
    state.State=states.afterFit(:,k-1);
    rng(state);
end
gains=.8:.025:1.2;
if k<=17
    G=repmat(gains(k),1,30);
elseif k<=19
    G=ones(1,30);
else
    G=repelem([.5 1.2],15);
end
noise=.04*(1+(k<=17));
x=zeros(30,50,50); fc=x;
for s=1:30
    factor=1+.08*randn(50);
    S=sc.*max(min((factor+factor')/2,1.2),.8);
    S=(S+S')/2;
    S=S/max(abs(eig(S)));
    x(s,:,:)=log(S+.01);
    sigma=noise*(.85+.3*rand);
    tau=.9+.2*rand(50,1);
    F=bold(S,G(s),sigma,tau);
    e=.02*randn(50);
    e=(e+e')/2; e(1:51:end)=0;
    fc(s,:,:)=max(min(F+e,1),-1);
end
z=atanh(max(min(fc,.9999),-.9999));
finish=rng;
end

function [S,network]=template()
network=repelem((1:4)',[13 13 12 12]);
centers=randn(4,3)*50;
coords=zeros(50,3);
for k=1:4
    idx=find(network==k);
    coords(idx,:)=centers(k,:)+randn(numel(idx),3)*12;
end
S=zeros(50);
for k=1:4
    a=find(network==k);
    for l=k:4
        b=find(network==l);
        if k==l, scale=1; decay=25; else, scale=.2; decay=30; end
        block=scale*gamrnd(2,.5,numel(a),numel(b));
        for i=1:numel(a)
            for j=1:numel(b)
                d=norm(coords(a(i),:)-coords(b(j),:));
                block(i,j)=block(i,j)*exp(-d/decay);
            end
        end
        S(a,b)=block;
        if l~=k, S(b,a)=block'; end
    end
end
S(1:51:end)=0;
for k=1:4
    idx=find(network==k);
    h=idx(randperm(numel(idx),1));
    S(h,:)=S(h,:)*1.5; S(:,h)=S(:,h)*1.5;
end
S=(S+S')/2; S=S/max(abs(eig(S)));
end

function F=bold(S,G,sigma,tau)
% Euler discretization in the original study. The noise scales with dt.
dt=.001; steps=400000;
activity=zeros(50,steps);
u=randn(50,1)*.5;
innov=randn(50,steps)*max(sigma,.05);
tau=tau.*(.85+.3*rand(50,1));
rate=-(1./tau);
for t=1:steps
    u=u+dt*(rate.*u+G*(S*u)+innov(:,t));
    u=max(-10,min(10,u));
    activity(:,t)=u;
end
clear innov
% Double-gamma response sampled every 2 s after centered convolution.
t=0:dt:(32-dt);
gammaHRF=@(a)(t.^a).*exp(-t/.9)/(.9^(a+1)*gamma(a+1));
hrf=gammaHRF(6)-.35*gammaHRF(12);
hrf=hrf/(sum(hrf)*dt);
B=zeros(50,200);
for i=1:50
    y=conv(activity(i,:),hrf,'same');
    B(i,:)=y(1:2000:end);
end
t=(1:200)/200;
[b,a]=butter(2,[.01 .08]/.25,'bandpass');
for i=1:50
    row=B(i,:);
    if std(row)>1e-10, row=row-polyval(polyfit(t,row,1),t);
    else, row=randn(1,200)*.1; end
    B(i,:)=row;
end
for i=1:50
    row=B(i,:);
    if std(row)>1e-10, row=filtfilt(b,a,row);
    else, row=randn(1,200)*.1; end
    B(i,:)=row-mean(row);
end
for i=find(std(B,0,2)<1e-10)'
    B(i,:)=.1*randn(1,200);
end
F=corrcoef(B'); F(1:51:end)=0;
F=max(min((F+F')/2,1),-1);
assert(all(isfinite(F(:))));
end
