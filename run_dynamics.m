function run_dynamics(mode,cases)
% Figure 2: run_dynamics('revised') fits both chains. 'inputs' generates data only.
% Stable linear simulation: run_dynamics('ou').
% Optional case numbers: A 1:17, B-C 18, D 19:26, E-F 27.
if nargin<2, cases=1:27; end
assert(ismember(string(mode),["inputs","original","revised","ou","ou-original"]));
validateattributes(cases,{'numeric'},{'row','integer','>=',1,'<=',27});
folder=fullfile('results','dynamics');
if ~isfolder(folder), mkdir(folder); end
oldPath=path; oldRng=rng; threads=maxNumCompThreads;
cleanup=onCleanup(@()restore(oldPath,oldRng,threads));
addpath(fullfile(fileparts(mfilename('fullpath')),'dynamics'));
if endsWith(mode,'original')
    % Read only the original sampler from the pinned Git object, locally.
    file=fullfile(folder,'HierarchicalSpikeSlab_MCMC.m');
    if ~isfile(file)
        cmd='git cat-file blob 4ac478ad0e39359db81234f238f717f1abd7eee3';
        [status,code]=system(cmd);
        assert(status==0,'Legacy mode requires a full Git clone containing the archived class.');
        fid=fopen(file,'w','n','UTF-8'); assert(fid>=0);
        fprintf(fid,'%s',code); fclose(fid);
    end
    addpath(fullfile(pwd,folder));
    assert(strcmp(which('HierarchicalSpikeSlab_MCMC'),fullfile(pwd,file)), ...
        'Another copy of the archived class is on the path. Use a fresh session.');
end
if startsWith(mode,'ou')
    a=load(fullfile(folder,'ou.mat')); a.network=double(a.network(:));
    assert(isequal(size(a.z),[30 40 40]));
    if strcmp(mode,'ou')
        revised(a,0,[1 1],folder);
    else
        for seed=[7401 7402]
            out=fullfile(folder,sprintf('ou_%d.mat',seed));
            if isfile(out), continue; end
            rng(seed,'twister');
            m=HierarchicalSpikeSlab_MCMC(a.z,a.x,a.network,'auto_filter_sc',false);
            m.fit('n_iterations',15000,'burn_in',5000,'thin',5,'verbose',false, ...
                'enable_monitoring',false,'monitoring_display',false);
            extractFit(m,0,seed,a.network,[1 1],out);
        end
    end
    return
end
% Weak and strong variance-prior scales, in panel D order.
prior=[1 1; 2 1; .5 1; 1 2; 1 .5; 1.5 1.5; .7 .7; .3 3];
for k=cases
    id=k; scales=[1 1];
    if k>=19 && k<=26, id=19; scales=prior(k-18,:); end
    file=fullfile(folder,sprintf('input%02d.mat',id));
    if ~isfile(file)
        fprintf('Generating Figure 2 input %d\n',id);
        [z,x,network,~,~,finish]=figure2_input(id);
        tmp=[tempname(folder) '.mat'];
        save(tmp,'z','x','network','finish','-v7');
        movefile(tmp,file);
    end
    if strcmp(mode,'inputs'), continue; end
    a=load(file); a.network=double(a.network(:));
    assert(isequal(size(a.z),[30 50 50]) && isequal(size(a.z),size(a.x)));
    if strcmp(mode,'original')
        out=fullfile(folder,sprintf('fig%02d_original.mat',k));
        if isfile(out), continue; end
        original(a,k,scales,out);
    else
        revised(a,k,scales,folder);
    end
end
end

function original(a,k,scales,out)
% Optional legacy comparison only. All Figure 2 panels use chain 1 of the main fit.
state=a.finish;
if k>=20 && k<=26
    streams=load(fullfile(fileparts(mfilename('fullpath')),'dynamics','streams.mat'),'afterFit');
    state.State=streams.afterFit(:,k-1);
end
rng(state);
m=HierarchicalSpikeSlab_MCMC(a.z,a.x,a.network);
if k>=19 && k<=26
    m.setHyperparameters('a_w',1,'b_w',scales(1),'a_s',1,'b_s',scales(2));
end
m.fit('n_iterations',2000,'burn_in',1000,'thin',2,'verbose',false);
extractFit(m,k,0,a.network,scales,out);
end

function extractFit(m,k,seed,network,scales,out)
n=numel(network);
r=m.getResults();
C=r.region_coupling_strength.coupling_strength;
W=reshape(r.w_indicators_mean,n*n,30);
rho=W(triu(true(n),1),:);
saveFit(out,k,seed,network,C,rho,scales,NaN,[],[]);
end

function revised(a,k,scales,folder)
old=maxNumCompThreads(1);
cleanup=onCleanup(@()maxNumCompThreads(old));
if k==0
    key='ou'; seeds=96301:96302;
else
    key=sprintf('fig%02d',k); seeds=97000+10*k+(1:2);
end
epsilon=.01*std(a.z(:),0);
% Record the schedule and inputs so an incompatible fit cannot be reused.
steps=15000; burn=5000; thin=5; knots=150; limited=k>=8;
schedule=[steps burn thin knots limited];
digest=java.security.MessageDigest.getInstance('SHA-256');
for v={a.x,a.z,a.network}
    digest.update(typecast(double(v{1}(:)),'int8'));
end
inputHash=digest.digest();
for seed=seeds
    out=fullfile(folder,sprintf('%s_%d.mat',key,seed));
    if isfile(out)
        cached=load(out);
        assert(all(isfield(cached,{'schedule','inputHash','scales','k','seed','C','rho','empty','cluster'})) && ...
            isequal(cached.schedule,schedule) && ...
            isequal(size(cached.C),[numel(a.network),30]) && ...
            isequal(size(cached.rho),[nchoosek(numel(a.network),2),30]) && ...
            isequal(cached.inputHash,inputHash) && isequal(cached.scales,scales) && ...
            cached.k==k && cached.seed==seed, ...
            'Incompatible or unverified fit: %s. Use a fresh results folder.',out);
        continue
    end
    model=HBCMChain(a.z,a.x,a.network,'Seed',seed,'NInducing',knots, ...
        'FilterSC',false,'FusedKernel',false,'VarianceScales',scales,'ModifiedWarmup',limited);
    d=model.data; assert(all(d.mask(:)));
    C=zeros(d.N,d.S); rho=zeros(d.E,d.S); empty=0;
    for iter=1:steps
        model.sweep();
        if mod(iter,1000)==0, fprintf('%s %d: %d/15000\n',key,seed,iter); end
        if iter<=burn || mod(iter-burn,thin)~=0, continue; end
        st=model.state;
        rho=rho+st.w;
        [~,pred]=cost_predict_state(model,st);
        regions=r2_region_outputs(d,pred,st.w,epsilon);
        C=C+regions.regional_index;
        empty=empty+nnz(~regions.selection_defined);
    end
    n=(steps-burn)/thin;
    saveFit(out,k,seed,a.network,C/n,rho/n,scales,empty/(n*d.N*d.S),schedule,inputHash);
end
end

function saveFit(out,k,seed,network,C,rho,scales,empty,schedule,inputHash)
assert(all(isfinite(C(:))) && all(rho(:)>=0 & rho(:)<=1));
cluster=[];
if k==27
    % Reuse the study's k-means starts and align arbitrary labels in sample.
    streams=load(fullfile(fileparts(mfilename('fullpath')),'dynamics','streams.mat'),'afterFit');
    rng(42,'twister'); state=rng; state.State=streams.afterFit(:,27);
    rng(state);
    cluster=kmeans(C',2,'Replicates',10);
    labels=repelem([1;2],15);
    if nnz(cluster==labels)<15, cluster=3-cluster; end
end
tmp=[tempname(fileparts(out)) '.mat'];
save(tmp,'k','seed','network','C','rho','scales','cluster','empty','schedule','inputHash','-v7');
movefile(tmp,out);
end

function restore(oldPath,oldRng,threads)
path(oldPath); rng(oldRng); maxNumCompThreads(threads);
end
