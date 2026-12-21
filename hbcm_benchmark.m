function hbcm_benchmark(mode)
% Generate Table 1 inputs or run both chains. Completed fits can be reused.
if nargin==0, mode="fit"; end
assert(ismember(string(mode),["fit","inputs"]));
old = maxNumCompThreads(1);
cleanup = onCleanup(@()maxNumCompThreads(old));
folder = fullfile('results','benchmark');
if ~isfolder(folder), mkdir(folder); end
for form = ["linear","sigmoid","quadratic","sinusoidal","mixed","random"]
    for snr = [.3 .5 .8]
        if form=="random" && snr~=.5, continue; end
        key = sprintf('%s_snr%02d',form,round(10*snr));
        seeds = [96001 96002];
        if form=="random", key='no_signal'; seeds=[96101 96102]; end
        [z,x,network,truth] = hbcm_simulate(form,snr);
        input = fullfile(folder,[key '.mat']);
        if isfile(input)
            a = load(input);
            assert(isequal(a.x,x) && isequal(a.z,z) && isequal(a.truth,truth) ...
                && isequal(a.network,network),'Unexpected benchmark inputs');
        else
            save(input,'x','z','truth','network','-v7');
        end
        if strcmp(mode,'inputs'), continue; end
        for seed = seeds
            out = fullfile(folder,sprintf('%s_%d.mat',key,seed));
            if isfile(out)
                fprintf('Reusing %s\n',out);
                continue
            end
            model = HBCMChain(z,x,network,'Seed',seed,'KnotSeed',62001, ...
                'NInducing',150,'FilterSC',false,'FusedKernel',false);
            assert(nnz(model.data.mask)==23400);
            count = zeros(size(truth));
            for iter=1:15000
                model.sweep();
                if iter>5000 && mod(iter,5)==0
                    count = count + model.state.w;
                end
                if mod(iter,1000)==0, fprintf('%s %d %d/15000\n',key,seed,iter); end
            end
            rho = count/2000;
            tmp = [tempname(folder) '.mat'];
            save(tmp,'rho','seed','-v7');
            movefile(tmp,out);
        end
    end
end
end
