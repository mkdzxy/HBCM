function hbcm_human(file,seeds)
% Primary BHA2 analysis. Each chain is saved separately on completion.
if nargin<1 || isempty(file)
    file = fullfile('processed_data_391roi_yeo17networks_standard','processed_data.mat');
end
if nargin<2, seeds = [97001 97002]; end
assert(isrow(seeds) && all(ismember(seeds,[97001 97002])));
a = load(file,'z_data','x_data','network_assignment_reordered','roi_coords');
assert(isequal(size(a.z_data),[136 378 378]),'Expected the 378-region BHA2 input.');
assert(isequal(size(a.roi_coords),[378 3]),'Expected MNI centroids in study ROI order.');
old = maxNumCompThreads(4);
cleanup = onCleanup(@()maxNumCompThreads(old));
for seed = seeds
    folder = fullfile('results',num2str(seed));
    assert(~isfolder(folder),'Output exists. Choose the other seed or a fresh location.');
    r = hbcm_fit(a.z_data,a.x_data,a.network_assignment_reordered,seed,8000,3000,5,150,a.roi_coords);
    hbcm_save(r,folder);
    assert(nnz(isfinite(r.rho))==3807443 && sum(r.reporting_neighbors(:))==2*3789005, ...
        'Observation counts differ from the paper. Check preprocessing.');
    hbcm_summary(folder);
    clear r
end
end
