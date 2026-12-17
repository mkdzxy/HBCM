function hbcm_save(result,folder)
% Export a completed chain to a new local directory. Keep data files private.
assert(~isfolder(folder) && ~isfile(folder),'Use a new directory per chain.');
[ok,msg,id] = mkdir(folder);
assert(ok && isempty(id),'Cannot create a new directory: %s',msg);
writetable(result.region,fullfile(folder,'region.csv'));
writetable(result.network,fullfile(folder,'network.csv'));
% Flat numeric arrays keep the diagnostics independent of MATLAB table formats.
result.labels = char(result.parameters);
result.seed = result.config.Seed;
result.network_ids = result.region.Network;
result = rmfield(result,{'region','network','parameters'});
save(fullfile(folder,'chain.mat'),'-struct','result','-v7.3');
end
