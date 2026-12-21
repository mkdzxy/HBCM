function hbcm_summary(folder)
% Figures 3-5. Summarize one saved chain in the study's ROI order.
r = readtable(fullfile(folder,'region.csv'));
a = load(fullfile(folder,'chain.mat'),'Pis','network_ids');
t = readtable(fullfile(fileparts(mfilename('fullpath')),'analysis','topic_ranks.tsv'), ...
    'FileType','text','Delimiter','\t','VariableNamingRule','preserve');
assert(isequal(t.ROI_ID,r.Region) && isequal(t.Network_ID,r.Network,a.network_ids));
assert(all(abs(mean(a.Pis,2)-r.P)<1e-10),'Mismatched regional summaries.');

% Balanced two-way random effects on region-by-participant selected fractions.
[n,s] = size(a.Pis);
X = a.Pis-mean(a.Pis,'all');
ssR = s*sum(mean(X,2).^2);
ssS = n*sum(mean(X,1).^2);
err = (sum(X.^2,'all')-ssR-ssS)/((n-1)*(s-1));
v = [(ssR/(n-1)-err)/s, (ssS/(s-1)-err)/n, err];
parts = array2table(100*v/sum(v),'VariableNames',{'Region','Participant','Residual'});
writetable(parts,fullfile(folder,'variance_percent.csv'));
p = mean(a.Pis,1)';
writetable(table((1:s)',p,'VariableNames',{'Participant','P'}),fullfile(folder,'participants.csv'));
fprintf('Selected fraction: mean %.4f, SD %.4f\n',mean(p),std(p));
disp(parts)
[~,order] = sort(r.C,'descend');
top = order(1:ceil(n/4));
fprintf('Highest and lowest C: regions %d and %d. Visual/somatomotor: %d of top %d.\n', ...
    r.Region(order(1)),r.Region(order(end)),nnz(ismember(r.Network(top),1:4)),numel(top));
% The map ranks retain ties. These are descriptive correlations only.
rho = corr(r.C,t{:,3:end},'Type','Spearman')';
topics = table(string(t.Properties.VariableNames(3:end))',rho,'VariableNames',{'Topic','Spearman'});
writetable(topics,fullfile(folder,'topics.csv'));
end
