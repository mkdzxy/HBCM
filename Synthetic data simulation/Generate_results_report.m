%% 结果汇总报告生成 - 输出完整TXT文件
% 将仿真结果按照 SNR 和 Relationship Type 分组汇总并保存为文本文件

clear; clc;

% ========== 配置输出文件 ==========
output_filename = 'simulation_results_summary_report.txt';
fid = fopen(output_filename, 'w');

if fid == -1
    error('无法创建输出文件: %s', output_filename);
end

fprintf('正在生成结果报告...\n');

% ========== 加载数据 ==========
% 替换为您的实际文件名
load('simulation_results/simulation_results_20251124_233504.mat');

% ========== 从 all_results 重建 summary_data ==========
result_fields = fieldnames(all_results);
n_results = length(result_fields);

% 初始化汇总数据
summary_data = [];

for i = 1:n_results
    entry = all_results.(result_fields{i});
    summary_table = entry.comparison.summary;
    
    % 添加条件信息到每一行
    n_methods = height(summary_table);
    scale_col = repmat({entry.scale}, n_methods, 1);
    snr_col = repmat(entry.snr, n_methods, 1);
    rel_type_col = repmat({entry.relationship_type}, n_methods, 1);
    
    % 合并表格
    extended_table = [table(scale_col, snr_col, rel_type_col, ...
        'VariableNames', {'Scale', 'SNR', 'RelationType'}), summary_table];
    
    if isempty(summary_data)
        summary_data = extended_table;
    else
        summary_data = [summary_data; extended_table];
    end
end

% ========== 提取配置信息 ==========
unique_snr = unique(summary_data.SNR);
unique_rel = unique(summary_data.RelationType);
unique_methods = unique(summary_data.Method);

n_snr = length(unique_snr);
n_rel = length(unique_rel);
n_methods = length(unique_methods);

% ========== 写入文件头 ==========
fprintf(fid, '================================================================================\n');
fprintf(fid, '                    SIMULATION RESULTS COMPREHENSIVE REPORT                     \n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '\n');
fprintf(fid, 'Generated: %s\n', datestr(now));
fprintf(fid, 'Data Source: simulation_results_20251124_233504.mat\n');
fprintf(fid, '\n');
fprintf(fid, '--------------------------------------------------------------------------------\n');
fprintf(fid, 'EXPERIMENTAL CONFIGURATION\n');
fprintf(fid, '--------------------------------------------------------------------------------\n');
fprintf(fid, '\n');
fprintf(fid, 'Number of SNR Levels: %d\n', n_snr);
fprintf(fid, 'SNR Values: %s\n', num2str(unique_snr'));
fprintf(fid, '\n');
fprintf(fid, 'Number of Relationship Types: %d\n', n_rel);
fprintf(fid, 'Relationship Types: %s\n', strjoin(unique_rel, ', '));
fprintf(fid, '\n');
fprintf(fid, 'Number of Methods Compared: %d\n', n_methods);
fprintf(fid, 'Methods:\n');
for m = 1:n_methods
    fprintf(fid, '  %d. %s\n', m, unique_methods{m});
end
fprintf(fid, '\n');
fprintf(fid, 'Total Number of Experimental Conditions: %d (SNR) × %d (Rel. Types) = %d\n', ...
    n_snr, n_rel, n_snr * n_rel);
fprintf(fid, '\n\n');

% 同时在屏幕上显示进度
fprintf('配置信息:\n');
fprintf('  SNR 水平: %d 个\n', n_snr);
fprintf('  关系类型: %d 个\n', n_rel);
fprintf('  方法数量: %d 个\n', n_methods);
fprintf('  总实验条件: %d\n', n_snr * n_rel);
fprintf('\n');

%% ========== 为每种关系类型生成详细报告 ==========

fprintf(fid, '================================================================================\n');
fprintf(fid, '                    DETAILED RESULTS BY RELATIONSHIP TYPE                      \n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '\n\n');

for rel_idx = 1:n_rel
    rel_type = unique_rel{rel_idx};
    
    fprintf('正在处理关系类型: %s (%d/%d)\n', rel_type, rel_idx, n_rel);
    
    fprintf(fid, '\n');
    fprintf(fid, '################################################################################\n');
    fprintf(fid, '##  RELATIONSHIP TYPE: %-54s ##\n', upper(rel_type));
    fprintf(fid, '################################################################################\n');
    fprintf(fid, '\n');
    
    % 筛选当前关系类型的数据
    rel_data = summary_data(strcmp(summary_data.RelationType, rel_type), :);
    
    % ========== 表1: Sensitivity (TPR) ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 1: Sensitivity (True Positive Rate / Recall) - Values in %%           │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    % 表头
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    % 每个方法一行
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                tpr_val = rel_data.Sensitivity(idx(1)) * 100;
                fprintf(fid, '%12.2f', tpr_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
    
    % ========== 表2: Specificity (TNR) ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 2: Specificity (True Negative Rate) - Values in %%                    │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                tnr_val = rel_data.Specificity(idx(1)) * 100;
                fprintf(fid, '%12.2f', tnr_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
    
    % ========== 表3: Precision (PPV) ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 3: Precision (Positive Predictive Value) - Values in %%               │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                prec_val = rel_data.Precision(idx(1)) * 100;
                fprintf(fid, '%12.2f', prec_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
    
    % ========== 表4: FDR ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 4: False Discovery Rate (FDR) - Values in %%                          │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                fdr_val = rel_data.FDR(idx(1)) * 100;
                fprintf(fid, '%12.2f', fdr_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
    
    % ========== 表5: F1-Score ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 5: F1-Score (Harmonic Mean of Precision and Recall) - Values in %%   │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                f1_val = rel_data.F1(idx(1)) * 100;
                fprintf(fid, '%12.2f', f1_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
    
    % ========== 表6: AUC ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 6: AUC (Area Under ROC Curve) - Values in %%                          │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                auc_val = rel_data.AUC(idx(1)) * 100;
                fprintf(fid, '%12.2f', auc_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
    
    % ========== 表7: Accuracy ==========
    fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
    fprintf(fid, '│ TABLE 7: Accuracy (Overall Correct Classification Rate) - Values in %%      │\n');
    fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
    fprintf(fid, '\n');
    
    fprintf(fid, '%-25s', 'Method');
    for s = 1:n_snr
        fprintf(fid, '%12s', sprintf('SNR=%.0f%%', unique_snr(s)*100));
    end
    fprintf(fid, '\n');
    fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*n_snr));
    
    for m = 1:n_methods
        method_name = unique_methods{m};
        fprintf(fid, '%-25s', method_name);
        
        for s = 1:n_snr
            snr_val = unique_snr(s);
            idx = find(strcmp(rel_data.Method, method_name) & ...
                      abs(rel_data.SNR - snr_val) < 1e-6);
            
            if ~isempty(idx)
                acc_val = rel_data.Accuracy(idx(1)) * 100;
                fprintf(fid, '%12.2f', acc_val);
            else
                fprintf(fid, '%12s', 'N/A');
            end
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\n\n');
end

%% ========== 生成跨关系类型的总体汇总 ==========

fprintf('正在生成跨关系类型总体汇总...\n');

fprintf(fid, '\n\n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '                    OVERALL PERFORMANCE SUMMARY                                 \n');
fprintf(fid, '            (Averaged Across All SNR Levels and Relationship Types)            \n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '\n');

% 计算每个方法在所有条件下的平均性能
avg_performance = table();
avg_performance.Method = unique_methods;

metrics_to_avg = {'Sensitivity', 'Specificity', 'Precision', 'FDR', 'F1', 'AUC', 'Accuracy'};
for i = 1:length(metrics_to_avg)
    metric_name = metrics_to_avg{i};
    avg_vals = zeros(n_methods, 1);
    
    for m = 1:n_methods
        method_data = summary_data(strcmp(summary_data.Method, unique_methods{m}), :);
        avg_vals(m) = mean(method_data.(metric_name), 'omitnan');
    end
    
    avg_performance.(metric_name) = avg_vals * 100; % 转换为百分比
end

% 写入平均性能表
fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
fprintf(fid, '│                        AVERAGE PERFORMANCE TABLE                            │\n');
fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
fprintf(fid, '\n');

% 表头
fprintf(fid, '%-25s', 'Method');
for i = 1:length(metrics_to_avg)
    fprintf(fid, '%10s', metrics_to_avg{i});
end
fprintf(fid, '\n');
fprintf(fid, '%s\n', repmat('-', 1, 25 + 10*length(metrics_to_avg)));

% 数据行
for m = 1:n_methods
    fprintf(fid, '%-25s', unique_methods{m});
    for i = 1:length(metrics_to_avg)
        fprintf(fid, '%10.2f', avg_performance.(metrics_to_avg{i})(m));
    end
    fprintf(fid, '\n');
end
fprintf(fid, '\n');

% 添加说明
fprintf(fid, 'Note: All values are in percentage (%%). \n');
fprintf(fid, '      FDR = False Discovery Rate (lower is better)\n');
fprintf(fid, '      All other metrics: higher is better\n');
fprintf(fid, '\n\n');

%% ========== 生成性能排名分析 ==========

fprintf(fid, '================================================================================\n');
fprintf(fid, '                         PERFORMANCE RANKING ANALYSIS                           \n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '\n');

% 对每个指标计算排名
ranking_metrics = {'Sensitivity', 'Specificity', 'Precision', 'F1', 'AUC', 'Accuracy'};

fprintf(fid, '┌────────────────────────────────────────────────────────────────────────────┐\n');
fprintf(fid, '│ METHOD RANKINGS (1 = Best, %d = Worst)                                      │\n', n_methods);
fprintf(fid, '└────────────────────────────────────────────────────────────────────────────┘\n');
fprintf(fid, '\n');

% 表头
fprintf(fid, '%-25s', 'Method');
for i = 1:length(ranking_metrics)
    fprintf(fid, '%12s', ranking_metrics{i});
end
fprintf(fid, '%12s\n', 'Avg Rank');
fprintf(fid, '%s\n', repmat('-', 1, 25 + 12*(length(ranking_metrics)+1)));

% 计算排名
method_avg_ranks = zeros(n_methods, 1);
for m = 1:n_methods
    method_ranks = zeros(1, length(ranking_metrics));
    
    for i = 1:length(ranking_metrics)
        metric_name = ranking_metrics{i};
        metric_values = avg_performance.(metric_name);
        
        % 对该指标的所有方法排序（降序，值越大越好）
        [~, sort_idx] = sort(metric_values, 'descend');
        ranks = zeros(size(sort_idx));
        ranks(sort_idx) = 1:length(sort_idx);
        
        method_ranks(i) = ranks(m);
    end
    
    method_avg_ranks(m) = mean(method_ranks);
    
    % 写入该方法的排名
    fprintf(fid, '%-25s', unique_methods{m});
    for i = 1:length(ranking_metrics)
        fprintf(fid, '%12d', method_ranks(i));
    end
    fprintf(fid, '%12.2f\n', method_avg_ranks(m));
end
fprintf(fid, '\n');

% 找出最佳方法
[~, best_method_idx] = min(method_avg_ranks);
fprintf(fid, 'BEST OVERALL METHOD (by average rank): %s (Avg Rank = %.2f)\n', ...
    unique_methods{best_method_idx}, method_avg_ranks(best_method_idx));
fprintf(fid, '\n\n');

%% ========== 生成条件特定的最佳方法分析 ==========

fprintf(fid, '================================================================================\n');
fprintf(fid, '                    BEST METHOD BY CONDITION ANALYSIS                           \n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '\n');

fprintf(fid, 'Analysis of which method performed best under each specific condition\n');
fprintf(fid, '(based on AUC metric)\n');
fprintf(fid, '\n');

% 按关系类型统计
fprintf(fid, 'BY RELATIONSHIP TYPE:\n');
fprintf(fid, '%s\n', repmat('-', 1, 80));
for rel_idx = 1:n_rel
    rel_type = unique_rel{rel_idx};
    rel_data = summary_data(strcmp(summary_data.RelationType, rel_type), :);
    
    method_avg_auc = zeros(n_methods, 1);
    for m = 1:n_methods
        method_data = rel_data(strcmp(rel_data.Method, unique_methods{m}), :);
        method_avg_auc(m) = mean(method_data.AUC, 'omitnan');
    end
    
    [best_auc, best_idx] = max(method_avg_auc);
    fprintf(fid, '  %-15s : Best = %-30s (Avg AUC = %.4f)\n', ...
        rel_type, unique_methods{best_idx}, best_auc);
end
fprintf(fid, '\n');

% 按SNR水平统计
fprintf(fid, 'BY SNR LEVEL:\n');
fprintf(fid, '%s\n', repmat('-', 1, 80));
for s = 1:n_snr
    snr_val = unique_snr(s);
    snr_data = summary_data(abs(summary_data.SNR - snr_val) < 1e-6, :);
    
    method_avg_auc = zeros(n_methods, 1);
    for m = 1:n_methods
        method_data = snr_data(strcmp(snr_data.Method, unique_methods{m}), :);
        method_avg_auc(m) = mean(method_data.AUC, 'omitnan');
    end
    
    [best_auc, best_idx] = max(method_avg_auc);
    fprintf(fid, '  SNR = %.0f%% : Best = %-30s (Avg AUC = %.4f)\n', ...
        snr_val*100, unique_methods{best_idx}, best_auc);
end
fprintf(fid, '\n\n');

%% ========== 结束文件 ==========

fprintf(fid, '================================================================================\n');
fprintf(fid, '                              END OF REPORT                                     \n');
fprintf(fid, '================================================================================\n');
fprintf(fid, '\n');
fprintf(fid, 'Total conditions analyzed: %d\n', n_snr * n_rel);
fprintf(fid, 'Report generated: %s\n', datestr(now));

% 关闭文件
fclose(fid);

fprintf('\n');
fprintf('====================================================================\n');
fprintf('  结果报告生成完成!\n');
fprintf('  文件保存为: %s\n', output_filename);
fprintf('  文件大小: %.2f KB\n', dir(output_filename).bytes / 1024);
fprintf('====================================================================\n');
fprintf('\n');
fprintf('您现在可以上传此文件进行分析。\n');