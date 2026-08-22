% =======================================================================
% Stage 1: Data Preparation and Preprocessing (FIXED - With Spatial Registration)
% =======================================================================
% Function:
%   - Load raw functional connectivity (FC) and structural connectivity (SC) data
%   - Perform spatial registration: register the ROI atlas to the functional network atlas
%   - Reorganize ROIs according to the functional-network partition scheme
%   - Extract and verify the MNI-space coordinates of the ROIs
%   - Produce a standardized preprocessed data package for downstream analysis
%
% Outputs:
%   - processed_data.mat: standard file with all preprocessed data and metadata
%   - standard_registration_results.mat: detailed spatial registration results
%   - data quality report and visualization figures
%
% Revision date: 2024-12-06
% Main revisions:
%   - Integrated a complete spatial-registration module (ported from the original Preprocess script)
%   - Support automatic resampling of atlases in different spaces
%   - Provide detailed registration-quality verification and reporting
%   - Retained all original data-processing functionality
%
% Dependencies:
%   - SPM12 toolbox (for reading and resampling NIfTI files)

clear; close all; clc;

% =======================================================================
% SECTION 1: Configuration
% =======================================================================

fprintf('\n========================================\n');
fprintf('Stage 1: Data preparation and preprocessing\n');
fprintf('Version: full version with spatial registration\n');
fprintf('========================================\n\n');

config = struct();

% Data path configuration
% Resolved from the environment or from hbcm_local_paths.m; see hbcm_paths.m.
% The MPI-LEMON data is not redistributed with this repository.
config.data_root = hbcm_paths('HBCM_DATA_ROOT');
config.fc_dir = fullfile(config.data_root, 'fc');
config.sc_dir = fullfile(config.data_root, 'sc');
config.roi_info_file = fullfile(config.data_root, 'iPA_391.csv');

% Atlas file configuration (for spatial registration)
config.roi_atlas = fullfile(config.data_root, 'iPA_391.nii');
config.network_atlas = hbcm_paths('HBCM_YEO_ATLAS');

% Output configuration
config.output_dir = './processed_data_391roi_yeo17networks_standard';
config.output_filename = 'processed_data.mat';

% Subject selection configuration
% IMPORTANT: set to true to process the FULL cohort. When false, only the first
% max_subjects subjects are processed (a debug setting). The paper's analysis
% requires the full cohort, so this must be true for the reported run.
config.process_all_subjects = true;
config.max_subjects = 30;   % only used when process_all_subjects = false

% Data processing parameters
config.fc_fisher_z = true;
config.sc_normalize = true;
config.sc_normalize_method = 'max';
config.sc_log_transform = true;
config.sc_log_epsilon = 1e-10;
config.sc_zero_value = -20;

% Network partition configuration
% Leave empty to auto-detect from the functional network atlas
config.K = [];  % leave empty to auto-detect, or set manually e.g. 7 for Yeo 7 networks
config.min_rois_per_network = 5;

config.network_names = {};  % leave empty to auto-detect, or set the network-name array manually

% Data file naming patterns
config.fc_pattern = 'fc_sub-(\d+)\.csv';
config.sc_pattern = 'sub-(\d+)_SC\.csv';

% Spatial registration options
config.perform_registration = true;  % whether to perform spatial registration
config.use_existing_registration = false;  % whether to use existing registration results

% Create output directory
if ~exist(config.output_dir, 'dir')
    mkdir(config.output_dir);
end

% =======================================================================
% Automatically extract functional-network information (if not specified manually)
% =======================================================================

if isempty(config.K) || isempty(config.network_names)
    
    fprintf('\n========================================\n');
    fprintf('Auto-extracting functional-network information\n');
    fprintf('========================================\n\n');
    
    fprintf('No network configuration specified; starting auto-extraction...\n\n');
    
    % Step 1: load the functional network atlas
    fprintf('[Step 1/4] Loading the functional network atlas\n');
    fprintf('  Atlas file: %s\n', config.network_atlas);
    
    if ~exist(config.network_atlas, 'file')
        error('Functional network atlas file does not exist: %s', config.network_atlas);
    end
    
    network_hdr = spm_vol(config.network_atlas);
    network_data = spm_read_vols(network_hdr);
    fprintf('  [OK] Atlas loaded successfully\n');
    fprintf('    Dimensions: %d x %d x %d\n', size(network_data));
    
    % Step 2: extract network labels
    fprintf('\n[Step 2/4] Extracting network labels\n');
    
    unique_labels = unique(network_data(:));
    unique_labels = unique_labels(unique_labels > 0);  % exclude background (value 0)
    K_extracted = length(unique_labels);
    
    fprintf('  Number of networks detected: %d\n', K_extracted);
    fprintf('  Network label values: [');
    fprintf('%d ', unique_labels);
    fprintf(']\n');
    
    % Count the voxels in each network
    fprintf('\n  Per-network voxel counts:\n');
    for i = 1:K_extracted
        n_voxels = sum(network_data(:) == unique_labels(i));
        pct = 100 * n_voxels / sum(network_data(:) > 0);
        fprintf('    Network %d: %8d voxels (%.1f%%)\n', unique_labels(i), n_voxels, pct);
    end
    
    % Step 3: infer network names
    fprintf('\n[Step 3/4] Inferring network names\n');
    
    network_names_extracted = {};
    network_names_source = '';
    
    % Infer from the atlas file name (standard Yeo atlas)
    fprintf('  Attempting to infer from the atlas file name...\n');
    [~, atlas_basename, ~] = fileparts(config.network_atlas);
    fprintf('    Atlas file name: %s\n', atlas_basename);
    
    % Standard names for Yeo 17 networks (check 17 first, since "17networks" also contains "7")
    if contains(lower(atlas_basename), '17networks') || K_extracted == 17
        network_names_extracted = {
            'VisualA', 'VisualB', ...
            'SomatomotorA', 'SomatomotorB', ...
            'DorsalAttentionA', 'DorsalAttentionB', ...
            'VentralAttentionA', 'VentralAttentionB', ...
            'LimbicA', 'LimbicB', ...
            'FrontoparietalA', 'FrontoparietalB', 'FrontoparietalC', ...
            'DefaultA', 'DefaultB', 'DefaultC', ...
            'TemporalPole'
        };
        network_names_source = 'Standard Yeo 17-network naming';
    
    % Standard names for Yeo 7 networks
    elseif contains(lower(atlas_basename), '7networks') || K_extracted == 7
        network_names_extracted = {
            'Visual', 'Somatomotor', 'DorsalAttention', ...
            'VentralAttention', 'Limbic', 'Frontoparietal', 'Default'
        };
        network_names_source = 'Standard Yeo 7-network naming';
    
    % Use default generic naming
    else
        fprintf('  Using the default generic naming scheme...\n');
        network_names_extracted = cell(K_extracted, 1);
        for i = 1:K_extracted
            network_names_extracted{i} = sprintf('Network%d', i);
        end
        network_names_source = 'Default generic naming';
        fprintf('  [WARN] Warning: cannot infer specific network names; using generic naming\n');
    end
    
    fprintf('  [OK] Network names determined\n');
    fprintf('    Source: %s\n', network_names_source);
    fprintf('    Name list: ');
    fprintf('%s ', network_names_extracted{:});
    fprintf('\n');
    
    % Step 4: update configuration parameters
    fprintf('\n[Step 4/4] Updating configuration parameters\n');
    
    if isempty(config.K)
        config.K = K_extracted;
        fprintf('  Number of networks set to: %d\n', config.K);
    else
        if config.K ~= K_extracted
            warning('Manually specified network count (%d) does not match the count detected in the atlas (%d)!', ...
                config.K, K_extracted);
            fprintf('  Using the count detected from the atlas: %d\n', K_extracted);
            config.K = K_extracted;
        end
    end
    
    if isempty(config.network_names)
        config.network_names = network_names_extracted;
        fprintf('  Network names set\n');
    else
        if length(config.network_names) ~= config.K
            warning('Manually specified number of network names (%d) does not match K (%d)!', ...
                length(config.network_names), config.K);
            fprintf('  Using the auto-detected network names\n');
            config.network_names = network_names_extracted;
        end
    end
    
    fprintf('\n  [OK] Network information extraction complete\n');
    fprintf('    Final configuration: K = %d, number of network names = %d\n', config.K, length(config.network_names));
    
else
    % If configuration was specified manually, still verify consistency
    if length(config.network_names) ~= config.K
        fprintf('Warning: number of network names (%d) does not match K (%d); adjusting...\n', ...
            length(config.network_names), config.K);
        if length(config.network_names) < config.K
            for i = (length(config.network_names)+1):config.K
                config.network_names{i} = sprintf('Network%d', i);
            end
        else
            config.network_names = config.network_names(1:config.K);
        end
    end
end


% Display the final configuration summary
fprintf('\n========================================\n');
fprintf('Final configuration summary\n');
fprintf('========================================\n\n');

fprintf('Data configuration:\n');
fprintf('  Data root directory: %s\n', config.data_root);
fprintf('  ROI Atlas: %s\n', config.roi_atlas);
fprintf('  Network Atlas: %s\n', config.network_atlas);
fprintf('  Output directory: %s\n', config.output_dir);

fprintf('\nNetwork configuration:\n');
fprintf('  Number of networks (K): %d\n', config.K);
fprintf('  Network names: ');
fprintf('%s ', config.network_names{:});
fprintf('\n');
if exist('network_names_source', 'var')
    fprintf('  Name source: %s\n', network_names_source);
end
fprintf('  Minimum ROI threshold: %d ROIs/network\n', config.min_rois_per_network);

fprintf('\nProcessing configuration:\n');
if config.perform_registration
    fprintf('  Spatial registration: enabled\n');
else
    fprintf('  Spatial registration: disabled\n');
end
if config.process_all_subjects
    fprintf('  Processing mode: all subjects\n');
else
    fprintf('  Processing mode: first %d subjects\n', config.max_subjects);
end
fprintf('  SC normalization: %s method\n', config.sc_normalize_method);
fprintf('\n');

% =======================================================================
% SECTION 2: Scan and pair FC and SC files
% =======================================================================

fprintf('========================================\n');
fprintf('Scanning and pairing data files\n');
fprintf('========================================\n\n');

fc_files = dir(fullfile(config.fc_dir, 'fc_sub-*.csv'));
fprintf('Found %d FC files\n', length(fc_files));

if isempty(fc_files)
    error('No FC files found. Please check the path: %s', config.fc_dir);
end

fc_subject_ids = cell(length(fc_files), 1);
for i = 1:length(fc_files)
    filename = fc_files(i).name;
    tokens = regexp(filename, config.fc_pattern, 'tokens');
    if ~isempty(tokens)
        fc_subject_ids{i} = tokens{1}{1};
    else
        warning('Could not parse subject ID from file name: %s', filename);
        fc_subject_ids{i} = '';
    end
end

sc_files = dir(fullfile(config.sc_dir, 'sub-*_SC.csv'));
fprintf('Found %d SC files\n', length(sc_files));

if isempty(sc_files)
    error('No SC files found. Please check the path: %s', config.sc_dir);
end

sc_subject_ids = cell(length(sc_files), 1);
for i = 1:length(sc_files)
    filename = sc_files(i).name;
    tokens = regexp(filename, config.sc_pattern, 'tokens');
    if ~isempty(tokens)
        sc_subject_ids{i} = tokens{1}{1};
    else
        warning('Could not parse subject ID from file name: %s', filename);
        sc_subject_ids{i} = '';
    end
end

common_subject_ids = intersect(fc_subject_ids, sc_subject_ids);
n_paired = length(common_subject_ids);

fprintf('\nPairing results:\n');
fprintf('  FC subjects: %d\n', length(fc_files));
fprintf('  SC subjects: %d\n', length(sc_files));
fprintf('  Successfully paired: %d\n', n_paired);

if n_paired == 0
    error('No paired FC and SC data found');
end

if ~config.process_all_subjects && n_paired > config.max_subjects
    common_subject_ids = common_subject_ids(1:config.max_subjects);
    n_paired = config.max_subjects;
    fprintf('  Actually processed: %d (limited by configuration)\n', n_paired);
end

subject_ids = common_subject_ids;
n_subjects = length(subject_ids);

fprintf('\n');

% =======================================================================
% SECTION 3: Load ROI information and coordinates
% =======================================================================

fprintf('========================================\n');
fprintf('Loading ROI information and MNI coordinates\n');
fprintf('========================================\n\n');

if ~exist(config.roi_info_file, 'file')
    error('ROI information file not found: %s', config.roi_info_file);
end

roi_table = readtable(config.roi_info_file);
fprintf('Successfully read the ROI table, containing %d ROIs\n', height(roi_table));

% Extract MNI coordinates
if all(ismember({'X_MNI', 'Y_MNI', 'Z_MNI'}, roi_table.Properties.VariableNames))
    roi_coords_original = [roi_table.X_MNI, roi_table.Y_MNI, roi_table.Z_MNI];
    fprintf('Successfully extracted MNI coordinates\n');
elseif all(ismember({'X', 'Y', 'Z'}, roi_table.Properties.VariableNames))
    roi_coords_original = [roi_table.X, roi_table.Y, roi_table.Z];
    fprintf('Successfully extracted coordinates (using X, Y, Z columns)\n');
else
    error('Coordinate columns not found in the ROI table');
end

n_rois_original = size(roi_coords_original, 1);
fprintf('Original total number of ROIs: %d\n', n_rois_original);

% Extract ROI volumes
if ismember('Volume', roi_table.Properties.VariableNames)
    roi_volumes_original = roi_table.Volume;
    fprintf('Successfully extracted ROI volume information\n');
else
    fprintf('Volume column not found; using unit volume\n');
    roi_volumes_original = ones(n_rois_original, 1);
end

fprintf('\n');

% =======================================================================
% SECTION 4: Spatial registration module - register ROIs to functional networks
% =======================================================================

fprintf('========================================\n');
fprintf('Spatial registration: ROI Atlas -> Functional Network Atlas\n');
fprintf('========================================\n\n');

registration_results = struct();

if config.perform_registration
    
    % Step 1: check that the atlas files exist
    fprintf('[Step 1/5] Checking atlas files\n');
    
    if ~exist(config.roi_atlas, 'file')
        error('ROI atlas file not found: %s', config.roi_atlas);
    end
    if ~exist(config.network_atlas, 'file')
        error('Network atlas file not found: %s', config.network_atlas);
    end
    
    % Check for the SPM toolbox
    if ~exist('spm_vol', 'file')
        error(['The SPM12 toolbox is required to read NIfTI files.\n', ...
               'Please download it from https://www.fil.ion.ucl.ac.uk/spm/software/spm12/ and add it to the MATLAB path']);
    end
    
    fprintf('  [OK] Atlas file check passed\n');
    fprintf('  [OK] SPM12 toolbox available\n\n');
    
    % Step 2: load atlas data
    fprintf('[Step 2/5] Loading atlas files\n');
    
    fprintf('  Loading ROI atlas...\n');
    V_roi = spm_vol(config.roi_atlas);
    roi_atlas_data = spm_read_vols(V_roi);
    roi_affine = V_roi.mat;
    roi_dim = V_roi.dim;
    fprintf('    ROI Atlas dimensions: %d x %d x %d\n', roi_dim(1), roi_dim(2), roi_dim(3));
    fprintf('    Voxel size: %.2f x %.2f x %.2f mm\n', ...
        sqrt(sum(roi_affine(1:3,1).^2)), ...
        sqrt(sum(roi_affine(1:3,2).^2)), ...
        sqrt(sum(roi_affine(1:3,3).^2)));
    
    fprintf('  Loading Network atlas...\n');
    V_network = spm_vol(config.network_atlas);
    network_atlas_data = spm_read_vols(V_network);
    network_affine = V_network.mat;
    network_dim = V_network.dim;
    fprintf('    Network Atlas dimensions: %d x %d x %d\n', network_dim(1), network_dim(2), network_dim(3));
    fprintf('    Voxel size: %.2f x %.2f x %.2f mm\n', ...
        sqrt(sum(network_affine(1:3,1).^2)), ...
        sqrt(sum(network_affine(1:3,2).^2)), ...
        sqrt(sum(network_affine(1:3,3).^2)));
    
    % Step 3: check spatial consistency
    fprintf('\n[Step 3/5] Checking spatial consistency\n');
    
    dims_match = isequal(roi_dim, network_dim);
    fprintf('  Dimensions match: %s\n', mat2str(dims_match));
    
    affine_diff = max(abs(roi_affine(:) - network_affine(:)));
    fprintf('  Max affine-matrix difference: %.6f\n', affine_diff);
    
    % Check network labels
    unique_networks = unique(network_atlas_data(:));
    unique_networks = unique_networks(unique_networks > 0);
    n_networks_in_atlas = length(unique_networks);
    fprintf('  Network atlas contains %d networks\n', n_networks_in_atlas);
    fprintf('  Network labels: [%s]\n', sprintf('%d ', unique_networks'));
    
    % Check ROI labels
    unique_rois = unique(roi_atlas_data(:));
    unique_rois = unique_rois(unique_rois > 0);
    n_rois_in_atlas = length(unique_rois);
    fprintf('  ROI atlas contains %d regions\n', n_rois_in_atlas);
    
    % Step 4: handle spatial mismatch (using pure-MATLAB resampling)
    fprintf('\n[Step 4/5] Handling spatial mismatch\n');
    
    if ~dims_match || affine_diff > 0.01
        fprintf('  Spatial mismatch detected; performing resampling...\n');
        fprintf('  Using pure-MATLAB nearest-neighbor resampling (avoids MEX dependency)\n');
        
        % Pure-MATLAB implementation: resample via coordinate mapping
        fprintf('  Creating coordinate mapping...\n');
        
        % Get the grid coordinates of the target space (ROI atlas)
        [X_roi, Y_roi, Z_roi] = ndgrid(1:roi_dim(1), 1:roi_dim(2), 1:roi_dim(3));
        
        % Convert ROI-space voxel coordinates to MNI coordinates
        roi_coords_grid = [X_roi(:), Y_roi(:), Z_roi(:), ones(numel(X_roi), 1)]';
        mni_coords = roi_affine * roi_coords_grid;
        
        % Convert MNI coordinates back to Network-atlas voxel coordinates
        network_affine_inv = inv(network_affine);
        network_voxel_coords = network_affine_inv * mni_coords;
        
        % Round to the nearest integer voxel (nearest-neighbor interpolation)
        network_voxel_coords = round(network_voxel_coords(1:3, :));
        
        % Create the resampled data
        network_atlas_resampled = zeros(roi_dim);
        
        fprintf('  Performing resampling (%d voxels total)...\n', numel(X_roi));
        valid_count = 0;
        
        for idx = 1:size(network_voxel_coords, 2)
            % Get target coordinates
            target_x = X_roi(idx);
            target_y = Y_roi(idx);
            target_z = Z_roi(idx);
            
            % Get source coordinates
            src_x = network_voxel_coords(1, idx);
            src_y = network_voxel_coords(2, idx);
            src_z = network_voxel_coords(3, idx);
            
            % Check whether the source coordinates are within valid range
            if src_x >= 1 && src_x <= network_dim(1) && ...
               src_y >= 1 && src_y <= network_dim(2) && ...
               src_z >= 1 && src_z <= network_dim(3)
                
                % Copy the value from the source atlas (nearest neighbor)
                network_atlas_resampled(target_x, target_y, target_z) = ...
                    network_atlas_data(src_x, src_y, src_z);
                valid_count = valid_count + 1;
            end
        end
        
        % Update the network atlas data
        network_atlas_data = network_atlas_resampled;
        
        fprintf('  [OK] Resampling complete\n');
        fprintf('    Valid mapped voxels: %d / %d (%.1f%%)\n', ...
            valid_count, numel(X_roi), 100*valid_count/numel(X_roi));
        fprintf('    Dimensions after resampling: %d x %d x %d\n', size(network_atlas_data));
        
    else
        fprintf('  Space already aligned; no resampling needed\n');
    end
    
    % Step 5: perform spatial-overlap registration analysis
    fprintf('\n[Step 5/5] Performing spatial-overlap registration analysis\n');
    fprintf('  Registration method: Maximum Overlap Principle\n');
    fprintf('  This is the standard registration method in neuroimaging\n\n');
    
    % Initialize the results matrix
    overlap_matrix = zeros(n_rois_in_atlas, config.K);
    network_assignment_atlas = zeros(n_rois_in_atlas, 1);
    overlap_percentage = zeros(n_rois_in_atlas, config.K);
    total_voxels = zeros(n_rois_in_atlas, 1);
    
    fprintf('  Registration progress: ');
    progress_step = max(1, floor(n_rois_in_atlas / 20));
    
    for roi_idx = 1:n_rois_in_atlas
        if mod(roi_idx, progress_step) == 0
            fprintf('%d ', roi_idx);
        end
        
        roi_label = unique_rois(roi_idx);
        
        % Get all voxels of this ROI (key: use the full volume, not a single point)
        roi_mask = (roi_atlas_data == roi_label);
        n_voxels = sum(roi_mask(:));
        total_voxels(roi_idx) = n_voxels;
        
        % Extract the labels of these voxels in the network atlas
        network_labels_in_roi = network_atlas_data(roi_mask);
        
        % Count occurrences of each network label (volume-overlap analysis)
        for net = 1:config.K
            overlap_matrix(roi_idx, net) = sum(network_labels_in_roi == net);
        end
        
        % Compute overlap percentages
        if n_voxels > 0
            overlap_percentage(roi_idx, :) = overlap_matrix(roi_idx, :) / n_voxels * 100;
        end
        
        % Assign the network by the maximum-overlap principle
        [max_overlap, assigned_net] = max(overlap_matrix(roi_idx, :));
        
        if max_overlap > 0
            network_assignment_atlas(roi_idx) = assigned_net;
        else
            network_assignment_atlas(roi_idx) = 0;  % unassigned
        end
    end
    
    fprintf('done\n');
    
    % Registration result statistics
    fprintf('\nRegistration result statistics:\n');
    
    n_assigned = sum(network_assignment_atlas > 0);
    n_unassigned = sum(network_assignment_atlas == 0);
    
    fprintf('  Successfully assigned: %d regions (%.1f%%)\n', n_assigned, ...
        100*n_assigned/n_rois_in_atlas);
    fprintf('  Could not assign: %d regions (%.1f%%)\n', n_unassigned, ...
        100*n_unassigned/n_rois_in_atlas);
    
    if n_unassigned > 0
        fprintf('  Unassigned region labels: [%s]\n', ...
            sprintf('%d ', unique_rois(network_assignment_atlas == 0)));
    end
    
    fprintf('\nNumber of regions in each functional network:\n');
    fprintf('  %-25s %10s %10s %15s\n', 'Network', '#Regions', 'Percent', 'MeanOverlap');
    fprintf('  %s\n', repmat('-', 1, 65));
    
    for net = 1:config.K
        assigned_to_net = (network_assignment_atlas == net);
        n_rois_in_net = sum(assigned_to_net);
        if n_rois_in_net > 0
            avg_overlap = mean(max(overlap_percentage(assigned_to_net, :), [], 2));
        else
            avg_overlap = 0;
        end
        fprintf('  %-25s %10d %9.1f%% %14.1f%%\n', ...
            config.network_names{net}, n_rois_in_net, ...
            100*n_rois_in_net/n_rois_in_atlas, avg_overlap);
    end
    fprintf('\n');
    
    % Save registration results
    registration_results.network_assignment = network_assignment_atlas;
    registration_results.overlap_matrix = overlap_matrix;
    registration_results.overlap_percentage = overlap_percentage;
    registration_results.total_voxels = total_voxels;
    registration_results.network_names = config.network_names;
    registration_results.n_rois = n_rois_in_atlas;
    registration_results.n_assigned = n_assigned;
    registration_results.n_unassigned = n_unassigned;
    registration_results.roi_labels = unique_rois;
    registration_results.method = 'Maximum Overlap Principle (Standard Neuroimaging Method)';
    registration_results.date = datestr(now);
    
    save(fullfile(config.output_dir, 'standard_registration_results.mat'), 'registration_results');
    fprintf('[OK] Registration results saved: standard_registration_results.mat\n\n');
    
    % Assign a network to each ROI in the CSV file
    network_assignment_original = zeros(n_rois_original, 1);
    for i = 1:n_rois_original
        atlas_idx = find(unique_rois == i, 1);
        if ~isempty(atlas_idx)
            network_assignment_original(i) = network_assignment_atlas(atlas_idx);
        else
            network_assignment_original(i) = 0;
        end
    end
    
    fprintf('Network assignment statistics for the original ROIs:\n');
    for k = 1:config.K
        n_in_net = sum(network_assignment_original == k);
        fprintf('  Network %d (%s): %d ROIs\n', k, config.network_names{k}, n_in_net);
    end
    fprintf('  Unassigned: %d ROIs\n\n', sum(network_assignment_original == 0));
    
elseif config.use_existing_registration
    
    fprintf('Loading existing registration results...\n');
    reg_file = fullfile(config.output_dir, 'standard_registration_results.mat');
    if ~exist(reg_file, 'file')
        error('Existing registration results file not found: %s', reg_file);
    end
    load(reg_file);
    fprintf('[OK] Registration results loaded\n\n');
    
    % Extract network assignment
    network_assignment_original = zeros(n_rois_original, 1);
    for i = 1:n_rois_original
        atlas_idx = find(registration_results.roi_labels == i, 1);
        if ~isempty(atlas_idx)
            network_assignment_original(i) = registration_results.network_assignment(atlas_idx);
        end
    end
    
else
    error(['Spatial registration is not enabled and no existing registration results were provided.\n', ...
           'Please set config.perform_registration = true or config.use_existing_registration = true']);
end

% =======================================================================
% SECTION 5: Network filtering and ROI selection
% =======================================================================

fprintf('========================================\n');
fprintf('Applying network filtering\n');
fprintf('========================================\n\n');

% Check the number of ROIs in each network
network_counts = zeros(config.K, 1);
for k = 1:config.K
    network_counts(k) = sum(network_assignment_original == k);
end

fprintf('Before network filtering:\n');
for k = 1:config.K
    fprintf('  Network %d (%s): %d ROIs\n', k, config.network_names{k}, network_counts(k));
end
fprintf('\n');

% Filter out networks with too few ROIs
networks_to_keep = (network_counts >= config.min_rois_per_network);
K_filtered = sum(networks_to_keep);

fprintf('Applying minimum ROI threshold: %d\n', config.min_rois_per_network);
fprintf('Retained %d networks (of %d)\n\n', K_filtered, config.K);

% Create the network mapping
network_mapping = zeros(config.K, 1);
new_network_id = 1;
for k = 1:config.K
    if networks_to_keep(k)
        network_mapping(k) = new_network_id;
        new_network_id = new_network_id + 1;
    end
end

% Filter network names
network_names_filtered = config.network_names(networks_to_keep);

% Select the ROIs to keep
rois_to_keep = ismember(network_assignment_original, find(networks_to_keep)) & ...
               (network_assignment_original > 0);

fprintf('ROI filtering results:\n');
fprintf('  Original ROI count: %d\n', n_rois_original);
fprintf('  Retained ROI count: %d\n', sum(rois_to_keep));
fprintf('  Filtered out: %d\n\n', sum(~rois_to_keep));

% =======================================================================
% SECTION 6: Load FC and SC data
% =======================================================================

fprintf('========================================\n');
fprintf('Loading FC and SC data\n');
fprintf('========================================\n\n');

fprintf('Loading the first subject to determine the number of ROIs...\n');

first_fc_file = '';
for i = 1:length(fc_files)
    if strcmp(fc_subject_ids{i}, subject_ids{1})
        first_fc_file = fullfile(config.fc_dir, fc_files(i).name);
        break;
    end
end

fc_temp = readmatrix(first_fc_file);
n_rois_check = size(fc_temp, 1);

if n_rois_check ~= n_rois_original
    error('The number of ROIs in the FC data (%d) does not match the ROI information file (%d)', ...
        n_rois_check, n_rois_original);
end

fprintf('[OK] ROI count verified: %d\n\n', n_rois_check);

% Initialize the data matrices
fc_data = zeros(n_subjects, n_rois_original, n_rois_original);
sc_data = zeros(n_subjects, n_rois_original, n_rois_original);

fprintf('Loading data for %d subjects:\n', n_subjects);

for s = 1:n_subjects
    if mod(s, 10) == 0 || s == n_subjects
        fprintf('  Progress: %d/%d\n', s, n_subjects);
    end
    
    subj_id = subject_ids{s};
    
    % Find the FC file
    fc_file = '';
    for i = 1:length(fc_files)
        if strcmp(fc_subject_ids{i}, subj_id)
            fc_file = fullfile(config.fc_dir, fc_files(i).name);
            break;
        end
    end
    
    % Find the SC file
    sc_file = '';
    for i = 1:length(sc_files)
        if strcmp(sc_subject_ids{i}, subj_id)
            sc_file = fullfile(config.sc_dir, sc_files(i).name);
            break;
        end
    end
    
    % Load the data
    fc_data(s, :, :) = readmatrix(fc_file);
    sc_data(s, :, :) = readmatrix(sc_file);
end

fprintf('[OK] Data loading complete\n\n');

% =======================================================================
% SECTION 7: Reorder ROIs (grouped by network)
% =======================================================================

fprintf('========================================\n');
fprintf('Reordering ROIs by functional network\n');
fprintf('========================================\n\n');

% Create the remapped network assignment
network_assignment_filtered = zeros(sum(rois_to_keep), 1);
temp_assignment = network_assignment_original(rois_to_keep);
for i = 1:length(temp_assignment)
    network_assignment_filtered(i) = network_mapping(temp_assignment(i));
end

% Sort by network
[network_assignment_sorted, sort_idx] = sort(network_assignment_filtered);

roi_order = find(rois_to_keep);
roi_order = roi_order(sort_idx);

n_rois_filtered = length(roi_order);

fprintf('Reordering results:\n');
fprintf('  Retained ROI count: %d\n', n_rois_filtered);
fprintf('  Number of networks: %d\n\n', K_filtered);

% Apply the reordering
fc_raw_reordered = fc_data(:, roi_order, roi_order);
sc_raw_reordered = sc_data(:, roi_order, roi_order);
roi_coords = roi_coords_original(roi_order, :);
network_assignment_reordered = network_assignment_sorted;

fprintf('ROI count per network:\n');
for k = 1:K_filtered
    n_rois_in_net = sum(network_assignment_reordered == k);
    fprintf('  %d. %-20s: %3d ROIs\n', k, network_names_filtered{k}, n_rois_in_net);
end
fprintf('\n');

% =======================================================================
% SECTION 8: Data transformation and standardization
% =======================================================================

fprintf('========================================\n');
fprintf('Data transformation and standardization\n');
fprintf('========================================\n\n');

% FC: Fisher Z transform
fprintf('FC data processing:\n');
if config.fc_fisher_z
    z_data = atanh(fc_raw_reordered);
    z_data(isinf(z_data)) = sign(z_data(isinf(z_data))) * 10;
    fprintf('  [OK] Fisher Z transform complete\n');
else
    z_data = fc_raw_reordered;
    fprintf('  Fisher Z transform not applied\n');
end

fc_values = fc_raw_reordered(:);
fc_values = fc_values(~isnan(fc_values) & ~isinf(fc_values));
fprintf('  FC value range: [%.3f, %.3f]\n', min(fc_values), max(fc_values));
fprintf('  Z value range: [%.3f, %.3f]\n\n', min(z_data(:)), max(z_data(:)));

% SC: normalization and log transform
fprintf('SC data processing:\n');

x_data = sc_raw_reordered;

% Normalization
if config.sc_normalize
    for s = 1:n_subjects
        sc_mat = squeeze(sc_raw_reordered(s, :, :));
        
        if strcmp(config.sc_normalize_method, 'max')
            max_val = max(sc_mat(:));
            if max_val > 0
                sc_mat = sc_mat / max_val;
            end
        elseif strcmp(config.sc_normalize_method, 'sum')
            sum_val = sum(sc_mat(:));
            if sum_val > 0
                sc_mat = sc_mat / sum_val;
            end
        end
        
        x_data(s, :, :) = sc_mat;
    end
    fprintf('  [OK] SC normalization complete (method: %s)\n', config.sc_normalize_method);
end

% Log transform
if config.sc_log_transform
    x_data_log = log(x_data + config.sc_log_epsilon);
    zero_mask = (x_data < config.sc_log_epsilon);
    x_data_log(zero_mask) = config.sc_zero_value;
    x_data = x_data_log;
    fprintf('  [OK] Log transform complete\n');
end

fprintf('  SC range after transform: [%.3f, %.3f]\n', min(x_data(:)), max(x_data(:)));
fprintf('  Nonzero connection rate: %.1f%%\n\n', ...
    100 * sum(x_data(:) > config.sc_zero_value) / numel(x_data));

% =======================================================================
% SECTION 9: Data quality visualization
% =======================================================================

fprintf('========================================\n');
fprintf('Generating data quality visualizations\n');
fprintf('========================================\n\n');

% Figure 1: data quality overview
fig1 = figure('Position', [100, 100, 1400, 900], 'Visible', 'off');

subplot(2, 3, 1);
fc_values_plot = fc_raw_reordered(:);
fc_values_plot = fc_values_plot(~isnan(fc_values_plot));
histogram(fc_values_plot, 50);
title('FC raw value distribution');
xlabel('Correlation coefficient');
ylabel('Frequency');
grid on;

subplot(2, 3, 2);
z_values = z_data(:);
z_values = z_values(~isinf(z_values) & ~isnan(z_values));
histogram(z_values, 50);
title('Distribution after Fisher Z transform');
xlabel('Z value');
ylabel('Frequency');
grid on;

subplot(2, 3, 3);
sc_density = zeros(n_subjects, 1);
for s = 1:n_subjects
    sc_mat = squeeze(sc_raw_reordered(s, :, :));
    sc_density(s) = 100 * sum(sc_mat(:) > 0) / numel(sc_mat);
end
bar(sc_density);
title('SC connection density (per subject)');
xlabel('Subject index');
ylabel('Connection density (%)');
grid on;

subplot(2, 3, 4);
sc_nonzero = sc_raw_reordered(sc_raw_reordered > 0);
histogram(sc_nonzero, 50);
title('SC nonzero value distribution');
xlabel('Connection strength');
ylabel('Frequency');
grid on;

subplot(2, 3, 5);
x_values = x_data(:);
x_values = x_values(x_values > config.sc_zero_value);
histogram(x_values, 50);
title('SC distribution after log transform');
xlabel('log(strength)');
ylabel('Frequency');
grid on;

subplot(2, 3, 6);
network_sizes = zeros(K_filtered, 1);
for k = 1:K_filtered
    network_sizes(k) = sum(network_assignment_reordered == k);
end
bar(network_sizes);
title('ROI count per network');
xlabel('Network index');
ylabel('ROI count');
set(gca, 'XTickLabel', network_names_filtered);
xtickangle(45);
grid on;

output_file1 = fullfile(config.output_dir, 'data_quality_summary.png');
print(fig1, output_file1, '-dpng', '-r300');
close(fig1);

fprintf('[OK] Data quality figure saved\n');

% Figure 2: example connectivity matrices
fig2 = figure('Position', [100, 100, 1200, 500], 'Visible', 'off');

subplot(1, 2, 1);
example_fc = squeeze(fc_raw_reordered(1, :, :));
imagesc(example_fc);
colorbar;
title('Example FC matrix (subject 1)');
xlabel('ROI');
ylabel('ROI');
axis square;
hold on;

cumsum_rois = [0; cumsum(network_sizes)];
for i = 1:length(cumsum_rois)-1
    plot([cumsum_rois(i)+0.5, cumsum_rois(i)+0.5], ...
        [0.5, n_rois_filtered+0.5], 'r-', 'LineWidth', 1.5);
    plot([0.5, n_rois_filtered+0.5], ...
        [cumsum_rois(i)+0.5, cumsum_rois(i)+0.5], 'r-', 'LineWidth', 1.5);
end

subplot(1, 2, 2);
example_sc = squeeze(sc_raw_reordered(1, :, :));
imagesc(log(example_sc + config.sc_log_epsilon));
colorbar;
title('Example SC matrix (subject 1, log scale)');
xlabel('ROI');
ylabel('ROI');
axis square;
hold on;

for i = 1:length(cumsum_rois)-1
    plot([cumsum_rois(i)+0.5, cumsum_rois(i)+0.5], ...
        [0.5, n_rois_filtered+0.5], 'r-', 'LineWidth', 1.5);
    plot([0.5, n_rois_filtered+0.5], ...
        [cumsum_rois(i)+0.5, cumsum_rois(i)+0.5], 'r-', 'LineWidth', 1.5);
end

output_file2 = fullfile(config.output_dir, 'connectivity_matrices.png');
print(fig2, output_file2, '-dpng', '-r300');
close(fig2);

fprintf('[OK] Connectivity matrix figure saved\n\n');

% =======================================================================
% SECTION 10: Save preprocessed data
% =======================================================================

fprintf('========================================\n');
fprintf('Saving preprocessed data\n');
fprintf('========================================\n\n');

save_file = fullfile(config.output_dir, config.output_filename);

fprintf('Saving data to: %s\n', save_file);

try
    save(save_file, ...
        'z_data', 'x_data', ...
        'fc_raw_reordered', 'sc_raw_reordered', ...
        'network_assignment_reordered', ...
        'roi_coords', ...
        'subject_ids', ...
        'network_names_filtered', ...
        'roi_order', ...
        'network_mapping', ...
        'config', ...
        '-v7.3');
    fprintf('[OK] Data saved successfully\n');
catch ME
    warning('Saving in v7.3 format failed; trying the standard format...');
    save(save_file, ...
        'z_data', 'x_data', ...
        'fc_raw_reordered', 'sc_raw_reordered', ...
        'network_assignment_reordered', ...
        'roi_coords', ...
        'subject_ids', ...
        'network_names_filtered', ...
        'roi_order', ...
        'network_mapping', ...
        'config');
    fprintf('[OK] Data saved successfully (standard format)\n');
end

file_info = dir(save_file);
file_size_mb = file_info.bytes / (1024^2);
fprintf('File size: %.1f MB\n\n', file_size_mb);

% =======================================================================
% SECTION 11: Generate quality report
% =======================================================================

fprintf('========================================\n');
fprintf('Generating data quality report\n');
fprintf('========================================\n\n');

report_file = fullfile(config.output_dir, 'data_quality_report.txt');
fid = fopen(report_file, 'w');

fprintf(fid, '=======================================================================\n');
fprintf(fid, 'Data Preprocessing Quality Report (With Spatial Registration)\n');
fprintf(fid, '=======================================================================\n\n');

fprintf(fid, 'Processing date: %s\n\n', datestr(now));

fprintf(fid, '--- Spatial registration information ---\n');
if config.perform_registration
    fprintf(fid, 'Registration method: Maximum Overlap Principle\n');
    fprintf(fid, 'Registration success rate: %.1f%%\n', ...
        100 * registration_results.n_assigned / registration_results.n_rois);
    fprintf(fid, 'ROI Atlas: %s\n', config.roi_atlas);
    fprintf(fid, 'Network Atlas: %s\n', config.network_atlas);
elseif config.use_existing_registration
    fprintf(fid, 'Using existing registration results\n');
else
    fprintf(fid, 'Spatial registration not performed\n');
end
fprintf(fid, '\n');

fprintf(fid, '--- Dataset information ---\n');
fprintf(fid, 'Original ROI count: %d\n', n_rois_original);
fprintf(fid, 'Retained ROI count: %d\n', n_rois_filtered);
fprintf(fid, 'Number of subjects: %d\n', n_subjects);
fprintf(fid, 'Original network count: %d\n', config.K);
fprintf(fid, 'Retained network count: %d\n', K_filtered);
fprintf(fid, '\n');

fprintf(fid, 'ROI count per network:\n');
for k = 1:K_filtered
    n_rois_in_net = sum(network_assignment_reordered == k);
    fprintf(fid, '  %s: %d ROIs (%.1f%%)\n', network_names_filtered{k}, ...
        n_rois_in_net, 100*n_rois_in_net/n_rois_filtered);
end
fprintf(fid, '\n');

fprintf(fid, '--- FC data statistics ---\n');
fprintf(fid, 'FC value range: [%.3f, %.3f]\n', min(fc_values), max(fc_values));
fprintf(fid, 'FC mean: %.3f\n', mean(fc_values));
fprintf(fid, 'FC standard deviation: %.3f\n', std(fc_values));
if config.fc_fisher_z
    fprintf(fid, 'Fisher Z transform: yes\n');
else
    fprintf(fid, 'Fisher Z transform: no\n');
end
fprintf(fid, '\n');

fprintf(fid, '--- SC data statistics ---\n');
fprintf(fid, 'SC mean density: %.2f%%\n', mean(sc_density));
fprintf(fid, 'SC density range: [%.2f%%, %.2f%%]\n', min(sc_density), max(sc_density));
fprintf(fid, 'SC normalization method: %s\n', config.sc_normalize_method);
if config.sc_log_transform
    fprintf(fid, 'SC log transform: yes\n');
else
    fprintf(fid, 'SC log transform: no\n');
end
fprintf(fid, '\n');

fprintf(fid, '--- Output files ---\n');
fprintf(fid, 'Preprocessed data: %s (%.1f MB)\n', save_file, file_size_mb);
fprintf(fid, 'Registration results: standard_registration_results.mat\n');
fprintf(fid, 'Visualization figures: 2 PNG files\n');
fprintf(fid, '\n');

fprintf(fid, '=======================================================================\n');

fclose(fid);

fprintf('[OK] Quality report saved: %s\n\n', report_file);

% =======================================================================
% SECTION 12: Completion summary
% =======================================================================

fprintf('========================================\n');
fprintf('Stage 1 preprocessing complete\n');
fprintf('========================================\n\n');

fprintf('Processing summary:\n');
fprintf('  Original ROI count: %d\n', n_rois_original);
fprintf('  Retained ROI count: %d\n', n_rois_filtered);
fprintf('  Number of subjects: %d\n', n_subjects);
fprintf('  Retained network count: %d\n', K_filtered);

if config.perform_registration
    fprintf('  Registration success rate: %.1f%%\n', ...
        100 * registration_results.n_assigned / registration_results.n_rois);
end

fprintf('\nOutput files:\n');
fprintf('  Preprocessed data: %s\n', save_file);
fprintf('  Registration results: standard_registration_results.mat\n');
fprintf('  Quality report: %s\n', report_file);
fprintf('  Visualization figures: 2 PNG files\n\n');

fprintf('Important notes:\n');
fprintf('  [OK] Spatial registration performed (based on the maximum-overlap principle)\n');
fprintf('  [OK] ROIs reordered by functional network\n');
fprintf('  [OK] Data transformed with Fisher Z and log transforms\n');
fprintf('  [OK] All data saved in standard format\n\n');

fprintf('Next step:\n');
fprintf('  Run Stage2_Bayesian_Estimation.m for MCMC model estimation\n\n');

fprintf('========================================\n');