% run_coupling_strength_figure.m
%
% SUPERSEDED. Figure 4 of the manuscript is produced by
% plot_figure4_coupling.py, which is scripted, needs no MATLAB toolbox and no
% third-party viewer, and reads coordinates straight from
% roi_data_complete.csv. See RUN_ORDER.md section 5.
%
% This file is retained for provenance only. It requires BrainNet Viewer and
% involves a manual GUI step. Do not use it to regenerate a published figure.
%
% Draws the coupling-strength node figure in BrainNet Viewer with:
%   Node -> Size  : Equal, 2.5
%   Node -> Color : Colormap, Jet
% All other settings stay at BrainNet Viewer defaults.
% The nodal colorbar is deleted before the image is written, so it cannot
% overlap the brain in the saved JPG.

clear; clc;

%% ---- paths -------------------------------------------------------------
% The .node file lives beside this script, so locate it relative to the
% script rather than by absolute path.
thisDir  = fileparts(mfilename('fullpath'));
nodeFile = fullfile(thisDir, 'coupling_strength.node');

% BrainNet Viewer is a third-party toolbox and is not shipped here. Its
% location is resolved by hbcm_paths from HBCM_BRAINNET.
brainNetDir = hbcm_paths('HBCM_BRAINNET');
surfFile    = fullfile(brainNetDir, 'Data', 'SurfTemplate', 'BrainMesh_ICBM152.nv');

% Output image: written next to the .node file
outFile  = fullfile(fileparts(nodeFile), 'coupling_strength.jpg');

%% ---- checks ------------------------------------------------------------
assert(exist(nodeFile,'file')==2, 'Node file not found:\n%s', nodeFile);
assert(exist(surfFile,'file')==2, 'Surface file not found:\n%s', surfFile);
if isempty(which('BrainNet.m'))
    addpath(genpath(brainNetDir));
end

%% ---- 1. first pass: draw with pure defaults (populates global EC) ------
H = BrainNet_MapCfg(surfFile, nodeFile);

global EC

%% ---- 2. change ONLY the two node settings ------------------------------
% Node size: Equal, 2.5
EC.nod.size       = 1;      % 1 = Equal (fixed), 2 = Value (column 5)
EC.nod.size_size  = 2.5;    % the "Equal" value
EC.nod.size_ratio = 1;      % Scale, default

% Node color: Colormap, Jet
EC.nod.color          = 2;        % 1 = Same, 2 = Colormap, 3 = Threshold, 4 = Modular
EC.nod.color_map      = 1;        % 1 = Jet
EC.nod.CM             = jet(64);  % the 64-level table BrainNet renders with
EC.nod.color_map_type = 1;        % 1 = Auto range (min/max of column 4)
% For a fixed range across figures, use instead:
%   EC.nod.color_map_type = 2;
%   EC.nod.color_map_low  = 0;
%   EC.nod.color_map_high = 1;

%% ---- 3. redraw with the updated options --------------------------------
set(H,'HandleVisibility','on');
BrainNet('NV_m_nm_Callback',H);
drawnow;

%% ---- 4. delete the colorbar --------------------------------------------
delete(findall(H,'Type','ColorBar'));   % MATLAB colorbar objects
delete(findall(H,'Tag','Colorbar'));    % legacy / tagged colorbars

% Fallback: BrainNet may draw the bar as a plain tall-and-narrow axes
ax = findall(H,'Type','axes');
for k = 1:numel(ax)
    p = get(ax(k),'Position');
    if p(3) < 0.06 && p(4) > 0.10
        delete(ax(k));
    end
end
drawnow;

%% ---- 5. save the image ourselves ---------------------------------------
set(H,'PaperPositionMode','manual');
set(H,'PaperUnits','inch');
set(H,'PaperPosition',[1 1 EC.img.width/EC.img.dpi EC.img.height/EC.img.dpi]);
print(H, outFile, '-djpeg', ['-r' num2str(EC.img.dpi)]);

fprintf('Saved: %s\n', outFile);
