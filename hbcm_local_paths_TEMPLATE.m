function cfg = hbcm_local_paths()
%HBCM_LOCAL_PATHS  Machine-specific paths to inputs not shipped with this repo.
%
%   SETUP
%     1. Copy this file to  hbcm_local_paths.m  in the same directory.
%     2. Edit the paths below to match your system.
%     3. Keep the copy out of version control. .gitignore already excludes
%        hbcm_local_paths.m, so nothing further is needed.
%
%   Do not edit this template with real paths -- the template IS committed.

    cfg = struct();

    % MPI-LEMON BHA2 iPA_391 directory.
    % Must contain: fc/  sc/  ts/  iPA_391.csv  iPA_391.nii
    % Download: https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html
    cfg.HBCM_DATA_ROOT = '/path/to/Brain Hierarchical Atlas 2 (BHA2 ROI183)/iPA_391';

    % Yeo 2011 17-network MNI152 atlas, a single NIfTI file.
    cfg.HBCM_YEO_ATLAS = '/path/to/Yeo2011_17Networks_MNI152_FreeSurferConformed1mm.nii';

    % BrainNet Viewer installation directory.
    % Optional: needed only by run_coupling_strength_figure.m, which is the
    % superseded manual route. Figure 4 as published comes from
    % plot_figure4_coupling.py, which requires none of this.
    cfg.HBCM_BRAINNET = '/path/to/BrainNetViewer_20191031';
end
