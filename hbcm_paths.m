function p = hbcm_paths(name)
%HBCM_PATHS  Resolve a path to an external input not shipped with this repository.
%
%   p = HBCM_PATHS('HBCM_DATA_ROOT') returns the location of the MPI-LEMON
%   BHA2 iPA_391 directory.
%
%   Resolution order:
%     1. The environment variable of the same name, if set.
%     2. hbcm_local_paths.m, if present on the MATLAB path.
%     3. Error, naming the variable and what it should point to.
%
%   Two mechanisms rather than one because environment variables are not
%   inherited by MATLAB when it is launched from the macOS Dock or from
%   Finder, only when launched from a shell. hbcm_local_paths.m works in both
%   cases. Copy hbcm_local_paths_TEMPLATE.m to hbcm_local_paths.m and edit it;
%   the copy is listed in .gitignore and will not be committed.
%
%   Recognised names:
%     HBCM_DATA_ROOT  MPI-LEMON BHA2 iPA_391 directory, containing fc/, sc/,
%                     ts/, iPA_391.csv and iPA_391.nii.
%                     https://fcon_1000.projects.nitrc.org/indi/retro/MPI_LEMON.html
%     HBCM_YEO_ATLAS  Yeo 2011 17-network MNI152 NIfTI file.
%     HBCM_BRAINNET   BrainNet Viewer installation directory. Only needed for
%                     the superseded figure route; see run_coupling_strength_figure.m.

    persistent localCfg
    if isempty(localCfg)
        if exist('hbcm_local_paths', 'file') == 2
            localCfg = hbcm_local_paths();
        else
            localCfg = struct();
        end
    end

    p = getenv(name);
    if isempty(p) && isfield(localCfg, name)
        p = localCfg.(name);
    end

    if isempty(p)
        error('hbcm_paths:notSet', ...
            ['%s is not set.\n\n' ...
             'This repository does not redistribute the input data. Set the path in\n' ...
             'either of two ways:\n\n' ...
             '  1. Copy hbcm_local_paths_TEMPLATE.m to hbcm_local_paths.m and edit it.\n' ...
             '     Works whether MATLAB is started from a shell or from the Dock.\n\n' ...
             '  2. export %s="/path/to/..." in your shell, then start MATLAB\n' ...
             '     from that shell.\n\n' ...
             'See RUN_ORDER.m section 0 for what each variable should point to.'], ...
             name, name);
    end

    if exist(p, 'dir') ~= 7 && exist(p, 'file') ~= 2
        error('hbcm_paths:notFound', ...
            '%s resolves to:\n  %s\nwhich does not exist on this system.', name, p);
    end
end
