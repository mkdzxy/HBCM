function hbcm_build
% Build both MEX files locally with a MATLAB-supported C++ compiler.
folder = fullfile(fileparts(mfilename('fullpath')), 'private');
mex('-R2018a','-outdir',folder,fullfile(folder,'pg1_devroye_mex.cpp'));
extra = {};
if ismac
    extra = {'LDFLAGS=$LDFLAGS -framework Accelerate'};
end
mex('-R2018a','-outdir',folder,fullfile(folder,'matern32_fused_mex.cpp'),extra{:});
rehash;
end
