#!/bin/sh
# Alternative build with the standalone Apple Command Line Tools on Apple Silicon.
# Pass the MATLAB installation directory as the sole argument.
set -eu
matlab_root=${1:?Provide the value returned by matlabroot}
cd "$(dirname "$0")/private"
test "$(uname -m)" = arm64 && test -d "$matlab_root/bin/maca64" || exit 1
for target in pg1_devroye_mex matern32_fused_mex; do
    xcrun clang++ -std=c++17 -O3 -bundle -I"$matlab_root/extern/include" \
        "$target.cpp" -L"$matlab_root/bin/maca64" -lmex -lmx -framework Accelerate \
        -o "$target.mexmaca64"
done
