#!/bin/bash
set -eo pipefail

source "$HOME/.config/opendis/env.sh"

ROOT="$HOME/openDIS"
cd "$ROOT"

export NVCC_WRAPPER_DEFAULT_COMPILER="$(command -v g++)"

echo "===== Build Information ====="
date
hostname
git log -1 --oneline

echo "===== Compiler Environment ====="
gcc --version | head -n 1
g++ --version | head -n 1
nvcc --version
cmake --version
python --version

chmod +x configure.sh
chmod +x core/exadis/kokkos/bin/nvcc_wrapper

echo "===== CMake Configure ====="

cmake -S "$ROOT" -B "$ROOT/build" \
    -DCMAKE_C_COMPILER="$(command -v gcc)" \
    -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON \
    -DKokkos_ENABLE_OPENMP=ON \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ARCH_AMPERE80=ON \
    -DEXADIS_PYTHON_BINDING=ON \
    -DPYTHON_EXECUTABLE="$(command -v python)" \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_TYPE=Release

echo "===== Start Building ====="

BUILD_JOBS=${BUILD_JOBS:-4}

cmake --build "$ROOT/build" -j"$BUILD_JOBS"

echo "===== Python Binding Files ====="
find "$ROOT" -name 'pyexadis*.so' -print

echo "===== Build Successful ====="
date
