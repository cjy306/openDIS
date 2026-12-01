#!/bin/bash -l
#SBATCH --job-name=OpenDiS_build_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-build-a100-%j.out

set -eo pipefail

# ==================== 环境加载 ====================

source "$HOME/.config/opendis/env.sh"

ROOT="$HOME/openDIS"
cd "$ROOT"

export NVCC_WRAPPER_DEFAULT_COMPILER="$(command -v g++)"

# ==================== 环境检查 ====================

echo "===== Build Environment ====="
date
hostname
uname -m
module list

echo "Python: $(which python)"
echo "G++: $(which g++)"
echo "NVCC: $(which nvcc)"
echo "CMake: $(which cmake)"

echo "===== GPU Information ====="
nvidia-smi

# ==================== 编译权限 ====================

chmod +x configure.sh
chmod +x core/exadis/kokkos/bin/nvcc_wrapper

# ==================== CMake 配置 ====================

echo "===== Configure OpenDiS A100 ====="

cmake -S "$ROOT" -B "$ROOT/build" \
    -DKokkos_ENABLE_CUDA=ON \
    -DKokkos_ENABLE_CUDA_LAMBDA=ON \
    -DKokkos_ENABLE_OPENMP=ON \
    -DKokkos_ENABLE_SERIAL=ON \
    -DKokkos_ARCH_AMPERE80=ON \
    -DEXADIS_PYTHON_BINDING=ON \
    -DPYTHON_EXECUTABLE="$(command -v python)" \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_TYPE=Release

# ==================== 编译 ====================

BUILD_JOBS=${BUILD_JOBS:-8}

echo "===== Building OpenDiS ====="
echo "Build jobs: $BUILD_JOBS"

cmake --build "$ROOT/build" -j "$BUILD_JOBS"

# ==================== 运行环境 ====================

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROOT/build/core/exadis/kokkos/core/src:$ROOT/build/core/exadis/src:${LD_LIBRARY_PATH:-}"

export PYTHONPATH="$ROOT/core/exadis/python:$ROOT/core/pydis/python:$ROOT/python:${PYTHONPATH:-}"

# ==================== 编译验证 ====================

echo "===== Python Import Test ====="

python -c "import pyexadis; print('pyexadis OK:', pyexadis.__file__)"

echo "===== GPU Information ====="
nvidia-smi

echo "===== Build Successful ====="
date
