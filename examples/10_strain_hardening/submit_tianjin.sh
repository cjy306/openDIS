#!/bin/bash -l
#SBATCH -A yangjj
#SBATCH -p gpu5
#SBATCH --job-name=strain_tianjin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

source "$HOME/.config/opendis/env.sh"

ROOT="$HOME/openDIS"
cd "${SLURM_SUBMIT_DIR:?}"

export PYTHONPATH="$ROOT/core/exadis/python:$ROOT/core/pydis/python:$ROOT/lib:$ROOT/python:${PYTHONPATH:-}"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROOT/build/core/exadis/kokkos/core/src:$ROOT/build/core/exadis/src:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=8
export OMP_PROC_BIND=spread
export OMP_PLACES=threads
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "===== Job Information ====="
date
hostname
uname -m
echo "Job ID: $SLURM_JOB_ID"
echo "CPU threads: $OMP_NUM_THREADS"
echo "Python: $(command -v python)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"

echo "===== Git Version ====="
if command -v git >/dev/null 2>&1; then git -C "$ROOT" log -1 --oneline || true; else echo "Git unavailable on compute node"; fi

echo "===== GPU Information ====="
nvidia-smi

echo "===== Input Files ====="
test -r 180chains_16.10e.data
test -r test_strain_hardening_exadis.py

echo "===== Python Binding Test ====="
yhrun -n 1 python -c "import pyexadis; print('pyexadis OK:', pyexadis.__file__)"

echo "===== Simulation Start ====="
date

TIMEFORMAT='simulation_wall_seconds=%3R'
time yhrun -n 1 python -u test_strain_hardening_exadis.py

echo "===== Simulation Finished ====="
date
