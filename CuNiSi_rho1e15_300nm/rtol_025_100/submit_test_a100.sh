#!/bin/bash -l
#SBATCH --job-name=Cu300_r025_100_test
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=05:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail
source "$HOME/.config/opendis/env.sh"
cd "${SLURM_SUBMIT_DIR:?Submit from the case directory}"
export OPENDIS_ROOT="${OPENDIS_ROOT:-$HOME/openDIS}"
export PYTHONPATH="$OPENDIS_ROOT/core/exadis/python:$OPENDIS_ROOT/core/pydis/python:$OPENDIS_ROOT/lib:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$OPENDIS_ROOT/build/core/exadis/kokkos/core/src:$OPENDIS_ROOT/build/core/exadis/src:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

if [[ $# -eq 0 ]]; then
    if [[ -d relaxation || -d output ]]; then
        echo "Existing run. Submit with --restart." >&2
        exit 1
    fi
    if [[ ! -f init/init_config.data ]]; then
        python -u generate.py
    fi
elif [[ $# -ne 1 || $1 != --restart ]]; then
    echo "Usage: sbatch submit_test_a100.sh [--restart]" >&2
    exit 1
fi
python -u test.py "$@"
