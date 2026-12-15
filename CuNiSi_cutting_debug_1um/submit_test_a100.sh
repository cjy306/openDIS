#!/bin/bash -l
#SBATCH --job-name=CuCut_test
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=16:00:00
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

test -r test.py || { echo "Missing test.py in $PWD" >&2; exit 1; }
python -c "import pyexadis; print(pyexadis.__file__); assert hasattr(pyexadis.ExaDisNet, 'load_obstacles_mixed'), 'Missing load_obstacles_mixed'"
if [[ $# -eq 0 && ! -e init/init_config.data && ! -e init/particles_small.data ]]; then
    python -u generate.py
fi
for input in init/init_config.data init/particles_small.data; do
    [[ -s "$input" ]] || { echo "Missing or empty: $input" >&2; exit 1; }
done
python -u test.py "$@"
