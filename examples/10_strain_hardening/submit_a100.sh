
cd ~/openDIS/examples/10_strain_hardening

cat > submit_a100.sh <<'EOF'
#!/bin/bash -l
#SBATCH --job-name=strain_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

# Load OpenDiS environment
source "$HOME/.config/opendis/env.sh"

ROOT="$HOME/openDIS"
cd "${SLURM_SUBMIT_DIR:?}"

# Runtime environment
export PYTHONPATH="$ROOT/core/exadis/python:$ROOT/core/pydis/python:$ROOT/lib:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$ROOT/build/core/exadis/kokkos/core/src:$ROOT/build/core/exadis/src:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS="${OPENDIS_OMP_THREADS:-${SLURM_CPUS_PER_TASK:-32}}"
export OMP_PROC_BIND=spread
export OMP_PLACES=threads
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# Check environment
echo "===== Job Information ====="
date
hostname
uname -m
echo "Job ID: $SLURM_JOB_ID"
echo "CPU threads: $OMP_NUM_THREADS"
echo "Python: $(which python)"

echo "===== GPU Information ====="
nvidia-smi

# Check input files
test -r 180chains_16.10e.data
test -r test_strain_hardening_exadis.py

# Check Python binding
python -c "import pyexadis; print('pyexadis OK:', pyexadis.__file__)"

# Run simulation
echo "===== Simulation Start ====="
TIMEFORMAT='simulation_wall_seconds=%3R'
time python -u test_strain_hardening_exadis.py

echo "===== Simulation Finished ====="
date
EOF

chmod +x submit_a100.sh
bash -n submit_a100.sh
