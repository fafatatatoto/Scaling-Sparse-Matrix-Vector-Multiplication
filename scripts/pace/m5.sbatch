#!/usr/bin/env bash
# M5 on one PACE compute node. Submit from the repo root, after setup.sh:
#   sbatch scripts/pace/m5.sbatch
# Copy the #SBATCH account / partition / QOS lines your course or group uses
# (for example from a CSE 6230 assignment script) into the block below.
#SBATCH -J spmv_m5
#SBATCH -N 1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o logs/m5-%j.out
##SBATCH -A <account>          # Phoenix needs a charge account; ICE usually does not
##SBATCH -q <qos>
##SBATCH -p <partition>
##SBATCH --exclusive            # recommended for timing (no other jobs on the node), if the queue allows it
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source scripts/pace/env.sh

{
  echo "slurm job: ${SLURM_JOB_ID} on $(hostname)"
  echo "tasks: ${SLURM_NTASKS}"
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Socket|NUMA node\(s\)'
} | tee "logs/m5-${SLURM_JOB_ID}-node.txt"

# Every rank reads the whole matrix, so memory grows with the rank count.
# One rank per core, pinned; ranks = 1 is the single-node x-reuse run.
export MPIRUN="${MPIRUN:-mpirun --bind-to core --map-by core}"
export RANKS="${RANKS:-1 2 4 8 16}"
export TAG="${TAG:-pace}"
bash scripts/run_m5.sh
