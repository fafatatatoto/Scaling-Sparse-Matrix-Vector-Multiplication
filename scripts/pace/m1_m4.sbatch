#!/usr/bin/env bash
# M1 to M4 on one PACE compute node, one after another. Submit from the repo root:
#   JOBS=m1_m4 bash scripts/pace/submit_all.sh --exclusive
#SBATCH -J spmv_m1_m4
#SBATCH -N 1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/m1_m4-%j.out
##SBATCH -A <account>          # Phoenix needs a charge account; ICE usually does not
##SBATCH -q <qos>
##SBATCH -p <partition>
##SBATCH --exclusive            # recommended for timing (no other jobs on the node), if the queue allows it
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source scripts/pace/job.sh

# Threads fill neighbouring cores first, so small counts stay in one NUMA domain.
export OMP_PROC_BIND=close OMP_PLACES=cores
TAG=pace bash scripts/run_m1.sh
TAG=pace bash scripts/run_m2.sh
TAG=pace_nnz KERNELS="omp omp_nnz" SCHEDULES=static bash scripts/run_m2.sh
TAG=pace_chunks THREADS="${CHUNK_THREADS:-4 8 16}" \
  SCHEDULES="static dynamic,1 dynamic,16 dynamic,64 dynamic,256 dynamic,1024 guided" bash scripts/run_m2.sh
python3 scripts/plot_m2_chunks.py results/m2_pace_chunks.csv plots/m2_pace_chunks.png || true
TAG=pace THREADS="${M3_THREADS:-1 8 16}" bash scripts/run_m3.sh

# mpirun pins the ranks itself.
unset OMP_PROC_BIND OMP_PLACES
TAG=pace RANKS="${RANKS:-1 2 4 8 16}" bash scripts/run_m4.sh
