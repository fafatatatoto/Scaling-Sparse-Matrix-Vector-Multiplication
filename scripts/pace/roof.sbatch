#!/usr/bin/env bash
# Measures the machine roofs again: the single-thread roof (M1) and the
# OpenMP roof at every M2 thread count. Submit from the repo root:
#   JOBS=roof bash scripts/pace/submit_all.sh --exclusive
#SBATCH -J spmv_roof
#SBATCH -N 1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/roof-%j.out
##SBATCH -A <account>          # Phoenix needs a charge account; ICE usually does not
##SBATCH -q <qos>
##SBATCH -p <partition>
##SBATCH --exclusive            # needed here: the roof should use the whole node
set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
source scripts/pace/job.sh
export OMP_PROC_BIND=close OMP_PLACES=cores

single="results/machine_pace_roof.csv"
parallel="results/machine_m2_pace_roof.csv"
rm -f "${single}" "${parallel}"
threads="${THREADS:-1 2 4 6 8 10 12 16 24 32 64}"
for rep in 1 2 3; do
  echo "[${rep}/3] single thread"
  "${BUILD_DIR}/spmv" --machine --csv-out "${single}"
  for t in ${threads}; do
    if (( t > $(nproc) )); then
      continue
    fi
    echo "[${rep}/3] ${t} threads"
    "${BUILD_DIR}/spmv" --machine --omp --threads "${t}" --csv-out "${parallel}" > /dev/null
  done
done
