# Sourced by the .sbatch files, from the repo root: modules, node description,
# a build for this node's CPU, and the tests. Sets BUILD_DIR and MPIRUN.
mkdir -p logs
source scripts/pace/env.sh

{
  echo "slurm job: ${SLURM_JOB_ID} on $(hostname)"
  echo "tasks: ${SLURM_NTASKS}  usable cpus: $(nproc)"
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|L2|L3' || true
} | tee "logs/node-${SLURM_JOB_ID}.txt"

# Build here, not on the login node: -march=native must match this node's CPU.
export BUILD_DIR="${PWD}/build-pace/${SLURM_JOB_ID}"
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DSPMV_WERROR=OFF
cmake --build "${BUILD_DIR}" -j "${SLURM_NTASKS}"
"${BUILD_DIR}/test_correctness"
mpirun -np 4 "${BUILD_DIR}/test_mpi"

# One rank per core, pinned.
export MPIRUN="${MPIRUN:-mpirun --bind-to core --map-by core}"
