#!/usr/bin/env bash
# Run once on a PACE login node (compute nodes may have no internet):
# loads modules, downloads the matrices, builds, runs the serial tests.
#   bash scripts/pace/setup.sh
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "${root}"
source "${root}/scripts/pace/env.sh"

bash "${root}/scripts/download_matrices.sh"
MATRICES="${root}/scripts/matrices_large.txt" bash "${root}/scripts/download_matrices.sh"

# A build from another machine (-march=native, other paths) must not be reused.
rm -rf "${root}/build"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPMV_WERROR=OFF
cmake --build build -j 8
./build/test_correctness

mkdir -p "${root}/logs"
echo
./build/spmv_mpi --help | tail -1 || true
echo "login-node build works (each job rebuilds for its own CPU). next: scripts/pace/submit_all.sh"
