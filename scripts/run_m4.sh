#!/usr/bin/env bash
# Milestone 4: distributed CSR SpMV over MPI, three ways to cut the matrix.
#
# For every matrix, scheme and rank count, runs spmv_mpi under mpirun and
# records one SpMV's time split into compute and communication.
#
# Override with environment variables:
#   RANKS="1 2 4 6 8"      (default; 2d uses grid_shape: 1x1 1x2 2x2 2x3 2x4)
#   SCHEMES="row col 2d"   (default; drop one you have not written)
#   REPEATS=3              whole passes over the sweep
#   MPIRUN="mpirun --use-hwthread-cpus"  launcher prefix (default)
#   TAG=x                  outputs results/m4_x.csv, plots/m4_x_*.png, ...
#
# Every rank runs one thread (OMP_NUM_THREADS=1). Ranks are placed by Open
# MPI's default binding; --use-hwthread-cpus allows up to nproc ranks.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
build=${BUILD_DIR:-"${root}/build"}  # directory holding the binaries

if [[ ! -x "${build}/spmv_mpi" ]]; then
  echo "build first (needs MPI): cmake -S . -B build && cmake --build build -j" >&2
  exit 1
fi

ranks_list=${RANKS:-"1 2 4 6 8"}
schemes=${SCHEMES:-"row col 2d"}
repeats=${REPEATS:-3}
read -r -a mpirun_cmd <<< "${MPIRUN:-mpirun --use-hwthread-cpus}"
tag=${TAG:+_${TAG}}

bash "${root}/scripts/download_matrices.sh"
mkdir -p "${root}/results" "${root}/plots"
m4="${root}/results/m4${tag}.csv"
env_file="${root}/results/m4${tag}_env.txt"
table="${root}/results/table_m4${tag}.csv"
rm -f "${m4}" "${table}" "${env_file}"

{
  echo "date: $(date -Iseconds)"
  echo "host: $(uname -srm)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
  echo "mpi: $(mpirun --version 2>&1 | head -1)"
  echo "launcher: ${mpirun_cmd[*]}"
  echo "ranks: ${ranks_list}"
  echo "schemes: ${schemes}"
  echo "repeats: ${repeats}"
  echo "commit: $(git -C "${root}" rev-parse --short HEAD 2>/dev/null || echo none)$(git -C "${root}" diff --quiet 2>/dev/null || echo ' (dirty)')"
} > "${env_file}"
cat "${env_file}"

export OMP_NUM_THREADS=1
for (( rep = 1; rep <= repeats; ++rep )); do
  while read -r group name rest; do
    if [[ -z "${group}" || "${group}" == \#* ]]; then
      continue
    fi
    matrix="${root}/data/${name}.mtx"
    for s in ${schemes}; do
      for p in ${ranks_list}; do
        echo "[${rep}/${repeats}] ${name} ${s} ${p} ranks"
        "${mpirun_cmd[@]}" -np "${p}" "${build}/spmv_mpi" "${matrix}" --scheme "${s}" \
          --csv-out "${m4}" < /dev/null > /dev/null  # mpirun would eat the matrix list on stdin
      done
    done
  done < "${root}/scripts/matrices.txt"
done

# Plotting needs matplotlib; on a cluster without it, keep the CSVs and plot elsewhere.
python3 "${root}/scripts/plot_m4.py" "${m4}" "${root}/plots" "${table}" "m4${tag}" ||
  echo "plotting failed; the data is in results/" >&2
