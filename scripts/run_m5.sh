#!/usr/bin/env bash
# Milestone 5: which reordering cuts communication and improves locality, and
# is its preprocessing cost worth paying?
#
# For every matrix, reorder, scheme and rank count, runs spmv_mpi and records
# the time split, the locality numbers (bandwidth, off_block_fraction, halo
# size) and reorder_s (time to compute and apply the order). Ranks = 1 is the
# single-node run: no communication, so compute_s shows x reuse alone.
#
# Override with environment variables:
#   REORDERS="none rcm random random_rcm degree gp gray"  (default; gp is dropped
#                                          when spmv_mpi was built without METIS)
#   SCHEMES="row row_halo"                 (default; row = Allgatherv, the M4 baseline)
#   RANKS="1 2 4 8"                        (default)
#   SINGLE_PARTS=64                        gp parts for the 1-rank run (default 64;
#                                          with p ranks gp uses p parts)
#   REPEATS=3
#   BUILD_DIR=build                        (default; directory holding spmv_mpi)
#   MATRICES=scripts/matrices.txt          (default; e.g. scripts/matrices_large.txt)
#   MPIRUN="mpirun --use-hwthread-cpus"   (default; launcher prefix, e.g. on a cluster
#                                          MPIRUN="mpirun --bind-to core")
#   TAG=x                                  outputs results/m5_x.csv, plots/m5_x_*.png, ...
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
build=${BUILD_DIR:-"${root}/build"}

if [[ ! -x "${build}/spmv_mpi" ]]; then
  echo "build first (needs MPI): cmake -S . -B build && cmake --build build -j" >&2
  exit 1
fi

reorders=${REORDERS:-"none rcm random random_rcm degree gp gray"}
schemes=${SCHEMES:-"row row_halo"}
ranks_list=${RANKS:-"1 2 4 8"}
single_parts=${SINGLE_PARTS:-64}
export MATRICES=${MATRICES:-"${root}/scripts/matrices.txt"}
read -r -a mpirun_cmd <<< "${MPIRUN:-mpirun --use-hwthread-cpus}"

if ! "${mpirun_cmd[@]}" -np 1 "${build}/spmv_mpi" --help < /dev/null | grep -q '^METIS: yes'; then
  if [[ " ${reorders} " == *" gp "* ]]; then
    echo "spmv_mpi has no METIS: skipping --reorder gp (sudo apt install libmetis-dev, re-run cmake)" >&2
    reorders=$(echo " ${reorders} " | sed 's/ gp / /' | xargs)
  fi
fi
repeats=${REPEATS:-3}
tag=${TAG:+_${TAG}}

bash "${root}/scripts/download_matrices.sh"
mkdir -p "${root}/results" "${root}/plots"
m5="${root}/results/m5${tag}.csv"
env_file="${root}/results/m5${tag}_env.txt"
table="${root}/results/table_m5${tag}.csv"
rm -f "${m5}" "${table}" "${env_file}"

{
  echo "date: $(date -Iseconds)"
  echo "host: $(uname -srm)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
  echo "mpi: $(mpirun --version 2>&1 | head -1)"
  echo "launcher: ${mpirun_cmd[*]}"
  echo "reorders: ${reorders}"
  echo "schemes: ${schemes}"
  echo "ranks: ${ranks_list}"
  echo "single_parts: ${single_parts}"
  echo "matrices: ${MATRICES}"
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
    for o in ${reorders}; do
      for s in ${schemes}; do
        for p in ${ranks_list}; do
          echo "[${rep}/${repeats}] ${name} ${o} ${s} ${p} ranks"
          parts=${p}
          if [[ "${p}" == 1 ]]; then
            parts=${single_parts}
          fi
          # < /dev/null: mpirun would otherwise eat the matrix list on stdin.
          "${mpirun_cmd[@]}" -np "${p}" "${build}/spmv_mpi" "${matrix}" --scheme "${s}" \
            --reorder "${o}" --parts "${parts}" --csv-out "${m5}" < /dev/null > /dev/null
        done
      done
    done
  done < "${MATRICES}"
done

# Plotting needs matplotlib; on a cluster without it, keep the CSV and plot elsewhere.
if ! python3 "${root}/scripts/plot_m5.py" "${m5}" "${root}/plots" "${table}" "m5${tag}"; then
  echo "plotting failed; the data is in ${m5}. Run scripts/plot_m5.py on a machine with matplotlib." >&2
fi
