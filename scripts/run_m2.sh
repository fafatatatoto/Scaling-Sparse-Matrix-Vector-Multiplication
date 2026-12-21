#!/usr/bin/env bash
# Milestone 2: OpenMP row-parallel CSR. Sweeps thread count and schedule,
# measures a parallel STREAM roof per thread count, then plots speedup.
#
# Override the sweep with environment variables:
#   THREADS="1 2 4 8"  SCHEDULES="static dynamic,64 guided"  REPEATS=5  ./scripts/run_m2.sh
#
# KERNELS (default "omp") picks the parallel kernels: "omp" runs once per
# schedule; "omp_nnz" (the nnz-balanced kernel) has no schedule and
# runs once per thread count.
#
# TAG names the output so a side experiment does not overwrite the main run:
#   TAG=chunks  ->  results/m2_chunks.csv, results/machine_m2_chunks.csv,
#                   results/m2_chunks_env.txt, results/table_m2_chunks.csv,
#                   plots/m2_chunks_speedup.png, plots/m2_chunks_bandwidth.png
#
# Each point runs REPEATS times (default 3). The repeats are whole passes over
# the sweep, not back-to-back runs, so slow drift (turbo, thermal, the Windows
# host under WSL) spreads across all points instead of hitting one. The plots
# take the median of the repeats.
#
# OMP_PROC_BIND and OMP_PLACES pass through unchanged; they are recorded in
# results/m2_env.txt. Pinning is off by default: under WSL the reported core
# topology does not match the hybrid CPU, so a binding is hard to interpret.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
build=${BUILD_DIR:-"${root}/build"}  # directory holding the binaries

if [[ ! -x "${build}/spmv" ]]; then
  echo "build the Release binary first: cmake --build build -j" >&2
  exit 1
fi

max_threads=$(nproc)
default_threads="1 2 4"
for t in 6 8 10 12 16 24 32; do
  if (( t <= max_threads )); then
    default_threads+=" ${t}"
  fi
done
if [[ " ${default_threads} " != *" ${max_threads} "* ]]; then
  default_threads+=" ${max_threads}"
fi
threads_list=${THREADS:-${default_threads}}
schedules=${SCHEDULES:-"static dynamic,64"}
repeats=${REPEATS:-3}
kernels=${KERNELS:-omp}
tag=${TAG:+_${TAG}}

bash "${root}/scripts/download_matrices.sh"
mkdir -p "${root}/results" "${root}/plots"
m2="${root}/results/m2${tag}.csv"
machine="${root}/results/machine_m2${tag}.csv"
env_file="${root}/results/m2${tag}_env.txt"
table="${root}/results/table_m2${tag}.csv"
rm -f "${m2}" "${machine}" "${table}" "${env_file}"

{
  echo "date: $(date -Iseconds)"
  echo "host: $(uname -srm)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
  echo "nproc: ${max_threads}"
  echo "threads: ${threads_list}"
  echo "schedules: ${schedules}"
  echo "repeats: ${repeats}"
  echo "kernels: ${kernels}"
  echo "OMP_PROC_BIND: ${OMP_PROC_BIND:-unset}"
  echo "OMP_PLACES: ${OMP_PLACES:-unset}"
  echo "commit: $(git -C "${root}" rev-parse --short HEAD 2>/dev/null || echo none)$(git -C "${root}" diff --quiet 2>/dev/null || echo ' (dirty)')"
} > "${env_file}"
cat "${env_file}"

for (( rep = 1; rep <= repeats; ++rep )); do
  for t in ${threads_list}; do
    echo "[${rep}/${repeats}] stream ${t} threads"
    "${build}/spmv" --machine --omp --threads "${t}" --csv-out "${machine}" > /dev/null
  done

  while read -r group name rest; do
    if [[ -z "${group}" || "${group}" == \#* ]]; then
      continue
    fi
    matrix="${root}/data/${name}.mtx"
    echo "[${rep}/${repeats}] spmv ${name} serial"
    "${build}/spmv" "${matrix}" --csv-out "${m2}" > /dev/null
    for k in ${kernels}; do
      case "${k}" in
        omp)
          for s in ${schedules}; do
            for t in ${threads_list}; do
              echo "[${rep}/${repeats}] spmv ${name} ${s} ${t} threads"
              OMP_SCHEDULE="${s}" "${build}/spmv" "${matrix}" --omp --threads "${t}" --csv-out "${m2}" > /dev/null
            done
          done
          ;;
        omp_nnz)
          for t in ${threads_list}; do
            echo "[${rep}/${repeats}] spmv ${name} nnz-balanced ${t} threads"
            "${build}/spmv" "${matrix}" --omp-nnz --threads "${t}" --csv-out "${m2}" > /dev/null
          done
          ;;
        *)
          echo "unknown kernel in KERNELS: ${k}" >&2
          exit 1
          ;;
      esac
    done
  done < "${root}/scripts/matrices.txt"
done

# Plotting needs matplotlib; on a cluster without it, keep the CSVs and plot elsewhere.
python3 "${root}/scripts/plot_m2.py" "${m2}" "${machine}" "${root}/plots" "${table}" "m2${tag}" ||
  echo "plotting failed; the data is in results/" >&2
