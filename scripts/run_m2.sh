#!/usr/bin/env bash
# Milestone 2: OpenMP row-parallel CSR. Sweeps thread count and schedule,
# measures a parallel STREAM roof per thread count, then plots speedup.
#
# Override the sweep with environment variables:
#   THREADS="1 2 4 8"  SCHEDULES="static dynamic,64 guided"  ./scripts/run_m2.sh
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"

if [[ ! -x "${root}/build/spmv" ]]; then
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

bash "${root}/scripts/download_matrices.sh"
mkdir -p "${root}/results" "${root}/plots"
m2="${root}/results/m2.csv"
machine="${root}/results/machine_m2.csv"
rm -f "${m2}" "${machine}" "${root}/results/table_m2.csv"

echo "threads: ${threads_list}"
echo "schedules: ${schedules}"

for t in ${threads_list}; do
  echo "stream ${t} threads"
  "${root}/build/spmv" --machine --omp --threads "${t}" --csv-out "${machine}" > /dev/null
done

while read -r group name rest; do
  if [[ -z "${group}" || "${group}" == \#* ]]; then
    continue
  fi
  matrix="${root}/data/${name}.mtx"
  echo "spmv ${name} serial"
  "${root}/build/spmv" "${matrix}" --csv-out "${m2}" > /dev/null
  for s in ${schedules}; do
    for t in ${threads_list}; do
      echo "spmv ${name} ${s} ${t} threads"
      OMP_SCHEDULE="${s}" "${root}/build/spmv" "${matrix}" --omp --threads "${t}" --csv-out "${m2}" > /dev/null
    done
  done
done < "${root}/scripts/matrices.txt"

python3 "${root}/scripts/plot_m2.py" "${m2}" "${machine}" "${root}/plots" "${root}/results/table_m2.csv"
