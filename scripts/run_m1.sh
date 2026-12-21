#!/usr/bin/env bash
# Serial baseline: SuiteSparse CSR, one dense matvec, single-thread roofline.
# TAG=x writes results/m1_x.csv, results/machine_x.csv, plots/roofline_x.png, ...
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
build=${BUILD_DIR:-"${root}/build"}  # directory holding the binaries

if [[ ! -x "${build}/spmv" ]]; then
  echo "build the Release binary first: cmake --build build -j" >&2
  exit 1
fi

tag=${TAG:+_${TAG}}
m1="${root}/results/m1${tag}.csv"
machine="${root}/results/machine${tag}.csv"
table="${root}/results/table1${tag}.csv"

bash "${root}/scripts/download_matrices.sh"
mkdir -p "${root}/results" "${root}/plots"
rm -f "${m1}" "${machine}" "${table}"

echo "measure roofs"
"${build}/spmv" --machine --csv-out "${machine}"

while read -r group name rest; do
  if [[ -z "${group}" || "${group}" == \#* ]]; then
    continue
  fi
  echo "spmv ${name}"
  "${build}/spmv" "${root}/data/${name}.mtx" --csv-out "${m1}"
done < "${root}/scripts/matrices.txt"

echo "dense 4096"
"${build}/spmv" --dense 4096 --csv-out "${m1}"

python3 "${root}/scripts/table_m1.py" "${m1}" "${table}"
# Plotting needs matplotlib; on a cluster without it, keep the CSVs and plot elsewhere.
{ python3 "${root}/scripts/plot_gflops.py" "${m1}" "${root}/plots/gflops${tag}.png" &&
  python3 "${root}/scripts/plot_roofline.py" "${m1}" "${machine}" "${root}/plots/roofline${tag}.png"; } ||
  echo "plotting failed; the data is in results/" >&2
