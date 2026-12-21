#!/usr/bin/env bash
# Milestone 3: register blocking (BCSR) against CSR.
#
# For every matrix and thread count T: CSR (csr_spmv_omp, static) as the
# baseline, then each BCSR kernel at each block size. All kernels run with
# OMP_SCHEDULE=static, so T=1 compares formats on one thread and the largest T
# compares them with the memory bandwidth saturated (M2: about 4+ threads).
#
# Override with environment variables:
#   THREADS="1 6"                        (default)
#   BLOCKS="1x1 1x2 2x1 2x2 3x3 4x4"     (default; must be sizes the unrolled kernel has)
#   KERNELS="bcsr bcsr_unrolled"         (default; drop one if you have not written it)
#   REPEATS=3                            whole passes over the sweep, as in run_m2.sh
#   TAG=x                                outputs results/m3_x.csv, plots/m3_x_*.png, ...
#
# Also writes results/m3_fill.csv (block count and fill ratio per matrix and
# block size, from the CSR alone) and the read-only roof per T.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"
build=${BUILD_DIR:-"${root}/build"}  # directory holding the binaries

if [[ ! -x "${build}/spmv" ]]; then
  echo "build the Release binary first: cmake --build build -j" >&2
  exit 1
fi

threads_list=${THREADS:-"1 6"}
blocks=${BLOCKS:-"1x1 1x2 2x1 2x2 3x3 4x4"}
kernels=${KERNELS:-"bcsr bcsr_unrolled"}
repeats=${REPEATS:-3}
tag=${TAG:+_${TAG}}

bash "${root}/scripts/download_matrices.sh"
mkdir -p "${root}/results" "${root}/plots"
m3="${root}/results/m3${tag}.csv"
machine="${root}/results/machine_m3${tag}.csv"
fill="${root}/results/m3${tag}_fill.csv"
env_file="${root}/results/m3${tag}_env.txt"
table="${root}/results/table_m3${tag}.csv"
rm -f "${m3}" "${machine}" "${fill}" "${table}" "${env_file}"

{
  echo "date: $(date -Iseconds)"
  echo "host: $(uname -srm)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
  echo "threads: ${threads_list}"
  echo "blocks: ${blocks}"
  echo "kernels: ${kernels}"
  echo "repeats: ${repeats}"
  echo "commit: $(git -C "${root}" rev-parse --short HEAD 2>/dev/null || echo none)$(git -C "${root}" diff --quiet 2>/dev/null || echo ' (dirty)')"
} > "${env_file}"
cat "${env_file}"

matrices=()
while read -r group name rest; do
  if [[ -z "${group}" || "${group}" == \#* ]]; then
    continue
  fi
  matrices+=("${name}")
done < "${root}/scripts/matrices.txt"

for name in "${matrices[@]}"; do
  "${build}/spmv" "${root}/data/${name}.mtx" --fill --csv-out "${fill}" > /dev/null
done

export OMP_SCHEDULE=static
for (( rep = 1; rep <= repeats; ++rep )); do
  for t in ${threads_list}; do
    echo "[${rep}/${repeats}] stream ${t} threads"
    "${build}/spmv" --machine --omp --threads "${t}" --csv-out "${machine}" > /dev/null
  done
  for name in "${matrices[@]}"; do
    matrix="${root}/data/${name}.mtx"
    for t in ${threads_list}; do
      echo "[${rep}/${repeats}] ${name} csr ${t} threads"
      "${build}/spmv" "${matrix}" --omp --threads "${t}" --csv-out "${m3}" > /dev/null
      for k in ${kernels}; do
        case "${k}" in
          bcsr) extra=() ;;
          bcsr_unrolled) extra=(--unrolled) ;;
          *)
            echo "unknown kernel in KERNELS: ${k}" >&2
            exit 1
            ;;
        esac
        for b in ${blocks}; do
          echo "[${rep}/${repeats}] ${name} ${k} ${b} ${t} threads"
          "${build}/spmv" "${matrix}" --bcsr "${b}" "${extra[@]}" --threads "${t}" --csv-out "${m3}" > /dev/null
        done
      done
    done
  done
done

# Plotting needs matplotlib; on a cluster without it, keep the CSVs and plot elsewhere.
python3 "${root}/scripts/plot_m3.py" "${m3}" "${machine}" "${root}/plots" "${table}" "m3${tag}" ||
  echo "plotting failed; the data is in results/" >&2
