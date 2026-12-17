#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "${root}"

for k in $(seq 0 11); do
(
    sum_peak=0
    sum_bw=0

    for run in $(seq 1 3); do
        read peak read_bw < <(
            taskset -c "$k" ./build/spmv --machine --min-seconds 0.2 |
            awk '/peak_gflops|read_gbps/ {printf "%s ", $2} END {print ""}'
        )

        sum_peak=$(awk -v s="$sum_peak" -v x="$peak" 'BEGIN {print s+x}')
        sum_bw=$(awk -v s="$sum_bw" -v x="$read_bw" 'BEGIN {print s+x}')
    done

    avg_peak=$(awk -v s="$sum_peak" 'BEGIN {printf "%.3f", s/3}')
    avg_bw=$(awk -v s="$sum_bw" 'BEGIN {printf "%.3f", s/3}')

    echo "cpu$k peak=$avg_peak read_bw=$avg_bw"
)&
done

wait
