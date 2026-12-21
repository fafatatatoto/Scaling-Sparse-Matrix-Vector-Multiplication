#!/usr/bin/env bash
# Runs the experiments on PACE, from a login node in the repo root:
#   bash scripts/pace/submit_all.sh [sbatch options for every job]
#   bash scripts/pace/submit_all.sh -A <account> -q <qos> --exclusive
# Downloads and test-builds, then submits the jobs in JOBS (default "m1_m4 m5").
#   m1_m4       M1 to M4 in one job
#   roof        the machine roofs only (JOBS=roof)
# m5 is three jobs that run one after another:
#   pace_try    quick check (1 repeat, 1 and 2 ranks, orders none/rcm/gp)
#   pace        the 8 matrices, 1-16 ranks, 3 repeats (only if pace_try succeeds)
#   pace_large  M6, NLR, AS365, row_halo only, 3 repeats (only if pace_try succeeds)
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
cd "${root}"
bash scripts/pace/setup.sh
mkdir -p logs
jobs=${JOBS:-m1_m4 m5}

if [[ " ${jobs} " == *" m1_m4 "* ]]; then
  id=$(sbatch --parsable "$@" scripts/pace/m1_m4.sbatch)
  echo "submitted: m1_m4 ${id%%;*}, log logs/m1_m4-${id%%;*}.out"
fi
if [[ " ${jobs} " == *" roof "* ]]; then
  id=$(sbatch --parsable "$@" scripts/pace/roof.sbatch)
  echo "submitted: roof ${id%%;*}, log logs/roof-${id%%;*}.out"
fi
if [[ " ${jobs} " != *" m5 "* ]]; then
  exit 0
fi

try=$(REORDERS="none rcm gp" RANKS="1 2" REPEATS=1 TAG=pace_try \
  sbatch --parsable -t 00:30:00 "$@" scripts/pace/m5.sbatch)
try=${try%%;*}
small=$(TAG=pace sbatch --parsable --dependency="afterok:${try}" "$@" scripts/pace/m5.sbatch)
small=${small%%;*}
large=$(MATRICES=scripts/matrices_large.txt SCHEMES=row_halo TAG=pace_large \
  sbatch --parsable --mem=48G -t 06:00:00 --dependency="afterok:${try},afterany:${small}" "$@" \
  scripts/pace/m5.sbatch)
large=${large%%;*}

echo "submitted: try ${try}, small ${small}, large ${large}"
echo "status:    squeue -u ${USER}"
echo "log:       tail -f logs/m5-${try}.out"
echo "when done: tar czf m5_pace.tgz results/*pace* logs"
