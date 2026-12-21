# Sourced by setup.sh and m5.sbatch: the modules for building and running on PACE.
# Module names differ between PACE clusters (ICE, Phoenix) and change over time.
# Check with `module avail gcc openmpi cmake metis`, and override, e.g.
#   PACE_MODULES="gcc/12.3.0 openmpi/4.1.5 cmake" bash scripts/pace/setup.sh
# Needs: a C++20 compiler (gcc >= 10), an MPI with mpirun, cmake >= 3.16.

# Batch shells may not define `module`; Lmod's scripts also trip `set -u`.
_spmv_had_u=0
if [[ $- == *u* ]]; then
  _spmv_had_u=1
  set +u
fi
if ! type module > /dev/null 2>&1; then
  source /etc/profile.d/lmod.sh 2> /dev/null || source /usr/share/lmod/lmod/init/bash
fi

module load ${PACE_MODULES:-gcc openmpi cmake}

# METIS is optional: without it run_m5.sh skips --reorder gp.
if [[ -z "${NO_METIS:-}" ]] && module -t avail metis 2>&1 | grep -qi '^metis'; then
  module load metis
  echo "loaded METIS module"
else
  echo "no METIS module: --reorder gp is skipped unless CMake finds METIS another way" >&2
fi

if [[ ${_spmv_had_u} == 1 ]]; then
  set -u
fi
unset _spmv_had_u
