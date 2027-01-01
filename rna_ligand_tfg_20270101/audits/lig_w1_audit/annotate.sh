#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
export TMPDIR="$PWD/runtime" HOME="$PWD/runtime" XDG_CACHE_HOME="$PWD/runtime" NUMBA_CACHE_DIR="$PWD/runtime/numba" MPLCONFIGDIR="$PWD/runtime/mpl"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
exec ../../../RFMcoFold_data_recovery_20261202/environment/conda/bin/python -B -u "$@"
