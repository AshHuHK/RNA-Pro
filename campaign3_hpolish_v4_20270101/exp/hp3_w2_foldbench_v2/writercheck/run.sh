#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ../../../STOP && test ! -e ../../../PAUSE || exit 3
mkdir -p runtime
export TMPDIR="$PWD/runtime" HOME="$PWD/runtime" XDG_CACHE_HOME="$PWD/runtime"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
exec "${PYTHON:-python3}" -B -u verify.py "$@"
