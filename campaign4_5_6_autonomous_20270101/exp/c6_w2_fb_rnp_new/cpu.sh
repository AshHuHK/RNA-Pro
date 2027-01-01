#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
export TMPDIR="$PWD/runtime" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR" NUMBA_CACHE_DIR="$TMPDIR/numba" MPLCONFIGDIR="$TMPDIR/mpl" PIP_DISABLE_PIP_VERSION_CHECK=1
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u "$@"
