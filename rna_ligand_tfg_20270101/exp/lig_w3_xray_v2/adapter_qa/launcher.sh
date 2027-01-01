#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HOME="$PWD/cache" TMPDIR="$PWD/tmp"
export NUMBA_CACHE_DIR="$HOME/numba" XDG_CACHE_HOME="$HOME" MPLCONFIGDIR="$HOME/mpl" TORCH_HOME="$HOME/torch"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
unset PYTHONPATH
mkdir -p "$HOME" "$TMPDIR"
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u "$@"
