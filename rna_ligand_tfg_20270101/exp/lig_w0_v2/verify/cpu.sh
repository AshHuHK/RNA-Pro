#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
cd "$here"
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HOME="$here" TMPDIR="$here" XDG_CACHE_HOME="$here" MPLCONFIGDIR="$here/mpl"
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
export LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
unset PYTHONPATH
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u "$@"
