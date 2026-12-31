#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p runtime
export HOME="$PWD/runtime" XDG_CACHE_HOME="$PWD/runtime" TMPDIR="$PWD/runtime" MPLCONFIGDIR="$PWD/runtime/mpl"
export CUDA_VISIBLE_DEVICES='' NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u init_cpu.py
