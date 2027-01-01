#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TMPDIR="$PWD/runtime" HOME="$PWD/runtime" XDG_CACHE_HOME="$PWD/runtime" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u "$@"
