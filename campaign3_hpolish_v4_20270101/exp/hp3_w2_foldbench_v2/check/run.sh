#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
D="$PWD"
mkdir -p "$D/cache" "$D/tmp"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/cache" HOME="$D/cache" MPLCONFIGDIR="$D/cache/mpl" PYTHONHASHSEED=0
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
if [[ "${1:-}" == "--selftest" ]];then exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B "$D/test_verify.py" -v;fi
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u "$D/verify_native.py" "$@"
