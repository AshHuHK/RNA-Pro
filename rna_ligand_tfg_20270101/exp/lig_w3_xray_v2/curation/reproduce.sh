#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
C="$PWD"
mkdir -p "$C/cache" "$C/tmp"
export TMPDIR="$C/tmp" XDG_CACHE_HOME="$C/cache" HOME="$C/cache"
export NUMBA_CACHE_DIR="$C/cache/numba" MPLCONFIGDIR="$C/cache/mpl" PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
py=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
sha256sum --quiet -c SHA256SUMS
if [[ "${1:-}" == "--scan" ]];then "$py" -B "$C/supplement.py" | cmp - "$C/supplement.log";fi
for p in audit anchors families historical;do
    "$py" -B "$C/$p.py" | cmp - "$C/$p.log"
done
cat audit.log anchors.log families.log historical.log
