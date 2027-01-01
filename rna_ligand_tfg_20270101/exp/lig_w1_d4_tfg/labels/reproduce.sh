#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
L="$PWD"
mkdir -p "$L/cache" "$L/tmp"
export TMPDIR="$L/tmp" XDG_CACHE_HOME="$L/cache" HOME="$L/cache"
export NUMBA_CACHE_DIR="$L/cache/numba" MPLCONFIGDIR="$L/cache/mpl" PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
py=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
sha256sum --quiet -c SHA256SUMS
(cd ../../../.. && sha256sum --quiet -c "$L/sources.sha256")
"$py" -B "$L/construct.py" | cmp - "$L/construct.log"
"$py" -B "$L/verify.py" | cmp - "$L/verified.tsv"
cat "$L/verified.tsv"
