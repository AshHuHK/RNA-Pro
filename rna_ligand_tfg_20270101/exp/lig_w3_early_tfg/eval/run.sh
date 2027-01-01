#!/usr/bin/env bash
# Offline only. Verify immutable dependencies and keep caches out of prior archives.
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ../SHA256SUMS && test ! -e SHA256SUMS && test ! -e ../../../STOP && test ! -e ../../../PAUSE || exit 3
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 LAYERNORM_TYPE=torch
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
export TMPDIR="$PWD/runtime" HOME="$PWD/runtime" XDG_CACHE_HOME="$PWD/runtime" NUMBA_CACHE_DIR="$PWD/runtime/numba" MPLCONFIGDIR="$PWD/runtime/mpl"
export TEMP="$TMPDIR" TMP="$TMPDIR"
mkdir -p "$TMPDIR"
unset PYTHONPATH
(
    cd ../../../audits/lig_w0_triage
    echo 'b2a7813ab12ee88686365d7ebbb0d7d34ae54b02df90f9256cac0d981e0231a4  SHA256SUMS' | sha256sum --quiet -c -
    awk '$2~/^(methods.sha256|ranking.sha256|seeds.json|annotations.jsonl)$/' SHA256SUMS | sha256sum --quiet -c -
    for check in methods.sha256 ranking.sha256 deps_lw.sha256 deps_eval.sha256; do
        sha256sum --quiet -c "$check"
    done
)
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u batch.py "$@"
