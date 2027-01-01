#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HOME="$PWD/cache" TMPDIR="$PWD/tmp"
export NUMBA_CACHE_DIR="$HOME/numba" XDG_CACHE_HOME="$HOME" MPLCONFIGDIR="$HOME/mpl" TORCH_HOME="$HOME/torch"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/../pkg_hpolish_rna"
if [[ "${PB:-yes}" == yes ]]; then export PYTHONPATH="$PYTHONPATH:$PWD/../../../audits/lig_w0_triage/runtime/pb"; fi
mkdir -p "$HOME" "$TMPDIR"
exec "${PYTHON:-python3}" -B -u "$@"
