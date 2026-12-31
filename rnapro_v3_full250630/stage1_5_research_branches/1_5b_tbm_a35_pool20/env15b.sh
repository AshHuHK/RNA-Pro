# Source from bash. Keep every private cache under the Stage 1.5B work directory.
D15B=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1/c_w1_2_15b_a35_pool20
test "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" = "$D15B" || return 1
cd "$D15B"
export CUDA_VISIBLE_DEVICES=""
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
export PYTHONPATH="/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3:$D15B"
export PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
export HOME="$D15B/.runtime" TMPDIR="$D15B/.runtime/tmp" TMP="$D15B/.runtime/tmp" TEMP="$D15B/.runtime/tmp"
for var in XDG_CACHE_HOME XDG_CONFIG_HOME XDG_STATE_HOME XDG_DATA_HOME CUDA_CACHE_PATH TRITON_CACHE_DIR TORCH_HOME TORCH_EXTENSIONS_DIR TORCHINDUCTOR_CACHE_DIR NUMBA_CACHE_DIR MPLCONFIGDIR HF_HOME; do
    export "$var=$HOME/$var"
done
unset PYTHONOPTIMIZE
mkdir -p "$TMPDIR"
