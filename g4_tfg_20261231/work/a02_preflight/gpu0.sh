#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
cd "$here"
test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
cache=$here/runtime
mkdir -p "$cache"
export HOME="$cache" XDG_CACHE_HOME="$cache" CUDA_CACHE_PATH="$cache/cuda" TMPDIR="$cache" MPLCONFIGDIR="$cache/mpl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
unset PYTHONPATH
hostname && nvidia-smi
[[ $(hostname) == kk-cpu-2* ]] || exit 4
if ps -eo args | grep -E '[t]orchrun|[t]orch.distributed.run|[s]eg1_251_2500_cap075|[n]odeD_stage1_joint_tbm' | grep -v 'bash -c'; then exit 4; fi
used=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
[[ $used =~ ^[0-9]+$ && $used -lt 500 ]] || exit 4
if [[ -n $(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader) ]]; then exit 4; fi
export CUDA_VISIBLE_DEVICES=0
exec /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B -u "$@"
