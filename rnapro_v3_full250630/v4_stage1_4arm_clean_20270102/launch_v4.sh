#!/usr/bin/env bash
# Hub starts each arm only after independent CPU sign-off.
set -euo pipefail
umask 027
cd -- "$(dirname -- "$0")"
case "${V4_HUB_RELEASE:-}" in
  SMOKE|TRAIN) ;;
  *) echo 'Hold for Hub release' >&2; exit 64 ;;
esac
[[ ${V4_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || { echo 'Missing bundle pin' >&2; exit 64; }
world=2 gpu='' cpu='' arm=''
argv=("$@")
while (($#)); do
  case "$1" in
    --world_size) world="${2:?}"; shift ;;
    --gpu_id) gpu="${2:?}"; shift ;;
    --cpu_range) cpu="${2:?}"; shift ;;
    --arm) arm="${2:?}"; shift ;;
    --world_size=*) world="${1#*=}" ;;
    --gpu_id=*) gpu="${1#*=}" ;;
    --cpu_range=*) cpu="${1#*=}" ;;
    --arm=*) arm="${1#*=}" ;;
  esac
  shift
done
set -- "${argv[@]}"
case "$arm" in
  NATIVE|BALANCED|FRONTIER_TOPO|SIGMA_MULTISCALE) ;;
  *) exit 64 ;;
esac
if [[ "$world" == 1 ]]; then
  [[ "$gpu" =~ ^[01]$ && "$cpu" =~ ^[0-9]+-[0-9]+$ ]] || exit 64
  [[ ${CUDA_VISIBLE_DEVICES-0,1} == "$gpu" || ${CUDA_VISIBLE_DEVICES-0,1} == 0,1 ]] || exit 64
  export CUDA_VISIBLE_DEVICES="$gpu"
  unset LOCAL_RANK RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
  taskset -pc "$cpu" "$$" >/dev/null
else
  [[ "$world" == 2 && ${CUDA_VISIBLE_DEVICES:-} == 0,1 && -z "$cpu" && -z "$gpu" ]] || exit 64
fi
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
root="$(pwd -P)"
mkdir -p "$root/runtime"
scratch="$(mktemp -d "$root/runtime/launcher.$arm.XXXXXXXX")"
export HOME="$scratch" TMPDIR="$scratch" XDG_CACHE_HOME="$scratch" MPLCONFIGDIR="$scratch"
export TORCH_HOME="$scratch" TRITON_CACHE_DIR="$scratch" NUMBA_CACHE_DIR="$scratch" CUDA_CACHE_PATH="$scratch"
export PYTHONPATH="$root" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export NUMPY_MADVISE_HUGEPAGE=0
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 LAYERNORM_TYPE=torch NVIDIA_TF32_OVERRIDE=0
unset PYTHONOPTIMIZE
CUDA_VISIBLE_DEVICES="" "$PY" -B preflight.py --expect "$V4_SHA256"
if [[ "$world" == 1 ]]; then
  echo "Run log $scratch/train.log"
  exec "$PY" -B -u "$root/train_ddp.py" "$@" >"$scratch/train.log" 2>&1
fi
exec "$PY" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  "$root/train_ddp.py" "$@"
