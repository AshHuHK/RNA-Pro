#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env59.sh"
hostname && nvidia-smi || exit 4
[[ $(hostname) == kk-cpu-2* ]] || exit 4
if ps -eo args|grep -Ei '[t]orchrun|[t]orch.distributed.run|[s]eg1_251_2500_cap075|[n]odeD_stage1_joint_tbm|[t]rain[^ ]*stage[_-]?1|[s]tage[_-]?1[^ ]*train'|grep -v 'bash -c'; then exit 4;fi
used=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits)
pids=$(nvidia-smi --id=1 --query-compute-apps=pid --format=csv,noheader)
[[ $used =~ ^[0-9]+$ && $used -lt 500 && -z "$pids" ]] || exit 4
export CUDA_VISIBLE_DEVICES=1 CUDA_CACHE_PATH="$TMPDIR/cuda" TORCH_HOME="$TMPDIR/torch" TRITON_CACHE_DIR="$TMPDIR/triton"
exec "$PY" -B -u gpu59.py
