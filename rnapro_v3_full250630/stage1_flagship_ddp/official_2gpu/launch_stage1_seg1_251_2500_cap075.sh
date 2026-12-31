#!/usr/bin/env bash
# Reproducible launcher for RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL (Segment 1: Steps 251..2,500)
# Approved RNet2 s-only guardrail amendment: warn=0.40, hard_stop=0.75 (resumed from verified ckpt_step_0250)
set -Eeuo pipefail

HUB="${RNAPRO_HUB_DIR:-/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229}"
P0="${HUB}/phase0_full250630"
RUN_ROOT="${P0}/stage1_2gpu_official_20261230"
MIG="${RUN_ROOT}/migration_r250_cap075"
TRAIN_DIR="${RUN_ROOT}/train_stage1_3500_r250_cap075"
ARGV_JSON="${MIG}/argv_seg1_251_2500_cap075.json"
PY="${PROTENIX_PY:-/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python}"

export PROTENIX_ROOT_DIR="${PROTENIX_ROOT_DIR:-/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONHASHSEED=0
export NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LAYERNORM_TYPE=torch
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

test "$(sha256sum "${ARGV_JSON}" | awk '{print $1}')" = "5afe0e31f1f02f3c811d2fee074345cdfd47b53491c4038308aa56ac89df71b0"
taskset -c 0-31 "${PY}" -B "${MIG}/guard385_cap075.py" --argv-json "${ARGV_JSON}" --end 2500

raw_args="$(taskset -c 0-31 "${PY}" - "${ARGV_JSON}" <<'PY'
import json, sys
arr = json.load(open(sys.argv[1]))
sys.stdout.write("\n".join(arr) + "\n")
PY
)"
mapfile -t SEG1_ARGS <<< "${raw_args}"

taskset -c 0-31 "${PY}" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=2 --max-restarts=0 \
  "${P0}/train_rnapro_v3_full250630_ddp_v385.py" "${SEG1_ARGS[@]}" \
  2>&1 | tee "${RUN_ROOT}/seg1_251_2500_cap075.log"
