#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export R=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh
export WORK="$R/group_sync_20261218/work_codex2" HUB=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229
export O363="$WORK/phase0_362" FZ="$WORK/phase0_348/freeze01" PROD="$HUB/phase0_full250630" O357="$WORK/phase0_356" O347="$WORK/phase0_346" O351="$WORK/phase0_350" O353="$WORK/phase0_352"
export TB="$FZ/tbm" N="$O363/freeze02_3500" TS="$PROD/train_rnapro_v3_full250630_ddp.py" BR="$R/work_protenix_v1_0630_20261226/v2_clean/core/v2_bridge.py"
export HOME="$PWD" TMPDIR="$PWD/.internal" XDG_CACHE_HOME="$PWD/.cache"
unset PYTHONPATH
sha256sum --quiet -c SHA256SUMS
taskset -c 128-223 /inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B verify365.py "${1:-poolref365.jsonl}"

