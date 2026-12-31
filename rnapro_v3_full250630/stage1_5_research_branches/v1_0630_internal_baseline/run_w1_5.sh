#!/bin/bash
set -euo pipefail
cd /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1
. ops/env.sh
export CUDA_VISIBLE_DEVICES=''
cd "$E"
sha256sum --strict --quiet -c SHA256SUMS
case "${1:-}" in
 cpu)
   test "$#" -eq 1
   "$PY" -B -u run_baseline.py cpu
   ;;
 gpu)
   test "$#" -ge 4
   [[ "$2" =~ ^[01]$ && "$4" =~ ^[a-z0-9_]{1,48}$ ]]
   export CUDA_VISIBLE_DEVICES="$2"
   case "$3" in
     native|conditioned_step0)
       test "$#" -eq 4
       "$PY" -B -u run_baseline.py "$3" --tag "$4"
       ;;
     ema2500|ema3500)
       test "$#" -eq 5
       [[ "$5" =~ ^[0-9a-f]{64}$ ]]
       "$PY" -B -u run_baseline.py "$3" --tag "$4" --checkpoint-sums "$5"
       ;;
     *) echo 'unknown arm' >&2; exit 2 ;;
   esac
   (cd "runs/NON_PRODUCTION_DEBUG_${4}_${3}" && sha256sum --strict --quiet -c SHA256SUMS && sha256sum SHA256SUMS)
   ;;
 compare)
   test "$#" -eq 4
   "$PY" -B compare.py "$2" "$3" "$4"
   (cd "runs/NON_PRODUCTION_DEBUG_compare_${2}_${3}_${4}" && sha256sum --strict --quiet -c SHA256SUMS && sha256sum SHA256SUMS)
   ;;
 *) echo 'usage: bash run_w1_5.sh cpu | gpu DEVICE ARM TAG [CHECKPOINT_SUMS_SHA] | compare NATIVE_TAG OTHER_TAG OTHER_ARM' >&2; exit 2 ;;
esac
