#!/usr/bin/env bash
# Read-only check. All names are relative to the directory owning that manifest.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
cd "$(dirname "$0")/.."
test "$(pwd -P)" = /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1/c_w1_2_15b_a35_pool20
(cd final_013 && sha256sum --strict --quiet -c SHA256SUMS)
sha256sum --strict --quiet -c final_013/MANIFESTS.sha256
n=0
while read -r pin path; do
    (cd "$(dirname "$path")" && sha256sum --strict --quiet -c "$(basename "$path")")
    printf 'PASS %s (%s)\n' "$path" "$(wc -l < "$path")"
    ((n+=1))
done < final_013/MANIFESTS.sha256
test "$n" = 15
/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -I -S -B final_013/audit_receipts.py | cmp - final_013/evidence.json
echo 'PASS 15 manifests, final_013, CPU activation and GPU receipts'
