#!/bin/bash
# Only reads signed Node C deliverables. Does not launch a model or touch any upstream dataset.
set -euo pipefail
cd "$(dirname "$0")"
. ops/env.sh
export CUDA_VISIBLE_DEVICES=''
verify_wave1_manifest() {
    local cwd="$1" list="${2:-SHA256SUMS}"
    (cd "$cwd"; sha256sum --strict --quiet -c "$list")
    printf 'PASS %s/%s\n' "${cwd#"$C"/}" "$list"
}
verify_wave1_manifest "$C"
for leaf in ops/preflight ops/a35_check "$A" "$A/data" "$CF" "$CF/coverage" "$CF/dry01" "$CF/restore01" "$CF/bank01" "$CF/arms01" "$S" "$S/cpu" "$S/gpu" "$E"; do
    verify_wave1_manifest "$leaf"
done
verify_wave1_manifest "$A" first_pass/SHA256SUMS
verify_wave1_manifest "$A" DATES_SHA256SUMS
for run in probes_a smoke512_a smoke640_a; do
    verify_wave1_manifest "$A/runs/$run"
done
verify_wave1_manifest "$CF" TRAIN_SHA256SUMS
verify_wave1_manifest "$CF" EVAL_SHA256SUMS
verify_wave1_manifest "$E" GPU_SHA256SUMS
for run in w1a_native w1a_conditioned_step0 compare_w1a_w1a_conditioned_step0;do
    verify_wave1_manifest "$E/runs/NON_PRODUCTION_DEBUG_$run"
done
case "${1:-}" in
    --receipts)
        verify_wave1_manifest "$TB/final_013"
        verify_wave1_manifest "$TB" final_013/MANIFESTS.sha256
        echo 'Checked receipts. To rehash all checkpoint states and 1.5B packed data, omit --receipts.'
        ;;
    '')
        bash "$TB/final_013/verify_all.sh"
        for file in probes_a/checkpoint_0004 smoke512_a/checkpoint_0002 smoke640_a/checkpoint_0002;do
            verify_wave1_manifest "$A/runs/$file"
        done
        echo 'PASS all Wave-1 manifests including 1.5A checkpoint state files'
        ;;
    *) exit 64 ;;
esac
