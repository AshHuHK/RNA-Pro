#!/usr/bin/env bash
# For the leader-assigned two-H800 window only. This entry never starts a 500-step run.
set -euo pipefail
. "$(dirname "$0")/env15b.sh"
name="${1:-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$name" =~ ^[a-zA-Z0-9_]+$ ]] && [[ ! -e "runs/$name" && ! -e "logs/$name.log" ]] || exit 7
sha256sum --strict --quiet -c SHA256SUMS
exec 9<../ops/gpu.lock
flock -n 9 || { echo "Node C GPU lock already held"; exit 75; }
mkdir -p logs runs
export CUDA_VISIBLE_DEVICES=0,1
rc=0
echo "Start $name $(date -u +%FT%TZ)"
"$PY" -B -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 train_stage15b_tbm_3arms.py \
    --name "$name" --smoke --schedule-sha 19fe7aafe7a98e5ff1c98ee445856557ad9052ad3d4c4420c8835751e02aa73d >"logs/$name.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"logs/$name.exit"
echo "Exit $rc $name $(date -u +%FT%TZ)"
if (( rc==0 )); then
    (cd "runs/$name"; sha256sum --strict --quiet -c SHA256SUMS && sha256sum SHA256SUMS)
fi
(cd logs; sha256sum "$name.log" "$name.exit" > "$name.SHA256SUMS"; sha256sum --strict --quiet -c "$name.SHA256SUMS")
exit "$rc"
