#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
. ./runenv.sh
exec 9>"$C/ops/gpu.lock"
flock -n 9
name="$1"; shift
test ! -e "runs/$name" && test ! -e "logs/$name.log" || exit 7
date -u
rc=0
"$PY" -B "$OLD/qa_export_runtime/no_thp.py" -m torch.distributed.run --standalone --nproc_per_node=2 --max-restarts=0 train_stage15a_paired_500.py --name "$name" "$@" >"logs/$name.log" 2>&1 || rc=$?
date -u; echo "$rc" >"logs/$name.exit"; exit "$rc"
