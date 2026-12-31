#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
. ops/env.sh
P="$HUB/phase0_full250630"
f="$1"
[[ "$f" = 1 || "$f" = 2 ]]
R="$C/rfm_v4_runs"
OUT="$R/fold$f"
exec 9>"$R/fold$f.lock"
flock -n 9 || exit 93
test ! -e "$OUT/updates.jsonl" || exit 94
mkdir -p "$OUT"
echo $$ >"$R/fold$f.launcher"
sha256sum --strict --quiet -c "$R/inputs.sha256"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$((f-1))
date -u
"$PY" "$P/train_rfm_v4_nomsa.py" --manifest "$P/rfm_v4_manifests_8515/v4_fold${f}_train.jsonl" --feat-index "$P/rfm_v4_features_delta/feature_index_v4_nomsa.json" --steps 14000 --grid 3500 7000 10500 14000 --seed "$((20261231+f))" --out "$OUT" &
pid=$!
echo $pid >"$R/fold$f.pid"
rc=0
wait "$pid" || rc=$?
echo "$rc" >"$R/fold$f.exit"
date -u
if [[ "$rc" == 0 ]]; then "$PY" -B "$R/finish.py" "$f"; fi
exit "$rc"
