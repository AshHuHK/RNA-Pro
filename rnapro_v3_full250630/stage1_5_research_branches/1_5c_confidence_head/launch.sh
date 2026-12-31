#!/usr/bin/env bash
# Call from nodeC_wave1 only after the leader has assigned devices.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
. ops/env.sh
cd "$CF"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || { echo "Set CUDA_VISIBLE_DEVICES after GPU allocation" >&2; exit 2; }
sha256sum --strict --quiet -c SHA256SUMS
mode=${1:?dry, resume, bench or rescore}
out=${2:?fresh local output directory name}
name_ok() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; }
name_ok "$out" && [[ ! -e "$out" && ! -e "$out.log" && ! -e "$out.check.json" ]] || { echo "Refuse to overwrite an output" >&2; exit 2; }
set -o noclobber
case "$mode" in
dry|resume)
  [[ "$CUDA_VISIBLE_DEVICES" == "0,1" || "$CUDA_VISIBLE_DEVICES" == "1,0" ]]
  steps=${3:?steps, 3 to 5}
  [[ "$steps" =~ ^[345]$ ]]
  more=()
  compare=()
  if [[ "$mode" == "resume" ]]; then
    source_run=${4:?original directory}
    pin=${5:?SHA256 of head_0002.pt}
    name_ok "$source_run"
    [[ -d "$source_run" && ! -L "$source_run" && "$pin" =~ ^[0-9a-f]{64}$ ]]
    more+=(--resume "$source_run/head_0002.pt" --resume-sha "$pin")
    if [[ -e "$source_run/report.json" ]]; then
      compare+=(--against "$source_run")
    fi
  fi
  "$PY" -B -u -m torch.distributed.run --standalone --nproc_per_node=2 --max-restarts=0 \
     train_stage15c_confidence_c1.py --mode native-dryrun --steps "$steps" --out "$out" --workers 2 "${more[@]}" >"$out.log" 2>&1
  CUDA_VISIBLE_DEVICES='' "$PY" -B verify_run.py "$out" "${compare[@]}" >"$out.check.json"
  cat "$out.check.json"
  ;;
bench|rescore)
  [[ "$CUDA_VISIBLE_DEVICES" =~ ^[01]$ ]]
  if [[ "$mode" == "bench" ]]; then
    "$PY" -B -u eval_stage15c_4arms.py bank --bench-rnp --out "$out" >"$out.log" 2>&1
  else
    bank=${3:?bank directory}
    pin=${4:?bank.json SHA256}
    run=${5:?dry run directory}
    headpin=${6:?terminal head SHA256}
    steps=${7:?dry run endpoint 3 to 5}
    name_ok "$bank"
    name_ok "$run"
    [[ "$steps" =~ ^[345]$ && "$pin" =~ ^[0-9a-f]{64}$ && "$headpin" =~ ^[0-9a-f]{64}$ ]]
    "$PY" -B -u eval_stage15c_4arms.py rescore --bench-rnp --out "$out" --bank "$bank" --bank-sha "$pin" \
       --sidecar "$run/head_000$steps.pt" --sidecar-sha "$headpin" >"$out.log" 2>&1
  fi
  CUDA_VISIBLE_DEVICES='' "$PY" -B verify_eval.py "$out" >"$out.check.json"
  cat "$out.check.json"
  ;;
*) echo 'dry, resume, bench or rescore' >&2; exit 2 ;;
esac
sha256sum -- "$out/SHA256SUMS" "$out.log" "$out.check.json"
