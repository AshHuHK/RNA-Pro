#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
phase=$1
out=$2
[[ "$phase" =~ ^[ab]$ && "$out" =~ ^[a-zA-Z0-9_]+$ ]]
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
sha256sum --quiet -c frozen.sha256
sha256sum --quiet -c inputs.sha256
if [[ "$phase" == a ]]; then mkdir "$out"; else
  sha256sum --quiet -c "$out/phase_a.sha256"
  test -s "$out/a/summary.json"
fi
export LC_ALL=C
printf '%s\n' w0{1..8} | xargs -P 5 -n 1 bash -c 'bash cpu.sh oracle_runner.py "$0" "$2" "$1" >"$1/$0$2.log" 2>&1' "$phase" "$out"
awk 'FNR==1&&NR!=1{next}1' "$out"/"$phase"w0?.tsv >"$out/p0$phase.tsv"
cat "$out"/"$phase"w0?.sources|sort -u >"$out/$phase.inputs"
sha256sum --quiet -c "$out/$phase.inputs"
bash cpu.sh adjudicate.py "$out" "$out/$phase" "$phase" >"$out/$phase.summary.log" 2>&1
sha256sum --quiet -c frozen.sha256
sha256sum --quiet -c inputs.sha256
sha256sum "$out"/"$phase"w0?.* "$out/p0$phase.tsv" "$out/$phase"/* "$out/$phase.inputs" "$out/$phase.summary.log" >"$out/phase_$phase.sha256"
sha256sum --quiet -c "$out/phase_$phase.sha256"
wc -l "$out/p0$phase.tsv"
sha256sum "$out/p0$phase.tsv" "$out/phase_$phase.sha256"
