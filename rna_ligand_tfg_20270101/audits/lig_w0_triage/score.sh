#!/usr/bin/env bash
# From this independent CPU directory, after both inference artifacts are sealed.
set -euo pipefail
cd "$(dirname "$0")"
test ! -e SHA256SUMS
for m in methods.sha256 deps_lw.sha256 deps_eval.sha256 wheel.sha256; do sha256sum --quiet -c "$m"; done
case "$1" in
lock) bash cpu.sh lock.py --lock ;;
annotate)
   test ! -e annotations.jsonl
   bash cpu.sh evaluate.py dump_lw | bash annotate.sh lw.py >annotations.jsonl
   test "$(wc -l < annotations.jsonl)" -eq 104 ;;
measure) bash cpu.sh evaluate.py measure ;;
repeat) bash cpu.sh evaluate.py repeat ;;
summarize)
   bash cpu.sh evaluate.py merge
   bash cpu.sh summarize.py ;;
*) exit 1 ;;
esac
