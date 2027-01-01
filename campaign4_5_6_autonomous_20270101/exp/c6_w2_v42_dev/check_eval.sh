#!/bin/bash
set -eu
cd "$(dirname "$0")"
while [ "$(wc -l <v42time.tsv)" -lt 157 ]; do
  test ! -e ../../STOP && test ! -e ../../PAUSE && test ! -s v42.err || exit 3
  sleep 3
done
sha256sum --quiet -c candidate_c.sha256
sha256sum --quiet -c inputs.sha256
LC_ALL=C find poses -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > predictions.sha256
test "$(wc -l < predictions.sha256)" -eq 468
sha256sum -c --quiet predictions.sha256
date -u
bash cpu.sh eval/report.py --tag main --jobs 4
date -u
