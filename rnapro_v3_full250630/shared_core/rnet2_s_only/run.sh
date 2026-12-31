#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
. ops/env.sh
cd "$D"
sha256sum --quiet -c SHA256SUMS
cd "$U"
for phase in save resume; do
    "$PY" -u -m torch.distributed.run --nproc_per_node=2 --standalone check_ddp.py "$phase"
done
sha256sum rnet2_s_only_branch.py check_ddp.py run.sh rank{0,1}.pt rank{0,1}_reference.json acceptance.json > SHA256SUMS.tmp
mv SHA256SUMS.tmp SHA256SUMS
sha256sum -c SHA256SUMS
