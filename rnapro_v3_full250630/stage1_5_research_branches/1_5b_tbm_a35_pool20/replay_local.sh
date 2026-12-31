#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="$(pwd -P)"
test "$base" = /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1/c_w1_2_15b_a35_pool20
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset PYTHONSAFEPATH PYTHONOPTIMIZE
v=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_364
echo "96e00af1eda98484c2bdbbf81f01f24802bb301c89ad2aac8eb94b6ab9540657  $v/SHA256SUMS" | sha256sum --strict --quiet -c -
(cd "$v"; sha256sum --strict --quiet -c SHA256SUMS)
(cd pool; sha256sum --strict --quiet -c SHA256SUMS)
mkdir -p .runtime verification
d=$(mktemp -d "$base/.runtime/replay.XXXXXX")
cp "$v/SHA256SUMS" "$d"
while read -r sig name; do
    [[ "$name" =~ ^[a-z0-9A-Z_.]+$ ]]
    cp "$v/$name" "$d/$name"
done < "$v/SHA256SUMS"
cd "$d"
mkdir -p .cache .internal
sha256sum --strict --quiet -c SHA256SUMS
bash replay365.sh "$base/pool/metadata.jsonl"
cmp "$base/pool/metadata.jsonl" poolref365.jsonl
cmp "$base/pool/components.jsonl" components365.jsonl
sha256sum "$base/pool/"{SHA256SUMS,metadata.jsonl,components.jsonl}
# Official self-test is separate. Pass no positional argument to verify365.py for all 10 negative fixtures.
sed -e '/^taskset /d' -e '/^cd /d' replay365.sh > envlocal.sh
. ./envlocal.sh
/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python -B verify365.py
sha256sum --strict --quiet -c SHA256SUMS
echo "PASS isolated official replay and verifier self-check, exact metadata and component graph"
