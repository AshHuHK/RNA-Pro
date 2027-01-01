#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
test ! -e dist
sha256sum --quiet -c candidate_c.sha256
py=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 TMPDIR="$PWD/runtime" HOME="$PWD/runtime"
export XDG_CACHE_HOME="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl" PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
export SOURCE_DATE_EPOCH=1798761600
unset PYTHONPATH
stage=$(mktemp -d "$TMPDIR/wheel.XXXXXX")
pkg=pkg_hpolish_rna_v020
(
 cd "$pkg"
 test ! -e SHA256SUMS
 LC_ALL=C find . -type f ! -name SHA256SUMS -print0|LC_ALL=C sort -z|xargs -0 sha256sum > SHA256SUMS
 sha256sum --quiet -c SHA256SUMS
)
mkdir dist
"$py" -B - <<'PY'
from pathlib import Path as P
import zipfile
root=P('pkg_hpolish_rna_v020')
with zipfile.ZipFile('dist/hpolish_rna-0.2.0-src.zip','x',compression=zipfile.ZIP_DEFLATED) as out:
    for path in sorted(root.rglob('*')):
        if path.is_file():out.write(path)
PY
cp -r "$pkg" "$stage/source"
"$py" -m pip wheel --no-build-isolation --no-deps --no-index --no-cache-dir "$stage/source" --wheel-dir dist
"$py" -m pip install --no-deps --no-index --no-cache-dir --target "$stage/installed" dist/*.whl
export PYTHONPATH="$stage/installed:$PWD/../../audits/lig_w0_triage/runtime/pb"
"$py" -B - <<'PY'
import hpolish_rna as hp
from pathlib import Path as P
import hashlib,os
assert hp.__version__=='0.2.0'
p=P(hp.__file__).parent
assert p.parent.name=='installed'
for f in P('pkg_hpolish_rna_v020/hpolish_rna').rglob('*'):
    if f.is_file():assert f.read_bytes()==(p/f.relative_to('pkg_hpolish_rna_v020/hpolish_rna')).read_bytes()
print('installed code and data match')
PY
sha256sum "$pkg"/SHA256SUMS dist/* > distribution.sha256
sha256sum --quiet -c distribution.sha256
date -u
mkdir installed_cli
cd installed_cli
r=../../hp3_w2_foldbench_v1def/results
w=../../hp3_w1_dev/integration/v4_a
printf 'id\tinput\nlig\t%s/v2/7EOI/20270101/raw.cif\nrnp\t%s/fb04/20270203/raw.cif\nbroken\t%s/fb07/20270203/raw.cif\n' "$w" "$r" "$r" >manifest.tsv
for f in off on; do
  mode=v42_allh
  if [[ "$f" == on ]];then mode=v42_rnp;fi
  rc=0
  "$py" -m hpolish_rna batch --manifest manifest.tsv --out-dir "$f" --rnp-sidechain "$f" --pb on >"$f.log" || rc=$?
  test "$rc" == 1
  while read -r id casepath; do
    d="../poses/$mode/$casepath"
    cmp "$f/$id.cif" "$d/polished.cif"
    cmp "$f/$id.json" "$d/receipt.json"
    echo "$id $mode exact"
  done <<'CASES'
lig v2/7EOI/20270101
rnp v1def/fb04/20270203
broken v1def/fb07/20270203
CASES
done
cmp on/broken.cif "$r/fb07/20270203/raw.cif"
grep -q RNA_LINK_BROKEN on/broken.json
grep -q '"status": "accepted"' on/rnp.json
"$py" -m hpolish_rna polish --in "$r/fb04/20270203/raw.cif" --mode v42_rnp --pb on --out by_mode.cif --audit-json by_mode.json >by_mode.log
cmp on/rnp.cif by_mode.cif
cmp on/rnp.json by_mode.json
echo 'PASS wheel CLI, batch, CPU exact replays, alias, PB, accepted and byte-identical rollback'
