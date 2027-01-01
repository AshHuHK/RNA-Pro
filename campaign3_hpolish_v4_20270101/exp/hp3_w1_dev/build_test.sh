#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
py=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 TMPDIR="$PWD/runtime" HOME="$PWD/runtime"
export XDG_CACHE_HOME="$TMPDIR" MPLCONFIGDIR="$TMPDIR/mpl" PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
stage=$(mktemp -d "$TMPDIR/wheel.XXXXXX")
cp -r pkg_hpolish_rna "$stage/source"
"$py" -m pip wheel --no-build-isolation --no-deps --no-index --no-cache-dir "$stage/source" --wheel-dir dist
"$py" -m pip install --no-deps --no-index --no-cache-dir --target "$stage/installed" dist/*.whl
export PYTHONPATH="$stage/installed:$PWD/../../audits/lig_w0_triage/runtime/pb"
export HPOLISH_PROBE_DIR=$(dirname "$(awk '/validation_tools\/probe$/{print $2;exit}' ../../audits/lig_w0_triage/deps_eval.sha256)")
mkdir -p installed_cli
cd installed_cli
p=../integration/v4_a/v2/7EOI/20270101
"$py" -m hpolish_rna polish --mode v4_allh --pb on --in "$p/raw.cif" --out y.cif --audit-json y.json >y.log
cmp y.cif "$p/polished.cif"
cmp y.json "$p/receipt.json"
"$py" -m hpolish_rna audit --cif y.cif --pb on --probe on --ref "$p/raw.cif" >audit.json
rc=0
"$py" -m hpolish_rna polish --in "$p/raw.cif" --out z.cif --mode v4_allh --pb on --probe on --audit-json z.json >z.log || rc=$?
test "$rc" == 1
cmp z.cif "$p/raw.cif"
grep -q PROBE_REGRESSION z.json
printf 'id\tinput\nexample\t%s/raw.cif\n' "$p" >manifest.tsv
"$py" -m hpolish_rna batch --manifest manifest.tsv --out-dir batch --mode v4_allh --pb on >batch.log
cmp batch/example.cif y.cif
cmp batch/example.json y.json
echo 'PASS installed wheel, polish, receipt, audit, real single-case Probe veto and batch'
