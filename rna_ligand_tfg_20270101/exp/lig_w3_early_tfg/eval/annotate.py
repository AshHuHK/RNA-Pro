"""Run the locked dual annotator via its Python API, under its original CPU environment."""
import contextlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(os.environ['TMPDIR'])==HERE/'runtime'
A = HERE.parents[2]/'audits/lig_w0_triage'
sys.path.insert(0, str(A))
with contextlib.redirect_stdout(sys.stderr):
    import lw
assert Path(lw.__file__).resolve() == A/'lw.py'
for line in sys.stdin:
    obj = json.loads(line)
    with contextlib.redirect_stdout(sys.stderr):
        out = lw.annotate(obj)
    print(json.dumps(dict(id=obj['id'], **out), sort_keys=True, allow_nan=False), flush=True)
