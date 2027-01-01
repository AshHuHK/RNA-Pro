"""Pin execution dependencies for the evaluation. This reads library source and tool executables only."""
import os,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;root=D.parents[2]
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not (D/'SHA256SUMS').exists()
def pin(p):
    with p.open('rb') as f:print(hashlib.file_digest(f,'sha256').hexdigest(),p,sep='  ')
if sys.argv[1]=='eval':
    import numpy,scipy,rdkit,gemmi,pandas
    from allatom import TOOLS
    print([(m.__name__,m.__version__) for m in [numpy,scipy,rdkit,gemmi,pandas]],file=sys.stderr)
    for p in [*sorted((D/'runtime/pb/posebusters').rglob('*.py')),D/'runtime/pb/posebusters/config/dock.yml',
              *[TOOLS/f for f in ['reduce','probe','reduce_wwPDB_het_dict.txt']],
              D.parent/'b06_p0_and_kernel_audit/ccd.json',D.parent/'b12_w1b_audit/ideal_signs.json',D.parent/'lig_b43_review/w0_inputs.tsv',
              D.parent/'lig_b43_review/w0_audit.tsv',D.parents[1]/'exp/lig_a42_audit/candidates.tsv']:pin(p)
elif sys.argv[1]=='lw':
    from lw import V
    import Bio,fr3d,rnapolis.annotator
    from importlib.metadata import version
    print(Bio.__version__,fr3d.__file__,version('rnapolis'),file=sys.stderr)
    for base in [Path(fr3d.__file__).parent,Path(rnapolis.annotator.__file__).parent]:
        assert base.resolve().is_relative_to(V.resolve()) if base.name=='fr3d' else base.resolve()==Path(sys.prefix).resolve()/'lib/python3.11/site-packages/rnapolis'
        for p in sorted(base.rglob('*.py')):pin(p)
else:raise SystemExit(2)
