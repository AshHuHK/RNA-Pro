import csv,os,json,hashlib,sys,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
W=D.parent
T=W.parents[1]
P=W/'pkg_hpolish_rna'
A=T/'audits/lig_w0_triage'
R=W/'score/reports/a48'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.dont_write_bytecode
assert Path(tempfile.gettempdir())==D/'runtime'
def check():
    if any((T/q).exists() for q in ('PAUSE','STOP')):raise SystemExit(3)
check()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def tsv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def base(r):return dict(base=r['base'],target=r['target'],seed=r['seed'],id=r['id'],rank=int(r['w0_rank']),top1=r['native_top1']=='True')
def folder(r,v):return W/'integration'/v/r['base']/r['target']/r['seed']
assert sha(W/'score/w0.tsv')=='3b4f830bfee9d47ba604a9c6531610b324102dd48cd90fd1080ecdfcfb85bd47'
assert sha(R/'poses.tsv')=='ab6de3e6ac9401da8a4c70af1be5e93a046e6f9a40d7024a0a2ab9f26c343649'
rows=read(W/'score/w0.tsv')
scores={(r['id'],r['version']):r for r in read(R/'poses.tsv')}
assert len(rows)==48 and len(scores)==144
for r in rows:
    for v in ('raw','v31','v4_a'):
        m=scores[r['id'],v]
        assert base(r)==base(m) and m['raw_sha']==r['raw_sha'] and m['probe_ok']=='True'
