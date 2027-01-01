"""Prediction only. No reference or scores, labels only used for file addressing."""
from pathlib import Path as P
import sys,csv,time,os,hashlib,argparse
from concurrent.futures import ProcessPoolExecutor
D=P(__file__).resolve().parent;T=D.parents[1]
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
ap=argparse.ArgumentParser()
ap.add_argument('--modes',nargs='+',default=['v4_allh','v42_allh','v42_rnp'])
ap.add_argument('--root',type=P,default=P('.'))
ap.add_argument('--panel',choices=['rnp','w0'])
ap.add_argument('--top',action='store_true')
ap.add_argument('--jobs',type=int,default=6)
ap.add_argument('--package',type=P,default=D/'pkg_hpolish_rna_v020')
args=ap.parse_args()
sys.path[:0]=[str(args.package),str(T/'audits/lig_w0_triage/runtime/pb')]
from hpolish_rna import polish_bytes
from hpolish_rna.polish import encode_json
from hpolish_rna.cif_io import parse_cif
def run(item):
    row,mode=item
    assert not any((T/f).exists() for f in ('STOP','PAUSE'))
    buf=(T/row['raw']).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==row['sha256']
    out=args.root/'poses'/mode/row['base']/row['target']/row['seed']
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    b,r=polish_bytes(buf,mode=mode,pb='on',probe='off',device='cpu')
    dt=time.perf_counter()-start
    (out/'polished.cif').write_bytes(b)
    (out/'receipt.json').write_bytes(encode_json(r))
    assert not r.get('error'),(row['raw'],mode,r.get('error'))
    assert r['input_sha256']==row['sha256'] and r['output_sha256']==hashlib.sha256(b).hexdigest()
    if r['status']!='accepted':assert b==buf
    s=parse_cif(buf);q=parse_cif(b)
    assert s.n_protein==q.n_protein and s.xyz.shape==q.xyz.shape
    if mode=='v4_allh' and row['panel']=='w0':assert b==(T/row['raw']).with_name('polished.cif').read_bytes()
    return [row[k] for k in ('panel','base','target','seed','rank')]+[mode,'%.6f'%dt,r['status'],','.join(r['reasons']),int(r['after']['safe']),r['output_sha256']]
if __name__=='__main__':
    print('panel','base','target','seed','rank','mode','seconds','status','reasons','safe','sha256',sep='\t')
    rows=list(csv.DictReader(open('manifest.tsv'),delimiter='\t'))
    assert len(rows)==78
    items=[(r,m) for r in rows if (not args.panel or args.panel==r['panel']) and (not args.top or r['rank']=='1') for m in args.modes]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(run,items):print(*row,sep='\t',flush=True)
