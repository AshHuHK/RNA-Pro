"""Predictor-only adapter. No reference, no score, no rank and no Oracle label access."""
import os,sys,shutil,json,csv,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
T=D.parents[1]
UP=T/'audits'
B=UP/'lig_w0_triage'
W=[D.parent/('lig_w0_'+m) for m in ('v2','v1def')]
INP=UP/'lig_b43_review/w0_inputs.tsv'
def guard(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.cif','.mmcif','.pdb','.ent','.parquet'):raise PermissionError(p)
    if not p.is_relative_to(T):return
    if p in (INP,B/'graphs.json',B/'lig_eval_core.py',UP/'b06_p0_and_kernel_audit/ccd.json',
              UP/'b12_w1b_audit/ideal_signs.json'):return
    if p.is_relative_to(B/'runtime/pb'):return
    if any(p.is_relative_to(w/'results') and p.name in ('raw.npz','meta.json') for w in W):return
    if any(p==w/'SHA256SUMS' for w in W):return
    if p in (D/'PLAN.md',D/'cpu.sh'):return
    if p.parent==D and p.suffix in ('.py','.sha256'):return
    if p.is_relative_to(D/'runtime') or p.is_relative_to(D/'poses'):return
    raise PermissionError(p)
sys.addaudithook(guard)
import blind_chem as c
import numpy as np
from hpolish_v3 import Geometry,polish
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
for f in ['upstream.sha256','polish.sha256','plan.sha256']:
    for line in (D/f).read_text().splitlines():
        h,path=line.split('  ',1)
        assert c.sha(D/path)==h
items=list(csv.DictReader(INP.open(),delimiter='\t'))
assert len(items)==8
roster={r['id']:r for r in items}
def write_xyz(p,q,z):
    with p.open('xb') as f:np.savez(f,**{**q,'xyz':z[None]})
def single(path):
    assert not any((T/f).exists() for f in ('STOP','PAUSE'))
    model,key,seed,arm=path.relative_to(D/'poses').parts
    seq=roster[key]['seq'];lig=roster[key]['ccd']
    orig=D.parent/('lig_w0_'+model)/'results'/key/seed/'L0'
    if arm=='NoForce' and not path.exists():
        path.mkdir(parents=True)
        shutil.copyfile(orig/'raw.npz',path/'raw.npz')
    src=path/'raw.npz'
    ref=c.load(orig/'meta.json')
    assert ref['raw_sha']==c.sha(orig/'raw.npz') and not ref['n_mg']
    if arm=='NoForce':assert c.sha(src)==ref['raw_sha']
    else:
        meta=c.load(path/'meta.json')
        assert meta['raw_sha']==c.sha(src) and meta['tape_sha']==ref['tape_sha']
    with np.load(src,allow_pickle=False) as z:q=dict(z)
    for k,h in ref['atoms_sha'].items():assert hashlib.sha256(q[k].tobytes()).hexdigest()==h
    assert q['xyz'].shape==(1,ref['atoms'],3)
    r=ref['n_rna'];idx={a:r+j for j,a in enumerate(q['atom_name'][r:])}
    order=np.array(list(range(r))+[idx[a] for a in c.G[lig]['names']])
    inv=np.argsort(order)
    tok,at,el=[q[k][order] for k in ('token','atom_name','element')]
    def chem(x):
        RNA={(int(i)+1,str(a)):p for i,a,p in zip(tok[:r],at[:r],x[:r],strict=True)}
        res,detail=c.pose(lig,x[r:],RNA,np.empty((0,3),np.float32),seq)
        res.update(lig_stereo=detail['lig_stereo'],lig_ez=detail['lig_ez'])
        return res
    g=Geometry(q['xyz'][0,order],seq,tok,at,el,c.BOND,c.IDEAL,c.graph(lig))
    x,y,info=polish(g,chem)
    info['raw_sha']=c.sha(src)
    for f,u in [('fixed_budget',x),('with_rollback',y)]:
        p=path/(f+'.npz')
        if np.array_equal(q['xyz'][0],u[inv]):shutil.copyfile(src,p)
        else:write_xyz(p,q,u[inv])
        info[f+'_sha']=c.sha(p)
    assert not (info['skipped'] or info['rollback']) or info['with_rollback_sha']==info['raw_sha']
    out=path/'polish.json'
    text=json.dumps(info,sort_keys=True,allow_nan=False,default=lambda a:a.item())
    if out.exists():assert out.read_text()==text
    else:
        tmp=out.with_suffix('.partial')
        tmp.write_text(text)
        tmp.rename(out)
    return [model,key,seed,arm,info['skipped'],info['rollback'],info['why'],info['raw']['nb20'],info['fixed_budget']['nb20']]
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('native','oracle','test')
    if mode=='oracle':
        paths=sorted(p.parent for p in (D/'poses').glob('v2/*/*/Diag_*/meta.json'))
    else:
        paths=[D/'poses'/m/k/str(s)/'NoForce' for m in ('v2','v1def') for k in roster for s in range(20270101,20270104)]
        if mode=='test':paths=paths[:1]
    paths=[p for p in paths if not (p/'polish.json').exists()]
    print('pending',len(paths))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(single,paths):print(*row,flush=True)
