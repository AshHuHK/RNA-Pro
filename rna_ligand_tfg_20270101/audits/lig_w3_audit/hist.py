"""Apply an unmodified, separately pinned CPU kernel without a reference reader or rankings."""
from pathlib import Path
import os,sys,csv,hashlib,json
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent;T=D.parents[1];E=T/'exp'
W=E/'lig_w1_d4_tfg';B=D.parent/'lig_w0_triage';C=E/'lig_w2_confirm_v1def';U=E/'lig_w2_confirm_v2';I=E/'lig_w2_ion_d2'
INP=[D.parent/'lig_b43_review/w0_inputs.tsv',C/'confirm_inputs.tsv',I/'ion_inputs.tsv']
O=D/'history'
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.cif','.pdb','.ent','.mmcif','.parquet'):raise PermissionError(p)
    if not p.is_relative_to(T):return
    if p in INP or p in (D/'kernel.sha256',B/'lig_eval_core.py',D.parent/'b06_p0_and_kernel_audit/ccd.json',D.parent/'b12_w1b_audit/ideal_signs.json'):return
    if p.parent==D and p.suffix=='.py':return
    if p.is_relative_to(B/'runtime/pb') or p.is_relative_to(D/'runtime') or p.is_relative_to(O):return
    if p.name=='graphs.json' and p.parent in [C,B,E/'lig_w3_xray_v1def']:return
    if p.name=='raw.npz' and any(p.is_relative_to(q) for q in [W/'poses',C/'poses',U/'poses',I/'results']):return
    raise PermissionError(p)
sys.addaudithook(guard)
import chemistry as c
import numpy as np
for row in (D/'kernel.sha256').read_text().splitlines():
    h,f=row.split('  ',1);assert c.sha(D/f)==h
import hpolish_v3_1 as H
def jobs():
    for panel,src in zip(['W0','C4','D2'],INP):
        for r in csv.DictReader(src.open(),delimiter='\t'):
            for m in (['v2','v1def'] if panel!='D2' else ['v2']):
                first=20270101 if panel=='W0' else 20270111
                for seed in range(first,first+3):
                    for arm in (['NoForce'] if panel!='D2' else ['RNA','RNA_MG2']):
                        if panel=='D2':p=I/'results'/r['id']/str(seed)/arm
                        else:
                            home=W if panel=='W0' else (U if m=='v2' else C)
                            p=home/'poses'/m/r['id']/str(seed)/arm
                        dest=O/panel/m/r['id']/str(seed)/arm
                        yield p/'raw.npz',dest,r['seq'],r.get('ccd'),int(arm=='RNA_MG2')*2
def apply(job):
    src,dest,seq,lig,nmg=job
    assert not any((T/q).exists() for q in ('STOP','PAUSE')) and not (D/'SHA256SUMS').exists()
    with np.load(src,allow_pickle=False) as v:z=dict(v)
    x=z['xyz'][0];n=int((z['token']<len(seq)).sum())
    assert n>0 and all(seq[i]==a for i,a in zip(z['token'][:n],z['res_name'][:n]))
    if lig:
        index={k:j+n for j,k in enumerate(z['atom_name'][n:])}
        order=np.array(list(range(n))+[index[k] for k in c.G[lig]['names']]);mol=c.graph(lig)
    else:
        assert len(x)==n+nmg;order=np.arange(len(x));mol=None
    assert np.array_equal(np.sort(order),np.arange(len(x)))
    inv=np.argsort(order)
    tok,names,el=[z[v][order] for v in ('token','atom_name','element')]
    def callback(y):
        atoms={(int(t)+1,str(a)):xyz for t,a,xyz in zip(tok[:n],names[:n],y[:n])}
        v,detail=c.pose(lig,y[n:],atoms,np.empty((0,3),np.float32),seq)
        v.update(lig_stereo=detail['lig_stereo'],lig_ez=detail['lig_ez'])
        return v
    g=H.Geometry(x[order],seq,tok,names,el,c.BOND,c.IDEAL,mol,n_ions=nmg)
    fixed,post,log=H.polish(g,callback if lig else None)
    assert log['raw']['frozen_move']==log['fixed_budget']['frozen_move']==0.
    if nmg:assert np.array_equal(post[-nmg:],x[-nmg:]) and np.array_equal(fixed[-nmg:],x[-nmg:])
    if not lig:assert log['raw']['chem']['pb_pass'] is None and g.m==0
    log.update(raw_sha=c.sha(src),kernel=c.sha(D/'hpolish_v3_1.py'))
    dest.mkdir(parents=True,exist_ok=True)
    for state,y in [('fixed_budget',fixed),('with_rollback',post)]:
        f=dest/(state+'.npz')
        if f.exists():
            with np.load(f,allow_pickle=False) as w:
                assert w['xyz'].tobytes()==y[inv].tobytes()
                assert all((w[k].dtype,w[k].tobytes())==(z[k].dtype,z[k].tobytes()) for k in z if k!='xyz')
        else:
            with f.open('xb') as h:np.savez(h,**dict(z,xyz=y[None,inv]))
        log[state+'_sha']=c.sha(f)
    if log['skipped'] or log['rollback']:assert log['raw_sha']==log['with_rollback_sha']
    f=dest/'polish.json';s=json.dumps(log,sort_keys=True,allow_nan=False,default=lambda v:v.item())
    if f.exists():assert s==f.read_text()
    else:
        with f.open('x') as h:h.write(s)
    return str(dest.relative_to(O)),log['skipped'],log['rollback'],log['why']
if __name__=='__main__':
    j=list(jobs());assert len(j)==90
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,r in enumerate(pool.map(apply,j),1):print(i,*r,flush=True)
