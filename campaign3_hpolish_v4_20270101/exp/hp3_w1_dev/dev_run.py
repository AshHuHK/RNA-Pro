"""W0 prediction-only adapter. No score or reference access."""
from pathlib import Path
import csv,os,json,sys,hashlib,shutil,time
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
TEAM=D.parents[1];B=TEAM/'audits/lig_w0_triage';M=D/'pkg_hpolish_rna'
INPUT=TEAM/'audits/lig_b43_review/w0_inputs.tsv'
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.cif','.mmcif','.pdb','.ent','.parquet'):raise PermissionError(p)
    if not p.is_relative_to(TEAM):return
    if p in (INPUT,B/'graphs.json',B/'lig_eval_core.py',TEAM/'audits/b06_p0_and_kernel_audit/ccd.json',TEAM/'audits/b12_w1b_audit/ideal_signs.json',B/'ranking.json'):return
    if p.is_relative_to(B/'runtime/pb'):return
    for src in ('lig_w0_v2','lig_w0_v1def'):
        if p.is_relative_to(D.parent/src/'results') and p.parent.name=='L0' and p.name in ('raw.npz','meta.json'):return
    if p.is_relative_to(M/'hpolish_rna') or p.is_relative_to(D/'runtime') or p.is_relative_to(D/'poses'):return
    if p.parent==D and p.suffix in ('.py','.sha256'):return
    raise PermissionError(p)
sys.addaudithook(guard)
sys.path.insert(0,str(M))
import torch,numpy as np
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
import blind_chem as c
from hpolish_rna import energy_v31 as v31
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
assert c.sha(INPUT)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
roster={r['id']:r for r in csv.DictReader(INPUT.open(),delimiter='\t')}
version=sys.argv[1]
if version=='v31':kernel=v31
else:
    assert version.startswith('v4_') and version.replace('_','').isalnum()
    from hpolish_rna import energy_v4_riding_h as kernel
source=Path(kernel.__file__)
fingerprint=c.sha(source)
def run(row):
    assert not any((TEAM/f).exists() for f in ('STOP','PAUSE'))
    a=time.monotonic()
    model,k,seed,rank=row
    path=D/'poses'/version/model/k/seed
    orig=D.parent/('lig_w0_'+model)/'results'/k/seed/'L0'
    src=orig/'raw.npz'; meta=c.load(orig/'meta.json')
    assert c.sha(src)==meta['raw_sha'] and not meta['n_mg']
    assert c.sha(source)==fingerprint
    seq=roster[k]['seq'];lig=roster[k]['ccd']
    with np.load(src,allow_pickle=False) as z:q=dict(z)
    r=meta['n_rna']
    index={n:r+i for i,n in enumerate(q['atom_name'][r:])}
    order=np.asarray(list(range(r))+[index[n] for n in c.G[lig]['names']])
    inv=np.argsort(order)
    token,names,el=(q[t][order] for t in ('token','atom_name','element'))
    def chemical(xyz):
        rna={(int(i)+1,str(n)):v for i,n,v in zip(token[:r],names[:r],xyz[:r])}
        result,details=c.pose(lig,xyz[r:],rna,np.empty((0,3),np.float32),seq)
        result.update(lig_stereo=details['lig_stereo'],lig_ez=details['lig_ez'])
        return result
    g=kernel.Geometry(q['xyz'][0,order],seq,token,names,el,c.BOND,c.IDEAL,c.graph(lig))
    x,y,info=kernel.polish(g,chemical)
    info.update(raw_sha=meta['raw_sha'],code_sha=fingerprint)
    path.mkdir(exist_ok=True,parents=True)
    for tag,u in [('fixed_budget',x),('with_rollback',y)]:
        f=path/(tag+'.npz')
        v=u[inv][None]
        if f.exists():
            with np.load(f,allow_pickle=False) as z:assert z['xyz'].tobytes()==v.tobytes()
        elif v.tobytes()==q['xyz'].tobytes():shutil.copyfile(src,f)
        else:np.savez(f,**{**q,'xyz':v})
        info[tag+'_sha']=c.sha(f)
    if info['rollback'] or info['skipped']:assert info['with_rollback_sha']==meta['raw_sha']
    p=path/'polish.json'
    text=json.dumps(info,sort_keys=True,allow_nan=False,default=lambda x:x.item())
    if p.exists():assert p.read_text()==text
    else:p.write_text(text)
    return *row,round(time.monotonic()-a,2),info['skipped'],info['rollback'],info['why']
if __name__=='__main__':
    tasks=sorted([(r['base'],r['target'],str(r['seed']),r['rank']) for r in c.load(B/'ranking.json') if r['arm']=='L0'],key=lambda q:(q[-1],q))
    assert len(tasks)==48
    print(version,fingerprint,flush=True)
    if 'top' in sys.argv:tasks=tasks[:16]
    if 'rest' in sys.argv:tasks=tasks[16:]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for q in pool.map(run,tasks):print(*q,flush=True)
    print("DONE",len(tasks),flush=True)
