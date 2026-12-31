"""Phase 0, inference uses the three-column runlist only."""
from pathlib import Path
import csv,sys,shutil
from unittest.mock import patch
OUT=Path(__file__).resolve().parent
TEAM=OUT.parents[2]
IONS=TEAM/'exp/p0_ion_pilot'
BASE=TEAM/'work/a02_preflight'
sys.path.insert(0,str(BASE))
from host05 import *
IDS=['7Q48','7Q6L','7QA2','7SXP','8FYH','8Q4O']
SEEDS=(20261231,20261232,20261233)
RUN=TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'

def sequences():
    assert file_sha(RUN)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
    out={}
    with RUN.open() as h:
        for r in csv.DictReader(h,delimiter='\t'):
            assert hashlib.sha256(r['sequence'].encode()).hexdigest()==r['sha256']
            out[r['id']]=r['sequence']
    return out

def write(p,obj):
    p.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False)+'\n')

def capture_z(net,desc,seed):
    zs=[]
    orig=net.get_pairformer_output
    def keep(*args,**kwargs):
        result=orig(*args,**kwargs)
        zs.append(result[2].clone())
        return result
    with patch.object(net,'get_pairformer_output',keep):
        kw,atoms,meta=capture(net,desc,seed)
    assert len(zs)==1
    return kw,atoms,meta,zs[0]

def save_xyz(p,x,kw,atoms,n=None):
    tok=kw['input_feature_dict']['atom_to_token_idx'].cpu().numpy().astype('int64')[:n]
    pred=x[:,:n].cpu().numpy()
    np.savez(p,xyz=pred,atom_name=atoms.atom_name[:n],token=tok,res_id=atoms.res_id[:n],
             res_name=atoms.res_name[:n],chain_id=atoms.chain_id[:n])
    return geometry(pred,tok,atoms.atom_name[:n])

def read_tape(p):
    with np.load(p,allow_pickle=False) as t:
        return {k:torch.from_numpy(v).cuda() for k,v in t.items()}

def extend(base,count,seed):
    gen=torch.Generator(device='cuda').manual_seed(seed+100000)
    t=base.copy()
    for k in ('eps0','eps'):
        v=t[k]
        q=torch.randn((*v.shape[:-2],2,3),device='cuda',generator=gen)
        t[k]=torch.cat((v,q[...,:count,:]),dim=-2)
    return t

def check_stop():
    if (TEAM/'STOP').exists() or (TEAM/'PAUSE').exists(): raise SystemExit(3)

def seal(folder):
    with (folder/'SHA256SUMS').open('x') as h:
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS':print(file_sha(p),p.name,sep='  ',file=h)

def complete(folder):
    if not (folder/'SHA256SUMS').exists():return False
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,path=line.split('  ',1)
        assert file_sha(folder/path)==digest
    return True

@torch.no_grad()
def run(net,name,seq,seed,element=None,count=0):
    check_stop()
    ref=OUT/name/str(seed)
    output=IONS/name/(element+str(count)) if count else ref
    if complete(output):return
    output.mkdir(parents=True,exist_ok=True)
    desc=describe(name,seq)
    if count: desc['sequences'].append({'ion':{'ion':element,'count':count}})
    write(output/'input.json',[desc])
    net.configs.input_json_path=str(output/'input.json')
    kw,atoms,meta,z=capture_z(net,desc,seed)
    n=len(atoms)-count
    tape=tape_for(kw,seed) if not count else extend(read_tape(ref/'tape.npz'),count,seed)
    assert len(set(atoms.chain_id[:n]))==1 and len(set(atoms.res_id[:n]))==len(seq)
    if count:
        with np.load(ref/'native.npz') as r:
            assert all(np.array_equal(r[k],getattr(atoms,k)[:n]) for k in ['atom_name','res_name','res_id','chain_id'])
        assert all(e.upper()==element for e in atoms.element[n:])
    np.savez(output/'tape.npz',**{k:v.cpu().numpy() for k,v in tape.items()})
    seed_all(seed)
    start=tick()
    if count:
        xyz,_=replay(kw,tape)
    else:
        xyz=net.sample_diffusion(**kw)
    dt=tick()-start
    assert xyz.dtype==torch.float32 and torch.isfinite(xyz).all()
    geom=save_xyz(output/'native.npz',xyz,kw,atoms,n)
    if count:
        np.savez(output/'ions.npz',xyz=xyz[:,n:].cpu().numpy(),element=atoms.element[n:],
                 res_name=atoms.res_name[n:],chain_id=atoms.chain_id[n:])
    if not count and name=='7Q48' and seed==SEEDS[0]:
        for key in ('native.npz','tape.npz'):
            assert file_sha(output/key)==file_sha(BASE/'trial1'/key),key
    from confidence import native_confidence
    conf=native_confidence(net,kw,z,xyz.clone())
    write(output/'conf.json',conf)
    core.check_fp32_deterministic()
    meta.update(id=name,seed=seed,ion=element,count=count,geometry=geom,diffusion_s=dt,
                tape_sha=file_sha(output/'tape.npz'),native_sha=file_sha(output/'native.npz'),
                ranking_score=conf['ranking_score'])
    write(output/'meta.json',meta)
    seal(output)
    print(name,seed,element,count,dt,geom,conf['ranking_score'],flush=True)

@torch.no_grad()
def main():
    seq=sequences()
    net,state,info=load_host(OUT,1)
    for seed in SEEDS:
        for name in IDS:run(net,name,seq[name],seed)
    info['verified_batch']=verify(net,state)
    write(OUT/'batch_meta.json',info)
    for name in ('7Q48','7SXP'):
        ref=OUT/name/str(SEEDS[0])
        dest=IONS/name/'RNA'
        if not dest.exists():shutil.copytree(ref,dest)
        assert complete(dest)
        for element,num in [('K',1),('K',2),('LI',2)]:run(net,name,seq[name],SEEDS[0],element,num)
    info['verified_end']=verify(net,state)
    write(IONS/'pilot_meta.json',info)
    print('DONE',info)

if __name__=='__main__':main()
