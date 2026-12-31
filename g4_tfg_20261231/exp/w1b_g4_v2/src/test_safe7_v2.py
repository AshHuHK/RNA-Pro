"""CPU-only static test. Reapply HpolishV2 to saved v1 endpoints, no denoising."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,json,hashlib
import numpy as np
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']==''
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[2]
EXP=TEAM/'exp'
sys.path.insert(0,str(EXP/'w1_pilot/src'))
sys.path.insert(0,str(TEAM/'audits/b06_p0_and_kernel_audit'))
import safe7_v2 as s, allatom
allatom.D=HERE.parent/'cpu'
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
def read(p):
    checks={v:k for k,v in [line.split('  ',1) for line in (p.parent/'SHA256SUMS').read_text().splitlines()]}
    assert hashlib.sha256(p.read_bytes()).hexdigest()==checks[p.name]
    with np.load(p,allow_pickle=False) as f:return dict(f)
ion=EXP/'w1_ion_multi/7SXP/20261231/K2'
t=read(ion/'tape.npz')['schedule']
steps=int((t[:-1]*np.where(t[1:]>1.,np.float32(1.8),np.float32(1.))<1.2).sum())
def case(folder):
    data=read(folder/'polished.npz')
    ids=data['token'].tolist()
    seq=''.join(b for _,b in sorted(dict(zip(ids,data['res_name'])).items()))
    keys=list(zip(ids,data['atom_name']))
    def probe(x):
        return allatom.assess_probe(dict(zip(keys,x[0].numpy())),seq)['clashscore']
    atom=SimpleNamespace(**{k:data[k].tolist() for k in ('atom_name','res_name','chain_id')})
    x=torch.from_numpy(data['xyz'])
    if folder==ion:
        ions=read(folder/'polished_ions.npz')
        atom.atom_name.extend(ions['element'])
        atom.res_name.extend(ions['res_name'])
        atom.chain_id.extend(ions['chain_id'])
        ids+=list(range(len(seq),len(seq)+2))
        x=torch.cat([x,torch.from_numpy(ions['xyz'])],1)
    kw=dict(input_feature_dict=dict(atom_to_token_idx=torch.tensor(ids)),s_inputs=torch.zeros(1))
    a=s.topology(kw,atom,seq)
    def stats(z):
        out=s.safety(z,a)
        return {k:out[k] for k in ('all_clash_lt20','ccd_bond_outliers','c1_chirality_nonpos','o3p_lt13','o3p_gt2','all_safety_ok')}
    y=x.clone()
    rolls=0
    for j in range(steps):
        y,log=s.polish(y,a)
        rolls+=log['rollbacks']
        if j==0:
            assert torch.equal(y,s.polish(x,a)[0])
    assert not (s._bad(y[0],a)&~s._bad(x[0],a)).any()
    r=dict(name=str(folder.relative_to(EXP)),before=stats(x),after=stats(y),rollbacks=rolls,
           rms=float((y-x).square().sum(-1).mean().sqrt()),probe=[probe(x),probe(y)])
    if folder in focal:
        u=torch.from_numpy(read(folder/'raw.npz')['xyz'])
        if folder==ion:u=torch.cat((u,torch.from_numpy(read(folder/'raw_ions.npz')['xyz'])),1)
        v=u.clone()
        for j in range(steps):v,_=s.polish(v,a)
        r.update(raw=stats(u),raw_fixed=stats(v),raw_probe=[probe(u),probe(v)])
    return r

if __name__=='__main__':
    base=EXP/'w1_pilot/results'
    focal=[base/'7Q48/20261231/Arm2_G4Dir_b14',base/'7SXP/20261231/Arm_RepairOnly_b00',ion,base/'8FYH/20261231/Arm_RepairOnly_b00']
    all_folders=[p.parent for d in (base,EXP/'w1_pilot_decoys/decoys') for p in sorted(d.glob('*/20261231/*/polished.npz'))]
    assert len(all_folders)==52
    import multiprocessing as mp
    rows=[]
    print('Static CPU, no diffusion, tail steps',steps,'microsteps',s.N_MICRO)
    with mp.get_context('fork').Pool(3) as pool:
        for r in pool.imap(case,focal+[f for f in all_folders if f not in focal]):
            print(json.dumps(r,allow_nan=False))
            if r['name']!=str(ion.relative_to(EXP)):rows.append(r)
    assert len(rows)==52
    for k in ['before','after']:
        print(k,{t:sum(r[k][t] for r in rows) for t in rows[0][k]})
    print('probe mean before/after',np.mean([r['probe'] for r in rows],axis=0,dtype=np.float32))
    print('rollbacks',sum(r['rollbacks'] for r in rows))

def fault_test():
    """Injected rollback and isolated nonbonded ion displacement."""
    from unittest.mock import patch
    d=read(ion/'polished.npz')
    ids=d['token'].tolist()
    seq=''.join(b for _,b in sorted(dict(zip(ids,d['res_name'])).items()))
    atoms=SimpleNamespace(**{k:d[k].tolist()+[name] for k,name in
            [('atom_name','K'),('res_name','K'),('chain_id','B')]})
    kw=dict(input_feature_dict=dict(atom_to_token_idx=torch.tensor(ids+[len(seq)])),s_inputs=torch.zeros(1))
    a=s.topology(kw,atoms,seq)
    x=torch.from_numpy(d['xyz'])
    first=int(x[0,:,0].argmax())
    k=x[:,first:first+1,:]+torch.tensor([[[1.9,0.,0.]]])
    x=torch.cat([x,k],dim=1)
    assert s.safety(x,a)['ion_clash_lt20']>0
    y,_=s.polish(x,a)
    assert y[0,-1,0]>k[0,0,0]
    dx=torch.zeros_like(x[0])
    dx[0,0]=100.
    with patch.object(s,'_move',return_value=dx):
        y,log=s.polish(x,a)
    assert torch.equal(x,y) and log['rejected']==s.N_MICRO
    print('PASS ion repulsion and injected fault rollback',log)

if __name__=='__main__':fault_test()
