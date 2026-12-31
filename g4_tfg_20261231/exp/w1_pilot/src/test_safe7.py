"""Compare seven-gate diagnostics on saved predictions only."""
import json,os,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch,numpy as np
import safe7 as s
assert os.environ['CUDA_VISIBLE_DEVICES']==''
s.core.lock_fp32_deterministic()
base=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(base/'audits/b06_p0_and_kernel_audit'))
import bonds
for arm in ['RNA','K1','K2','LI2']:
    p=base/'exp/p0_ion_pilot/7SXP'/arm
    def check(name):
        f=p/name
        sha=hashlib.sha256(f.read_bytes()).hexdigest()
        assert sha+'  '+name in (p/'SHA256SUMS').read_text()
        return f
    seq=json.loads(check('input.json').read_text())[0]['sequences'][0]['rnaSequence']['sequence']
    d=np.load(check('native.npz'))
    atoms=SimpleNamespace(**{k:d[k].tolist() for k in ('atom_name','res_name','chain_id')})
    ids=d['token'].tolist()
    x=torch.from_numpy(d['xyz'])
    n=len(ids)
    if arm!='RNA':
        ion=np.load(check('ions.npz'))
        atoms.atom_name.extend(ion['element'])
        atoms.res_name.extend(ion['res_name'])
        atoms.chain_id.extend(ion['chain_id'])
        ids+=list(range(len(seq),len(seq)+len(ion['element'])))
        x=torch.cat((x,torch.from_numpy(ion['xyz']).reshape(1,-1,3)),1)
    kw=dict(input_feature_dict=dict(atom_to_token_idx=torch.tensor(ids)),s_inputs=torch.zeros(1))
    a=s.topology(kw,atoms,seq)
    r=s.safety(x,a)
    def ref(y):
        audit=bonds.audit(dict(zip(zip(ids[:n],atoms.atom_name[:n]),y[0,:n].numpy())),seq)
        met=s.safety(y,a)
        assert audit['missing_intra']==0 and audit['outliers']==met['ccd_bond_outliers']
        assert audit['bonds']==met['ccd_bonds']
    ref(x)
    y,log=s.polish(x,a)
    ref(y)
    assert torch.equal(y[:,n:].view(torch.int32),x[:,n:].view(torch.int32))
    assert torch.equal(y[:,:n],s._polish(x[:,:n],a)[0])
    if a.n_ions:
        z=x.clone()
        z[:,n:]=x[:,:1]
        bad=s.safety(z,a)
        assert bad['ion_clash_lt15']>=a.n_ions+a.n_ions*(a.n_ions-1)//2
        assert not bad['all_safety_ok'] and bad['safety_ok']==r['safety_ok']
    z=x.clone()
    z[:,0]+=10.
    ref(z)
    assert not s.safety(z,a)['safety_ok'] and s.safety(z,a)['ccd_bond_outliers']>0
    print(arm,json.dumps(r,allow_nan=False))
print("PASS")
