"""Independent CPU FP32 stress checks on the frozen gate sample, for audit only."""
import sys,os,json,hashlib,math
from pathlib import Path
from types import SimpleNamespace
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
D=Path(__file__).resolve().parent
T=D.parents[1]
B3=T/'audits/b03_panel_audit'
W=T/'exp/w1_g4_tfg'
sys.path[:0]=[str(W),str(T.parent/'work_v3_multimodal_tfg_20261225/shared_engine'),str(B3)]
import torch,numpy as np
import kernels as k, safety as s
from evaluate import assess,atoms
from census import sha
torch.set_num_threads(1)
k.core.lock_fp32_deterministic()
ref=json.loads((B3/'reference/index.json').read_text())['7Q48']
dec=json.loads((B3/'oracle_decoys.json').read_text())['7Q48']
seq=ref['seq']
z=np.load(B3/'reference/7Q48.npz')
x=torch.tensor(z['xyz'],dtype=torch.float32)[None]
tok=torch.tensor(z['token']).long()
obj=SimpleNamespace(atom_name=z['atom_name'],res_name=[seq[i] for i in tok],chain_id=['A']*len(tok))
kw={'s_inputs':x,'input_feature_dict':{'atom_to_token_idx':tok}}
a=s.topology(kw,obj,seq)
ids={(int(i),str(n)):j for j,(i,n) in enumerate(zip(tok,obj.atom_name))}
def make(arm='Arm2_G4Dir',**opts):
    return k.build_guide(a,seq,dec.get(arm,dec['Q']),[],arm,**opts)
def costs(g,y):
    yy=y.clone().requires_grad_(True)
    e,info=g.energies(yy)
    out={}
    for key,v in e.items():
        grad,=torch.autograd.grad(v,yy,retain_graph=True)
        assert torch.isfinite(v) and torch.isfinite(grad).all()
        out[key]=[v.item(),grad.norm().item()]
    return dict(terms=out,stats=info)
res={'sha':{f:sha(W/f) for f in ['kernels.py','safety.py','runner_tfg.py']}}
G=make()
res['by_arm']={arm:costs(make(arm),x) for arm in ['Arm1','Arm1_legacy','Arm2_G4Dir','Jrev','Jswap','Arm_cWW_Only','Arm_AntiTrap']}
res['mirror']=s.safety(x*torch.tensor([-1.,1.,1.]),a)
assert res['mirror']['c1_chirality_nonpos']==22 and not res['mirror']['safety_ok']
for arm in res['by_arm']:
    f=make(arm)(x,15.)
    assert torch.isfinite(f).all()
for v in (float('nan'),float('inf')):
    bad=x.clone();bad[0,0,1]=v
    try:G(bad,10.)
    except FloatingPointError:pass
    else:raise AssertionError('accepted nonfinite coordinates')
# A geometric height sweep uses two layers of the identical flat base polygons.
blank=torch.zeros_like(x);blank[:]=60
angles=torch.tensor([[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.],[0.,-1.,0.]])
def example(h,fold=False):
    xx=blank.clone()
    for j,q in enumerate(dec['Q']):
        for i,u in zip(q,angles):
            up=torch.tensor([0.,0.,float(j*h)])
            t=torch.linalg.cross(torch.tensor([0.,0.,1.]),u)
            xx[:,tok==i]=u*4+up
            for n,off in [('N9',5*u),('C4',4*u),('C8',5*u+t),('O6',u*(0 if fold else 2.5))]:
                xx[:,ids[i,n]]=up+off
    return xx
res['sweep']={}
for h in [0.,1.9,2.69,2.7,3.25,4.1,4.11,5.5]:
    test=example(h)
    e=costs(G,test)['terms']['stack']
    aux=costs(make(no_stack_dist=True),test)['terms']['stack']
    assert abs(e[0]-.5*(h-min(4.1,max(2.7,h)))**2)<5e-6 and abs(aux[0])<1e-6
    res['sweep'][str(h)]=e
res['o6_only']=costs(G,example(3.4,True))
res['all_zero']=costs(G,torch.zeros_like(x))
res['zero_force']=float(G(torch.zeros_like(x),10.).norm())
assert res['o6_only']['terms']['pore'][1]>0 and res['all_zero']['stats']['plane_masked']==2
# A large split across one link that SHAKE restores while tearing adjacent covalent bonds.
key=lambda i,n:ids[i,n]
i,j=10,11
u=x[0,key(j,'P')]-x[0,key(i,"O3'")]
def cov(y):
    def b(i,m,j,n):return float((y[0,key(i,m)]-y[0,key(j,n)]).norm())
    return [b(i,"C3'",i,"O3'"),b(i,"O3'",j,"P"),b(j,"P",j,"O5'")]
for step in [1.,1.5,2.,3.,4.,6.]:
    found=False
    for i in range(len(seq)-1):
        j=i+1
        u=x[0,key(j,'P')]-x[0,key(i,"O3'")]
        torn=x.clone();torn[:,tok>=j]+=step*u/u.norm()
        repaired=s.shake(torn,a)
        res['shake']={'i':i,'step':step,'bonds_before':cov(torn),'bonds_after':cov(repaired),'after':s.safety(repaired,a)}
        if res['shake']['after']['safety_ok'] and max(cov(repaired))>2.3:
            found=True
            break
    if found:break
# Detect the exact gap between F1 contact counting and the anti-trigger at the native endpoint.
nz=np.load(B3/'replica1/native.npz')
pred=torch.from_numpy(nz['xyz'])
kw['input_feature_dict']['atom_to_token_idx']=torch.from_numpy(nz['token'])
atom=SimpleNamespace(atom_name=nz['atom_name'],res_name=nz['res_name'],chain_id=nz['chain_id'])
an=s.topology(kw,atom,seq)
anti=k.build_guide(an,seq,dec['Q'],[],'Arm_AntiTrap')
stem=k.build_guide(an,seq,dec['Q'],[],'Arm_cWW_Only')
res['native_anti']=costs(anti,pred)
res['empty_stem_force']=float(stem(pred,15.).norm())
res['native_safety']=s.safety(pred,an)
# Synthetic intranucleotide collapse. The primary six counters never inspect this covalent bond.
fake=x.clone();fake[:,key(0,"O2'")]=fake[:,key(0,"C2'")]
res['intracollapse']=s.safety(fake,a)
p=atoms(z);p2={key_:fake[0,v].numpy().astype(float) for key_,v in ids.items()}
out=assess(p2,p,ref)
res['intracollapse'].update(safe_path=out['safe_path'],rms=out['rms_core_AA'])
assert res['intracollapse']['safe_path']
assert res['sha']=={f:sha(W/f) for f in res['sha']}
(D/'kernel_check.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
print({t:res[t] for t in ['sweep','zero_force','shake','native_anti','empty_stem_force','native_safety','intracollapse']})
