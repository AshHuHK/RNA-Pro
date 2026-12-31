"""Analytic handedness, covalent links, and collision masks. No files read."""
from types import SimpleNamespace
import os
import torch
import v3_tfg_core as core
import safety as s

assert os.environ['CUDA_VISIBLE_DEVICES']==''
core.lock_fp32_deterministic()
names=["C1'","O4'","C2'",'N9',"O3'",'P']
n=len(names)
a=SimpleNamespace(atom_name=names*3, res_name=['G']*(3*n),chain_id=['A']*(3*n))
kw=dict(input_feature_dict=dict(atom_to_token_idx=torch.arange(3).repeat_interleave(n)),s_inputs=torch.zeros(1))
top=s.topology(kw,a,'GGG')
x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[4.,0.,0.],[-4.,0.,0.]]])
x=torch.cat([x,x+torch.tensor([9.6,0.,0.]),x+torch.tensor([19.2,0.,0.])],1)
clean=s.safety(x,top)
assert clean['safety_ok']
y=x*torch.tensor([-1.,1.,1.])
mirror=s.safety(y,top)
assert mirror['c1_chirality_nonpos']==3 and not mirror['safety_ok']
print('synthetic positive',clean,'mirror',mirror)
z=x.clone()
z[:,n+5,0]+=1.
z[:,n*2+5,0]-=.6
before=s.safety(z,top)
assert before['o3p_gt2']==before['o3p_lt13']==1
after=s.safety(s.shake(z,top),top)
assert after['safety_ok'] and not after['o3p_out_152_170']
print('projection',before,after)
u=x.clone()
u[:,n+1]=u[:,4]+.2
assert s.safety(u,top)['clash_lt15']>0
out,log=s.polish(u,top)
assert torch.isfinite(out).all() and (s.sign(out,top)>0).equal(s.sign(u,top)>0)
print('adjacent detection and finite polish',log)
print('PASS')
