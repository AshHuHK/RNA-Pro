import score75 as S
from test_physics75 import model
import torch as t
bank={(a,s):S.create(s).eval().requires_grad_(False) for a in S.ARMS for s in S.SEEDS}
S.models=lambda layer:bank
chain,mol,z=model()
g=S.gen('synthetic')
for n in (1,2):
    anchor=t.stack([z+i*11 for i in range(n)])
    x=anchor[None]+t.randn(8,n,1,3,generator=g)*.2
    perms=t.arange(len(z))[None]
    ph=S.Physics([chain],mol,anchor)
    ctx=S.Context([chain],mol)
    p,forces=S.score_batch('synthetic',ph,ctx,x,True)
    u,_=S.score_batch('synthetic',ph,ctx,x,False)
    assert len([k for k in p if k.startswith('E_')])==24 and all(t.equal(p[k],u[k]) for k in u)
    tests=S.movement(ph,x,forces,True,t.randn(x.shape,generator=g),anchor,perms,S.lrms(x,anchor,perms))
    assert all(t.isfinite(v).all() for v in tests.values())
    print('copies',n,'fields',len(p),'steps',len(tests)//6,'maximum_step',max(v.max().item() for k,v in tests.items() if k.startswith('step_')))
