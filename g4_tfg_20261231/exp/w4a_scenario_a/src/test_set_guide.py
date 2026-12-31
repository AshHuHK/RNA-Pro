from pathlib import Path
import os,sys,json,random
p=Path(__file__).resolve().parents[3]
sys.path.extend(str(p/u) for u in ('exp/w1_g4_tfg','exp/w1_pilot/src','exp/w1b_g4_v2/src'))
sys.path.append(str(p.parent/'work_v3_multimodal_tfg_20261225/shared_engine'))
from set_guide import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
v.core.lock_fp32_deterministic()
seq='G'*12+'A'
names=kernels.RING+["C1'","O3'","P","N2","N6","N4","O4","O2"]
L=len(seq)
n=len(names)
def idx(i,name):return i*n+names.index(name)
a=v.core.AtomTopology(torch.arange(L).repeat_interleave(n),torch.zeros(L,dtype=torch.long),
     torch.tensor([[idx(i,"O3'"),idx(i+1,"P")] for i in range(L-1)]),
     torch.tensor([idx(i,"C1'") for i in range(L)]),names*L)
a.n_rna=L*n
a.n_ions=2
torch.manual_seed(20261231)
rng=random.Random(20261231)
x=torch.randn(1,L*n+2,3)*4
for m in [8,12]:
    S=list(range(m))
    t=SetGuide(a,seq,S,'T')
    c=SetGuide(a,seq,S,'C')
    for tm in [140.,25.,24.999,1.2]:
        ct=c(x,tm)
        ft=t(x,tm)
        assert t.logs[-1]['hog_active']==(tm<25.)
        assert torch.equal(ct,ft)==(tm>=25)
        assert torch.isfinite(ft).all() and ft.abs().max()>0
    base=t.endpoint(torch.zeros_like(x))
    for trial in range(64):
        rng.shuffle(S)
        g=SetGuide(a,seq,S,'T')
        assert g.endpoint(torch.zeros_like(x))==base
        assert torch.equal(g(x,1.2),ft)
        assert g.S==sorted(S)
    json.dumps(t.logs,allow_nan=False)
    print(m,'64 all-tie shuffles exact + 64 random geometry forces exact, switch and channels PASS')
for bad in [list(range(7)),list(range(7))+[0],list(range(7))+[12],list(range(7))+[13],list(range(7))+[-1],list(range(7))+[True]]:
    try:canonical(seq,bad)
    except ValueError:pass
    else:raise AssertionError
print('6 invalid sets rejected. FP32 CPU PASS')
