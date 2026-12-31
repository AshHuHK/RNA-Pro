"""CPU only, no reference data."""
from itertools import combinations, permutations
from pathlib import Path
import json, hashlib
import numpy as np
d=Path(__file__).resolve().parents[2]
def read(f):
    data=(d/f).read_bytes()
    print(f,hashlib.sha256(data).hexdigest())
    return data.decode()
p='exp/w2_oof_and_multifam/'
steps=json.loads(read(p+'oof/7Q48/20261231/slot1/step_stats.json'))
print('steps',len(steps),steps[0]['i'],steps[-1]['i'],steps[0]['t'],steps[-1]['t'])
for a,b in [(1.2,140),(2,135.8),(1.2,25),(1.2,12)]:
    print(a,b,sum(a<=s['t']<=b for s in steps))
times=[np.float32(l.split()[6]) for l in read(p+'oofrun1.log').splitlines() if l.startswith('DONE ')]
print('previous guided runs',len(times),'seconds mean min max',np.mean(times),min(times),max(times))
pool=json.loads(read('audits/b15_w1c_audit/oof_candidates.json'))
print('slot1 size',[(k,len(v['candidates'][0]['core']) if v['candidates'] else None) for k,v in pool.items()])
def build(n):
    q=list(combinations(range(n),4))
    lookup={r:k for k,r in enumerate(q)}
    cycles=np.array([[(a,)+p for p in permutations(bcd)] for a,*bcd in q],dtype=np.int64)
    def parts(u):
        if not u: yield ();return
        for other in combinations(u[1:],3):
            head=(u[0],)+other
            for tail in parts([x for x in u if x not in head]):
                yield (lookup[head],)+tail
    return cycles,np.array(list(parts(list(range(n)))),dtype=np.int64)
def select(C,cy,part):
    cost=C[cy,np.roll(cy,-1,axis=2)].sum(2)
    dirs=cost.argmin(1)
    choices=cost.min(1)[part].sum(1)
    sel=part[choices.argmin()]
    return cy[sel,dirs[sel]],float(choices.min())
for lengths in [(3,5),(6,6)]:
    n=sum(lengths)
    cy,part=build(n)
    u=np.arange(n)
    perm=np.concatenate([np.roll(z,-1) for z in np.split(u,[lengths[0]])])
    C=np.ones((n,n),dtype=np.float32)
    C[u,perm]=0
    np.fill_diagonal(C,np.inf)
    assert len(set(perm))==n and not (perm[perm]==u).any()
    sel,cost=select(C,cy,part)
    assert cost>0 and sorted(sel.flatten())==list(range(n))
    print('cycle test',lengths,'2cycles=0','LSA cost',C[u,perm].sum(),'quartet opt',cost,'candidates',cy.shape,'partitions',len(part))
    C[:]=0
    inputs=np.arange(n)*3+2
    rng=np.random.default_rng(20261231)
    def replay(s):
        return np.sort(s)[select(C,cy,part)[0]]
    assert all(np.array_equal(replay(inputs),replay(rng.permutation(inputs))) for i in range(64))
    print('canonical all-tie partition indices reproducible in 64 shuffles')
x=np.array([[-1.75,0,0],[1.75,0,0]],np.float32)
y=np.zeros((12,3),np.float32)
y[:,1]=np.arange(12,dtype=np.float32)*.1+2
y[-4:,1]+=5
r=np.linalg.norm(x[:,None]-y[None],axis=2)
ids=np.argsort(r,axis=1,kind='stable')[:,:8]
print('nearest-8 union',len(set(ids.flatten())),'KK',np.linalg.norm(x[0]-x[1]))
print('exact 8+8 covering 12 assignments',sum(1 for a in combinations(range(12),4) for b in combinations([i for i in range(12) if i not in a],4)))
