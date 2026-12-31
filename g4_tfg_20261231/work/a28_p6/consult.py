from pathlib import Path
from itertools import permutations,combinations,product
import hashlib,os,numpy as np
D=Path(__file__).resolve().parents[2]
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def read(p):
    data=(D/'exp/w2_oof_and_multifam'/p).read_bytes()
    print(p,hashlib.sha256(data).hexdigest())
    return data.decode().splitlines()
def avg(p,arm):
    x=[np.float32(r.split()[6]) for r in read(p) if r.startswith('DONE ') and r.split()[4]==arm]
    print(arm,len(x),'seconds',np.mean(x))
    return np.mean(x)
sec=avg('oofrun1.log','CoordTwoStage')
base=avg('famrun1.log','NoForceV2')
print('serial GPU replay estimates, minutes',66*sec/60,24*base/60,(66*sec+24*base)/60)
print('split 5/6 targets inc baselines', (30*sec+12*base)/60,(36*sec+12*base)/60)
for m in (2,3):
    def rings(order,bits):
        return tuple(tuple(i*m+(m-j-1 if bits[i] else j) for i in order) for j in range(m))
    def edges(r):
        return frozenset((a,b) for row in r for a,b in zip(row,row[1:]+row[:1]))
    def part(r):return frozenset(frozenset(q) for q in r)
    orders=[(0,)+perm for perm in permutations(range(1,4))]
    p6=[rings(q,[0]*4) for q in orders]
    e=[edges(p) for p in p6]
    dirs=[rings(q,(0,)+flags) for q in orders for flags in product((0,1),repeat=3)]
    assert len(set(e))==6 and len(set(map(part,p6)))==1
    print('m',m,'orders',len(set(e)),'partitions',len(set(map(part,p6))),
          'Jrev',[e.index(frozenset((b,a) for a,b in g))+1 for g in e],
          'pairwise common edges',sorted(len(a&b) for a,b in combinations(e,2)))
    print('allow strand reversals','graphs',len(set(map(edges,dirs))),'partitions',len(set(map(part,dirs))))
    sw=[list(r) for r in p6[0]]
    sw[0][0],sw[1][0]=sw[1][0],sw[0][0]
    print('swap layers 0/1 first column, in P6?',edges(sw) in e,'new edges',len(edges(sw)-e[0]))
    print('all nonuniform orders still same partition',6**m-6)
