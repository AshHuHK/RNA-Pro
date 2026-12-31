"""Combinatorial control design. No reference graphs or predicted structures."""
import itertools as it
import json,sys,csv,os,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parents[1]
B3=T/'audits/b03_panel_audit'; B22=D.parent/'b22_wave4_consult'
A=T/'exp/w4a_scenario_a'
sys.path.insert(0,str(B22))
from wrong_set import jmax
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def read(p,pin):
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pin
    return raw.decode()
def edges(q):
    return frozenset((x,y) for row in q for x,y in zip(row,row[1:]+row[:1]))
def swap(q,j):
    u=[list(r) for r in q];u[0][0],u[1][j]=u[1][j],u[0][0]
    return u
def ordered(m):
    for rev in it.product((0,1),repeat=3):
        d=(0,)+rev
        for perm in it.permutations(range(1,4)):
            yield [[s*m+(m-1-j if d[s] else j) for s in (0,)+perm] for j in range(m)]
for m in (2,3):
    q=list(ordered(m)); e={edges(r) for r in q}; assert len(e)==48
    P={frozenset(frozenset(v) for v in r) for r in q}; assert len(P)==8
    for j in [0,1]:
        other=[edges(swap(r,j)) for r in q]
        assert all(len(edges(r)-g)==4 and len(g-edges(r))==4 for r,g in zip(q,other))
        print('m',m,'swap seats 0 and',j,'in P48',sum(g in e for g in other),'of 48')
        if j==1:assert not e.intersection(other)
    # The two independent directed cycle orders outside the parallel pool may tie in score.
    sums=[sum(len(edges(q[i])&edges(q[j])) for j in range(6) if i!=j) for i in range(6)]
    assert sums==[4*m]*6
seq={r['id']:r['sequence'] for r in csv.DictReader(read(B3/'runlist_Post21.tsv','36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343').splitlines(),delimiter='\t')}
lock=json.loads(read(A/'inputs_rfm/rfm_sets_locked.json','86ad7f6a07104954425b9da0a229c62dd88604b3572f05dab94ed5f29b2b6c08'))['targets']
route=json.loads(read(A/'inputs_a2/A2_RFM_m.json','bf715d66f4c0d6fd19ccb11748ce8a0014412afc93a09792d861f68ef175cce4'))
assert seq.keys()==lock.keys()==route.keys()
for k,s in route.items():
    if s is None:assert lock[k]['status']=='no_fold';continue
    assert s==lock[k]['Top'+str(len(s))]
    j=jmax(seq[k],s)
    print(k,len(s),'available G',seq[k].count('G'),'replaced',len(set(s)-set(j)) if j else 0)
for name,arms in [('P6 shared',[(54,12),(56,12)]),('P6+2 A primary B secondary',[(66,12),(66,12)]),('A all candidates B controls',[(88,0),(44,24)]),('additional 14 Jmax',[(14,0)])]:
    print(name,[(g,f,round((23.379408*g+12.7213335*f)/60,2)) for g,f in arms])
