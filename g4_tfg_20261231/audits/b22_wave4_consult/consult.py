"""Consultation on label-side references and an analytic failure case. No prediction data."""
from pathlib import Path
from itertools import combinations
from csv import DictReader
from hashlib import sha256
import os,json
import numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
d=Path(__file__).resolve().parents[1]/'b03_panel_audit'
manifest={str(Path(f)):h for h,f in [s.split('  ',1) for s in (d/'SHA256SUMS').read_text().splitlines()]}
def checked(name):
    p=d/name
    assert sha256(p.read_bytes()).hexdigest()==manifest[name]
    return p
def tab(name):
    with checked(name).open() as f:return {r['id']:r for r in DictReader(f,delimiter='\t')}
seq=tab('runlist_Post21.tsv')
p=tab('Post21.tsv')
extended=tab('extended_reference.tsv')
assert len(seq)==len(p)==12 and len(extended)==4 and seq.keys()==p.keys()
n=0; main=0; clean=[]; counts=[]; min_o=[]; allc=[]; short=[]
def distance(x,y):return np.linalg.norm(x-y,axis=-1)
print('ID nG 4m max_subs clean18 min_O6O6 n_pore_hits n_hog_out_of_2.5_3.3 n_contacts')
for k,r in p.items():
    assert '2021-09-30'<r['ordinal1']<='2025-06-30'
    ref=checked('reference/'+k+'.npz')
    q=json.loads(extended[k]['Q'] if k in extended else r['rings0'])
    main+=len(json.loads(r['rings0']))
    n+=len(q)
    G={i for i,c in enumerate(seq[k]['sequence']) if c=='G'}
    S=sorted(i for z in q for i in z)
    assert len(set(S))==len(S)==len(q)*4 and set(S)<=G
    max_change=min(len(S),len(G)-len(S))
    if max_change and r['clean18']=='True':clean.append(k)
    counts.append(max_change)
    with np.load(ref,allow_pickle=False) as z:
        a={(int(t),name):x for t,name,x in zip(z['token'],z['atom_name'],z['xyz'])}
    x=np.stack([a[i,'O6'] for i in S])
    i,j=np.triu_indices(len(x),1)
    o=distance(x[i],x[j])
    min_o.extend(o.tolist())
    levels={a:z for z,v in enumerate(q) for a in v}
    for u,v,dist in zip(i,j,o):
        if dist<2.9:short.append([k,S[u],S[v],levels[S[u]],levels[S[v]],round(float(dist),5)])
    h=np.array([distance(a[i,aa],a[j,bb]) for z in q for i,j in zip(z,z[1:]+z[:1]) for aa,bb in [('N1','O6'),('N2','N7')]])
    allc.extend(h.tolist())
    print(k,len(G),len(S),max_change,r['clean18'],round(o.min(),5),int((o<2.9).sum()),int(((h<2.5)|(h>3.3)).sum()),len(h))
assert (main,n)==(30,34)
print('main/ext',main,n,'nontrivial',sum(v>0 for v in counts),'clean nontrivial',clean)
print('pore <2.9',sum(v<2.9 for v in min_o),'/',len(min_o),'min',min(min_o))
print('O6 pairs below 2.9 [id, i, j, layer_i, layer_j, distance]',short)
print('same level count',sum(z[3]==z[4] for z in short))
print('hog out' ,sum(not 2.5<=v<=3.3 for v in allc),'/',len(allc),'min/max',min(allc),max(allc))
rm=json.loads(checked('rmdb.json').read_text())['summary']['DMS']
print('ARCHII DMS local annotations, matches',rm['annotations_with_sequence'],sum(bool(v) for v in rm['contains'].values()))
# Counterexample between index partitions. O6 and K positions are real points.
# The HOG entries are independent synthetic costs, NOT atoms in a modeled RNA.
K=np.array([[0.,0.,-1.75],[0.,0.,1.75]],np.float32)
X=np.array([[u,v,z] for z in (-3.5,0.,3.5) for u,v in [(2.45,0),(0,2.45),(-2.45,0),(0,-2.45)]],np.float32)
R=distance(K[:,None,:],X[None,:,:])
W=(R>=2.5)&(R<=3.2)
assert W.sum(1).tolist()==[8,8] and W.any(0).all() and W.all(0).sum()==4
i,j=np.triu_indices(12,1)
assert distance(X[i],X[j]).min()>=2.9 and 3<=distance(*K)<=4
C=np.ones((12,12),np.float32)
Z=[(0,1,2,4),(3,5,6,8),(7,9,10,11)]
for q in Z:
    for a,b in zip(q,q[1:]+q[:1]):C[a,b]=0
assert (C==0).sum()==12
u=set(range(12))
def role(a,b):
    return frozenset([frozenset(a),frozenset(b),frozenset(u-a-b)])
Q=frozenset(map(frozenset,Z))
B=role(set(np.where(W[0]&~W[1])[0]),set(np.where(W[1]&~W[0])[0]))
assert not(Q&B)
a=b=c=0
for i in combinations(range(12),4):
    left=set(i)
    for j in combinations(sorted(u-left),4):
        t=role(left,set(j))
        a+=1;b+=t==Q;c+=bool(t&Q)
assert (a,b)==(34650,6)
print('synthetic W',W.sum(1),'KK',distance(*K),'min O6',distance(X[np.triu_indices(12,1)[0]],X[np.triu_indices(12,1)[1]]).min(),
      'zero cost cycles',Z,'role-group matches',len(Q&B))
print('compatible all, >=1, assignments' ,b,c,a,'not an empirical probability')
