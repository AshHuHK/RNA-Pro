"""Design-only feasibility of future blind decoys. Only locked W0 sequence inputs and thresholded graphs enter."""
import hashlib,sys,os,itertools,csv,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
X=Path(__file__).resolve().parent;D=X.parents[1];P=D/'exp/lig_w1_rfm_pure21/blind_preds_w0'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (X/'SHA256SUMS').exists()
assert all(not (D/q).exists() for q in ('STOP','PAUSE'))
def only_blind(e,a):
    if e!='open' or not isinstance(a[0],(str,bytes)):return
    v=Path(os.path.abspath(os.fsdecode(a[0])))
    if v.is_relative_to(D) and not v.is_relative_to(X/'runtime') and v not in {P/vv for vv in ['SHA256SUMS','input.jsonl','edges_w0.tsv','manifest.json']}|{X/'blind_control_candidates.json',X/'blind_controls.py',X/'chem_count_alignment.json'}:raise PermissionError(v)
sys.addaudithook(only_blind)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'SHA256SUMS')=='a9cd6a88449b3e5f79bc95fb62d66a1efffae397ff78708149f5bd5616c6e6c2'
for line in (P/'SHA256SUMS').read_text().splitlines():
    h,f=line.split('  ',1)
    if f in ['input.jsonl','edges_w0.tsv','manifest.json']:assert sha(P/f)==h
ids=json.loads((P/'manifest.json').read_bytes())['w0']
seq={r['id']:r['seq'][0] for r in map(json.loads,(P/'input.jsonl').open()) if r['id'] in ids}
all_edges=defaultdict(list)
for t in csv.DictReader((P/'edges_w0.tsv').open(),delimiter='\t'):
    all_edges[t['id']].append((int(t['i'])-1,int(t['j'])-1,t['lw']))
assert set(seq)==set(all_edges)==set(ids)
def solve(target,strict,desired=None):
    q=seq[target];E=all_edges[target]
    def hist(e):
        i,j,c=e
        return c,min(4,(j-i).bit_length()-1)
    def compatible(e):
        i,j,c=e
        return c=='cWW' and q[i]+q[j] in {'GC','CG','AU','UA','GU','UG'}
    def degrees(a):return Counter(i for e in a for i in e[:2])
    def typed(a):return Counter((i,e[2]) for e in a for i in e[:2])
    def H(a):return Counter(hist(e) for e in a)
    def C(a):return sum(compatible(e) for e in a)
    degree=degrees(E);cats=H(E);types=typed(E);forbidden={e[:2] for e in E}
    variables=[(i,j,c) for i,j in itertools.combinations(sorted(degree),2) if (i,j) not in forbidden
       for c in sorted({c for _,_,c in E}) if hist((i,j,c)) in cats and (strict!=2 or ((i,c) in types and (j,c) in types))]
    index=defaultdict(list)
    for h,e in enumerate(variables):
        i,j,c=e
        for x in (i,j):index['d',x].append(h);index['t',(x,c)].append(h)
        index['h',hist(e)].append(h)
        index['p',e[:2]].append(h)
        if compatible(e):index['c'].append(h)
    coords=[];lo=[];up=[]
    def constraint(name,amount,le=False):
        coords.extend((len(lo),r) for r in index[name]);lo.append(0 if le else amount);up.append(amount)
    for key,n in degree.items():constraint(('d',key),n)
    for key,n in cats.items():constraint(('h',key),n)
    if strict==2:
        for key,n in types.items():constraint(('t',key),n)
    if strict>0:constraint('c',C(E) if desired is None else desired)
    for pair in sorted({e[:2] for e in variables}):constraint(('p',pair),1,True)
    m=len(variables)
    M=coo_matrix((np.ones(len(coords)),tuple(zip(*coords))),shape=(len(lo),m)).tocsc()
    # Fixed pseudo-random objective does not use energies, performance, or identity.
    score=np.random.default_rng(20270149).random(m)
    res=milp(score,integrality=np.ones(m),bounds=Bounds(0.,1.),constraints=LinearConstraint(M,lo,up),
             options={'time_limit':4.,'presolve':True,'mip_rel_gap':1.})
    if res.x is None:return dict(status='infeasible' if res.status==2 else 'unresolved',solver=int(res.status))
    a=[e for e,v in zip(variables,res.x) if v>.5];p={e[:2] for e in a}
    assert degrees(a)==degree and H(a)==cats and p.isdisjoint(forbidden) and len(p)==len(E)==len(a)
    assert (strict==0 or (C(E) if desired is None else desired)==C(a)) and (strict!=2 or typed(a)==types)
    return dict(status='feasible',edges=a,typed_degree_delta=sum((typed(E)-typed(a)).values()),true_eligible=C(E),decoy_eligible=C(a))
out={}
for k in ids:
    r={name:solve(k,j) for j,name in enumerate(('registered','plus_wc_count','plus_typed_degree'))}
    out[k]=r
    print(k,'NC',sum(e[2]!='cWW' for e in all_edges[k]),*(p['status'] for p in r.values()))

doc=dict(source=sha(P/'SHA256SUMS'),zero_based=True,scope='design only, not used in Wave 1',variants=out)
path=X/'blind_control_candidates.json'
if path.exists():assert json.loads(path.read_bytes())==json.loads(json.dumps(doc))
else:
    with path.open('x') as f:json.dump(doc,f,sort_keys=True,allow_nan=False)
closest={}
for k in ids:
    f=out[k]['plus_wc_count']
    if f['status']=='infeasible':
        ref=out[k]['registered']['true_eligible'];n=sum(e[2]=='cWW' for e in all_edges[k])
        for i in sorted((q for q in range(n+1) if q!=ref),key=lambda q:(abs(q-ref),-q)):
            f=solve(k,1,i)
            if f['status']!='infeasible':break
    assert f['status']=='feasible'
    closest[k]=f
    print(k,f['true_eligible'],f['decoy_eligible'],'typed_delta',f['typed_degree_delta'])
with (X/'chem_count_alignment.json').open('x') as f:
    json.dump(dict(source=sha(P/'SHA256SUMS'),zero_based=True,scope='design only, not used in Wave 1',variants=closest),f,sort_keys=True,allow_nan=False)
