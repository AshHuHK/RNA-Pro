"""Tighten the §47 pocket controls to also enforce the §43 contiguous block count.
Integer-only, frozen before guided draws. Exhaustive triples/quadruples.
"""
from itertools import combinations
from collections import Counter
import json,csv,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
loc=D/'labels/labels.json'
inp=D.parents[1]/'audits/lig_b43_review/w0_inputs.tsv'
assert hashlib.sha256(loc.read_bytes()).hexdigest()=='d550400484323a7e99fbc7975f1015c3edec2dedd3573f3a008735afffda35e4'
assert hashlib.sha256(inp.read_bytes()).hexdigest()=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
labels=json.loads(loc.read_bytes())
seqs={r['id']:r['seq'] for r in csv.DictReader(inp.open(),delimiter='\t')}
def lengths(n,r):
    for cuts in combinations(range(1,n),r-1):
        yield [b-a for a,b in zip((0,)+cuts,cuts+(n,))]
def blocks(x):
    return 1+sum(j-i>1 for i,j in zip(x,x[1:]))
def match(seq,x):
    n=len(x);k=blocks(x);w=x[-1]-x[0]+1
    def bases(a):return Counter(seq[i] for i in a)
    target=bases(x);forbid=set(x)
    candidates=[];seen=0
    for start in range(len(seq)-w+1):
        if start in forbid or start+w-1 in forbid:continue
        for size in lengths(n,k):
            for gaps in lengths(w-n,k-1):
                j=start;y=[]
                for a,b in zip(size,gaps+[0]):
                    y.extend(range(j,j+a));j+=a+b
                if not forbid.isdisjoint(y):continue
                assert len(y)==n and blocks(y)==k and y[-1]-y[0]+1==w
                seen+=1;comp=bases(y)
                error=sum(abs(comp[t]-target[t]) for t in 'ACGU')
                candidates.append((error,y))
    delta,sample=min(candidates)
    return dict(size=n,blocks=k,span=w-1,tried=seen,true=dict(target),matched=dict(bases(sample)),
                strict=sum(d==0 for d,_ in candidates),delta=delta,at_min=sum(d==delta for d,_ in candidates),sample=sample)
res={}
for name,r in labels.items():
    a=res[name]=match(seqs[name],r['pocket'])
    print(name,a)
    r['wrong_pocket']=a['sample'] if not a['delta'] else None
    r['relaxed_pocket']=a['sample'] if a['delta'] else None
for f,body in [('block_audit.json',res),('block_labels.json',labels)]:
    content=json.dumps(body,sort_keys=True,separators=(',',':'))+'\n'
    p=D/f
    if p.exists():assert p.read_text()==content
    else:
        with p.open('x') as h:h.write(content)
    print(hashlib.sha256(content.encode()).hexdigest(),f)
