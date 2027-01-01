"""Independent combinatorial checks on the locked discrete label file, no coordinate access."""
import os,sys,csv,json,hashlib,re
from pathlib import Path
from collections import Counter
from bisect import bisect_right
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
assert hashlib.sha256((D/'labels.json').read_bytes()).hexdigest()=='d550400484323a7e99fbc7975f1015c3edec2dedd3573f3a008735afffda35e4'
t=D.parents[2]/'audits/lig_b43_review/w0_inputs.tsv'
assert hashlib.sha256(t.read_bytes()).hexdigest()=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
labels,audit,fine=(json.loads((D/(name+'.json')).read_bytes()) for name in ('labels','audit','sensitivity'))
assert set(labels)==set(audit)==set(fine)=={'8D28','8KHH','7EOI'}
with t.open() as f: seqs={r['id']:r['seq'] for r in csv.DictReader(f,delimiter='\t') if r['id'] in labels}

def graph(A,n,starts):
    deg=[0]*n;per_class=[Counter() for _ in range(n)];seen=set();counts=Counter()
    for i,j,t in A:
        assert type(i)==type(j)==int and 0<=i<j<n and re.fullmatch('[ct][WHS][WHS]',t)
        assert (i,j) not in seen
        seen.add((i,j))
        deg[i]+=1;deg[j]+=1;per_class[i][t]+=1;per_class[j][t]+=1
        counts[(t,bisect_right(starts,j-i))]+=1
    return deg,counts,seen,per_class

def site(P,s):
    assert len(P)==len(set(P)) and all(type(v)==int and 0<=v<len(s) for v in P)
    return Counter(s[i] for i in P),max(P)-min(P)

def dp_count(P,s):
    # Scan positions one at a time. Count subsets with fixed endpoints and
    # exact composition via skip/take recursion on the remaining demand.
    goal,span=site(P,s)
    legal=set(range(len(s)))-set(P)
    total=0
    for l in range(len(s)-span):
        r=l+span
        if l not in legal or r not in legal:continue
        demand=goal.copy();demand.subtract([s[l],s[r]])
        if min(demand.values())<0:continue
        hist={tuple(demand[b] for b in 'ACGU'):1}
        for x in range(l+1,r):
            if x not in legal:continue
            b='ACGU'.index(s[x])
            nxt=hist.copy()
            for state,count in hist.items():
                if state[b]:
                    q=list(state);q[b]-=1;q=tuple(q)
                    nxt[q]=nxt.get(q,0)+count
            hist=nxt
        total+=hist.get((0,0,0,0),0)
    return total

print('id\tnt\tcWW\tNC17\tdeg_equal\tper_LW_degrees_changed\tpair_overlap\tfine_overlap\tn_pocket\tspan\texact_DP\tcontrol\tL1\tspan_diff')
for key in sorted(labels):
    o=labels[key];s=seqs[key];n=len(s)
    assert set(o)=={'pocket','wrong_pocket','relaxed_pocket','true_edges','shuf_edges'}
    A=o['true_edges']
    for B,starts in [(o['shuf_edges'],[1,2,4,8,16]),(fine[key],[1,2,4,8,16,32,64])]:
        a=graph(A,n,starts);b=graph(B,n,starts)
        assert a[:2]==b[:2]
        shared=a[2]&b[2]
        assert all(t=='cWW' for i,j,t in A+B if (i,j) in shared)
        if len(starts)==5:
            assert not shared
            changed=sum(v!=w for v,w in zip(a[3],b[3]))
            main=len(shared)
        else:
            forced={(0,32)} if n==33 else set()
            assert shared==forced
            if forced:assert (0,32) in a[2] and n-1==32
            fine_overlap=len(shared)
    P=o['pocket']
    goal,p_span=site(P,s)
    exact=dp_count(P,s)
    assert exact==audit[key]['pocket']['exact_count']
    assert bool(exact)==(o['wrong_pocket'] is not None)==(o['relaxed_pocket'] is None)
    Q=o['wrong_pocket'] if exact else o['relaxed_pocket']
    ctrl,c_span=site(Q,s)
    assert not (set(P)&set(Q)) and len(P)==len(Q)
    avail=Counter(s)-goal
    # For each unavailable required base, remove one and add another.
    lower=2*sum((goal-avail).values())
    L1=sum(abs(ctrl[b]-goal[b]) for b in 'ACGU')
    assert L1==lower and c_span==p_span
    assert bool(exact)==(L1==0)
    cww=sum(t=='cWW' for i,j,t in A)
    print(key,n,cww,len(A)-cww,n,changed,main,fine_overlap,len(P),p_span,exact,
          'strict' if exact else 'descriptive',L1,abs(c_span-p_span),sep='\t')
