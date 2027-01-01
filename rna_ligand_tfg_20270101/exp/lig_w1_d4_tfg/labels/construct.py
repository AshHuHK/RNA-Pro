"""Offline derivation of discrete ORACLE DIAGNOSTIC probes. No reference coordinates exported."""
from collections import Counter
from pathlib import Path
import json, hashlib, random, math, os, sys, re
import numpy as np

assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
T=D.parents[2]
B=T/'audits/lig_w0_triage'
REF=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
IDS=('8D28','8KHH','7EOI')
SEED=20270101
assert Path(os.environ['TMPDIR']).resolve().parent==D
assert Path(os.environ['XDG_CACHE_HOME']).resolve().parent==D
assert hashlib.sha256((D/'PRE.md').read_bytes()).hexdigest()=='5173744219ebf8698b9d9e9d913e5f091ef8f0107c1f759ab926e9b0fe2922e0'
source_files={}
def pin(p,expected=None):
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    if expected:assert expected==h,p
    source_files[str(p.relative_to(T.parent) if p.is_relative_to(T.parent) else p)]=h

pin(B/'SHA256SUMS')
signs={line.split()[1]:line.split()[0] for line in (B/'SHA256SUMS').read_text().splitlines()}
for filename in ('lig_eval_core.py','allatom.py','graphs.json','annotations.jsonl','evaluate.py','lw.py'):
    pin(B/filename,signs[filename])
assert signs['annotations.jsonl']=='979f514b1643338da493cf634b49c19efadcbacd19b4af85e50d58894042ab5a'
assert signs['lig_eval_core.py']=='557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a'
for filename in ('lig_b43_review/w0_inputs.tsv','lig_b43_review/w0_audit.tsv','b06_p0_and_kernel_audit/ccd.json','b12_w1b_audit/ideal_signs.json'):
    pin(T/'audits'/filename)
pin(T/'exp/lig_a42_audit/candidates.tsv')
sys.path.insert(0,str(B))
import lig_eval_core as b

def extract():
    records={}
    with (B/'annotations.jsonl').open('rb') as source:
        prefixes=tuple(('{"id": "'+k+'"').encode() for k in IDS)
        for line in source:
            if not line.startswith(prefixes):continue
            r=json.loads(line);k=r['id']
            assert k in IDS and k not in records
            assert set(map(tuple,r['joint']))==set(map(tuple,r['rna']))&set(map(tuple,r['fr']))
            records[k]=r
    assert set(records)==set(IDS)
    for k in IDS:
        seq=b.Q[k]['seq']
        assert set(seq)<=set('ACGU')
        r=records[k]
        assert '2021-09-30'<b.Y[k]['ordinal1']<='2025-06-30'
        x,lig=b.reference(k)
        pin(REF/(k+'.cif'))
        valid=b.resolved(k,x)
        true=[]
        for i,j,t in r['joint']:
            if i not in valid or j not in valid:continue
            assert i!=j and re.fullmatch('[ct][WHS][WHS]',t)
            if i>j:i,j,t=j,i,t[0]+t[2]+t[1]
            true.append((i-1,j-1,t))
        true.sort()
        assert len(true)==len({z[:2] for z in true})
        assert all(0<=i<j<len(seq) for i,j,t in true)
        metrics=b.lw_metrics(r['joint'],r['joint'],valid,'')
        assert metrics['cww_true']==sum(t=='cWW' for i,j,t in true)
        assert metrics['nc17_true']==sum(t!='cWW' for i,j,t in true)
        coords=b.pts(list(x.values()))
        dist=b.ds(coords,lig)
        assert coords.dtype==lig.dtype==dist.dtype==np.float32 and np.isfinite(dist).all()
        pocket=sorted({i-1 for (i,name),v in zip(x,dist,strict=True) if v.min()<np.float32(4.5)})
        assert not (dist==np.float32(4.5)).any()
        assert min(pocket)>=0 and max(pocket)<len(seq)
        yield k,seq,true,pocket
        b.reference.cache_clear()

def totals(E):
    return Counter(x for i,j,t in E for x in (i,j))
def joint(E,limit):
    return Counter((t,min((j-i).bit_length(),limit)) for i,j,t in E)
def comp(s,I):
    return tuple(sum(s[i]==b for i in I) for b in 'ACGU')

def score_witness(E,F,s,cap):
    pairs={e[:2] for e in E}
    assert len(F)==len(E)==len({e[:2] for e in F})
    assert all(0<=i<j<len(s) for i,j,t in F)
    assert totals(F)==totals(E)
    assert joint(F,cap)==joint(E,cap)
    nc=[e for e in F if e[2]!='cWW']
    assert nc and not any(e[:2] in pairs for e in nc)
    edges={t:sum(z==t for a,b,z in E) for t in sorted({z for a,b,z in E})}
    def canonical(A):
        return sum(s[i]+s[j] in ('AU','UA','CG','GC','GU','UG') for i,j,t in A if t=='cWW')
    def chem(A):
        return Counter((t,*sorted([s[i],s[j]])) for i,j,t in A)
    return dict(edges=len(E),NC=len(nc),category=edges,overlapping_pairs=len(pairs & {e[:2] for e in F}),
            overlap_exact=len(set(E)&set(F)),overlap_NC_pairs=0,
            unchanged_degrees=len(s),active_endpoints=len(totals(E)),bin_counts={f'{t}@{m}':c for (t,m),c in sorted(joint(E,cap).items())},
            canonical_or_wobble_cWW=[canonical(E),canonical(F)],
            jointly_matched_LW_unordered_bases=sum((chem(E)&chem(F)).values()))

def shuffle(s,E,cap):
    # Deterministic two-edge switches. A result is accepted only with a
    # certified lower bound on pair overlap. Failed search raises, never null.
    n=len(E)
    rng=random.Random(SEED)
    bins=[min((j-i).bit_length(),cap) for i,j,t in E]
    pairs={e[:2] for e in E}
    forced=set()
    for a in set(bins):
        candidates={(i,j) for i in totals(E) for j in totals(E) if i<j and min((j-i).bit_length(),cap)==a}
        if len(candidates)==bins.count(a):forced|=candidates & pairs
    native=[[s[i],s[j]] for i,j,t in E]
    def cost(idx,pair):
        a,b=pair
        direct=10_000*(pair in pairs)
        if E[idx][2]!='cWW' and direct:direct*=2
        x,y=native[idx]
        # cWW is symmetric. Match base composition per slot when possible.
        if (s[a],s[b])==(x,y):return direct
        if E[idx][2]=='cWW' and (s[b],s[a])==(x,y):return direct
        if E[idx][2]=='cWW':
            return direct+(6 if s[a]+s[b] in ('AU','UA','GC','CG','GU','UG') else 22)
        return direct+4*((s[a]!=x)+(s[b]!=y))
    best=None
    for restart in range(6):
        current=[(i,j) for i,j,t in E]
        taken=set(current)
        weights=[cost(i,p) for i,p in enumerate(current)]
        total=sum(weights)
        for it in range(18000):
            a=rng.randrange(n)
            b=rng.randrange(n-1)
            if b>=a:b+=1
            i,j=current[a];u,v=current[b]
            if rng.getrandbits(1):u,v=v,u
            x=(i,u) if i<u else (u,i)
            y=(j,v) if j<v else (v,j)
            if x in taken or y in taken or x==y or x[0]==x[1] or y[0]==y[1]:continue
            if rng.getrandbits(1):x,y=y,x
            if min((x[1]-x[0]).bit_length(),cap)!=bins[a] or min((y[1]-y[0]).bit_length(),cap)!=bins[b]:continue
            cx=cost(a,x);cy=cost(b,y)
            delta=cx+cy-weights[a]-weights[b]
            if delta>0 and (delta>32 or rng.randrange(200)>=max(0,60-it//300-delta)):continue
            taken.remove(current[a]);taken.remove(current[b]);taken.add(x);taken.add(y)
            current[a]=x;current[b]=y
            weights[a]=cx;weights[b]=cy;total+=delta
            if best is None or total<best[0]:best=(total,current.copy())
    F=sorted((*p,E[m][2]) for m,p in enumerate(best[1]))
    proof=score_witness(E,F,s,cap)
    proof['forced_pairs']=sorted(forced)
    assert pairs&{z[:2] for z in F}==forced,(len(s),cap,proof)
    return F,proof

def wrong(s,P):
    bases='ACGU'
    n=len(P); goal=comp(s,P);span=P[-1]-P[0]
    A=[i for i in range(len(s)) if i not in P]
    assert len(A)>=n>=2
    best=(n*2+1,len(s))
    winners=[];exact=0;choices=0
    for l,a in enumerate(A):
        for r in range(l+n-1,len(A)):
            b=A[r];outer=comp(s,(a,b))
            mid=[[i for i in A[l+1:r] if s[i]==base] for base in bases]
            h=list(map(len,mid));m=n-2
            for x in range(min(m,h[0])+1):
                for y in range(min(m-x,h[1])+1):
                    for z in range(max(0,m-x-y-h[3]),min(m-x-y,h[2])+1):
                        need=(x,y,z,m-x-y-z)
                        mult=math.prod(math.comb(a0,b0) for a0,b0 in zip(h,need))
                        score=(sum(abs(outer[i]+need[i]-goal[i]) for i in range(4)),abs(b-a-span))
                        if score==(0,0):exact+=mult
                        choices+=mult
                        if score<best:best=score;winners=[]
                        if score==best:winners.append((mult,a,b,mid,need))
    assert choices==math.comb(len(A),n)
    rng=random.Random(SEED)
    count=sum(z[0] for z in winners)
    rank=rng.randrange(count)
    for mult,a,b,mid,need in winners:
        if rank<mult:break
        rank-=mult
    result=sorted([a,b]+[j for indices,h in zip(mid,need) for j in rng.sample(indices,h)])
    assert len(set(result))==len(result)==n and not set(result)&set(P)
    assert best==(sum(abs(x-y) for x,y in zip(comp(s,result),goal)),abs(result[-1]-result[0]-span))
    assert (exact>0)==(best==(0,0))
    proof=dict(size=n,intersection=0,span=span,composition_ACGU=goal,available_ACGU=comp(s,A),
               total_subsets=choices,exact_count=exact,optimal_count=count,minimum_L1_then_span=best,
               control_span=result[-1]-result[0],control_ACGU=comp(s,result))
    return (result,None,proof) if exact else (None,result,proof)

def main():
    assert sys.argv[1:] in ([],['--emit'])
    labels={};audit={};fine={}
    for k,s,E,P in extract():
        Q,R,pp=wrong(s,P)
        print(k,pp,flush=True)
        F,fp=shuffle(s,E,5)
        print('main',fp,flush=True)
        Z,zp=shuffle(s,E,7)
        print('fine',zp,flush=True)
        labels[k]=dict(true_edges=E,shuf_edges=F,pocket=P,wrong_pocket=Q,relaxed_pocket=R)
        audit[k]=dict(n_nt=len(s),true_vs_shuffled=fp,true_vs_fine=zp,pocket=pp)
        fine[k]=Z
    def payload(z):return json.dumps(z,separators=(',',':'),sort_keys=True)+'\n'
    products={'labels.json':payload(labels),'audit.json':json.dumps(audit,sort_keys=True,indent=2)+'\n',
              'sensitivity.json':payload(fine),'sources.sha256':''.join(f'{h}  {p}\n' for p,h in sorted(source_files.items()))}
    for name,body in products.items():
        if len(sys.argv)>1:
            assert not (D/'SHA256SUMS').exists()
            with (D/name).open('xb') as f:f.write(body.encode())
        else:assert (D/name).read_bytes()==body.encode()
    print('ORACLE DIAGNOSTIC',len(source_files),'sources, verified',sorted(products))

if __name__=='__main__':main()
