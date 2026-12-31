"""CPU-only checks of CCD equilibrium distances and decoy identifiability, with no prediction input."""
from pathlib import Path
import sys,os,json,numpy as np,gemmi
from itertools import combinations
from collections import defaultdict
from hashlib import sha256
D=Path(__file__).resolve().parent
T=D.parents[1]
A11=T/'exp/w1b_g4_v2'
B6=D.parent/'b06_p0_and_kernel_audit'
B3=D.parent/'b03_panel_audit'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (D/'SHA256SUMS').exists()
sys.path.insert(0,str(B3))
from census import table,load,sha,tsv
def targets():
    spec=load(B6/'ccd.json')
    path=A11/'src/ccd_targets.json'
    a=load(path)
    raw=Path(spec['source']).read_bytes()
    assert sha256(raw).hexdigest()==spec['sha256']==a['source_sha256']=='bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5'
    out=[]
    for u in 'ACGU':
        first=raw.index(('\ndata_'+u+'\n').encode())+1
        last=raw.index(b'\ndata_',first+1)
        c=gemmi.cif.read_string(raw[first:last]).sole_block()
        assert c.name==u
        fields=['atom_id','type_symbol']+['pdbx_model_Cartn_'+i+'_ideal' for i in 'xyz']
        loc={r.str(0):np.array([float(r[j]) for j in (2,3,4)]) for r in c.find('_chem_comp_atom.',fields) if r.str(1)!='H'}
        graph=defaultdict(set)
        for p,q in spec['atoms'][u]:
            graph[p].add(q);graph[q].add(p)
        assert set(graph)==set(loc)
        values={(i,j):[n,r] for i,j,n,r in a['distances'][u]}
        assert len(values)==len(a['distances'][u])
        for i,j in combinations(sorted(graph),2):
            n=1 if j in graph[i] else 2 if graph[i]&graph[j] else 3
            if n==3:continue
            n2,w=values.pop((i,j))
            v=float(np.linalg.norm(loc[i]-loc[j]))
            assert n==n2 and abs(v-w)<1e-6
            out.append(dict(base=u,a=i,b=j,separation=n,ccd_A=v,program_A=w,abs_diff_A=abs(v-w)))
        assert not values
    print('CCD',sha(path),len(out),sum(r['separation']==1 for r in out),max(r['abs_diff_A'] for r in out))
    table(D/'monomers.tsv',out)
def graphs():
    rows=[]
    inputs=load(B3/'oracle_decoys.json')
    for k in [row['id'] for row in tsv(B3/'runlist_Post21.tsv')]:
        def gaps(qq):return [set(a+b) for a,b in zip(qq,qq[1:])]
        def edges(qq):return {(i,j) for q in qq for i,j in zip(q,q[1:]+q[:1])}
        raw=inputs[k];ref=raw['Q']
        assert all(len(g)==8 for g in gaps(ref))
        for tag in ('Jrev','Jswap'):
            test=raw[tag]
            orig=edges(ref);decoy=edges(test)
            left=orig-decoy
            changed=[len(v-w) for v,w in zip(gaps(ref),gaps(test))]
            assert len(left)==len(decoy-orig)==(len(orig) if tag=='Jrev' else 4)
            if tag=='Jrev' or len(ref)==2:assert sum(changed)==0
            rows.append(dict(id=k,tag=tag,rings=len(ref),edges=len(orig),dropped=len(left),common=len(orig&decoy),
                gaps=len(ref)-1,changed_sites=sum(n>0 for n in changed),changed_O6_per_gap=changed,
                source_O6=[sorted(g) for g in gaps(ref)],test_O6=[sorted(g) for g in gaps(test)]))
            if k in ('7Q48','7SXP'):print(k,tag,len(left),changed)
    table(D/'gap_sets.tsv',rows)
if __name__=='__main__':graphs();targets()
