"""Post hoc FP32 diagnostics on prediction-side guard failures only."""
import json,numpy as np,csv,hashlib
from pathlib import Path as P
data=P('../../audits/b06_p0_and_kernel_audit/ccd.json')
assert hashlib.sha256(data.read_bytes()).hexdigest()=='1810e4997fddf8e68e41b67e05cc256e6b01905b6cc99101c55f58efa2096cab'
b=json.loads(data.read_bytes())['atoms']
with open('bad_bonds.tsv','x') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow(['id','seed','state','token0','chain','base','a','b','d'])
    for p in sorted(P('poses').glob('*/*/v31/polish.json')):
        _,k,seed,_,_=p.parts
        r=json.loads(p.read_bytes())
        raw=P('results')/k/seed/'L0'
        n=json.loads((raw/'meta.json').read_bytes())['n_rna']
        for state,file in [('raw',raw/'raw.npz'),('fixed_budget',p.parent/'fixed_budget.npz')]:
            with np.load(file,allow_pickle=False) as arr:
                arr=dict(arr)
                tok=arr['token'][:n];x=arr['xyz'][0,:n]
                count=0
                for t in sorted(set(tok)):
                    a=np.where(tok==t)[0];seq=arr['res_name'][a[0]]
                    ix={arr['atom_name'][i]:i for i in a}
                    for l,h in b[seq]:
                        if 'OP3' in (l,h) and 'OP3' not in ix:continue
                        d=float(np.linalg.norm(x[ix[l]]-x[ix[h]]))
                        if d<1 or d>2:
                            w.writerow([k,seed,state,t,arr['chain_id'][a[0]],seq,l,h,d])
                            count+=1
            assert r[state]['bond_bad']==count
