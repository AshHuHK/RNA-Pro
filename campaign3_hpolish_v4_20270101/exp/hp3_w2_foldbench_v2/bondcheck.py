"""Recompute within-residue RNA outlier bonds in native, unpermuted sampler order."""
import json,sys,csv
from pathlib import Path as P
import numpy as np
bond=json.loads(P('cli/wheel_site/hpolish_rna/data/rna.json').read_bytes())['bonds']
w=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
w.writerow('case seed chain resid nt atom1 atom2 raw_distance'.split())
for row in csv.DictReader(open('matrix.tsv'),delimiter='\t'):
    k,s=row['name'],row['seed']
    root=P('results')/k/s
    with np.load(root/'raw.npz') as f:
        x=f['xyz'][0];ch=f['chain_id'];res=f['res_id'];base=f['res_name'];names=f['atom_name']
    pre=np.load(root/'pre_cterm.npy')[0]
    groups={}
    for i,key in enumerate(zip(ch,res,base)):
        if key[2] not in bond:continue
        assert x[i].tobytes()==pre[i].tobytes()
        groups.setdefault(key,{})[names[i]]=i
    n=0;mx=0.
    for key,atoms in groups.items():
        for a,b in bond[key[2]]:
            if a=='OP3' and a not in atoms:continue
            l=float(np.linalg.norm(x[atoms[a]]-x[atoms[b]]));mx=max(mx,l)
            if l<1 or l>2:
                w.writerow([k,s,*key,a,b,l]);n+=1
    for m in ['v31','v4_allh']:
        q=json.loads((P('cli/outputs')/k/s/m/'first/receipt.json').read_bytes())['before']
        assert n==q['bond_bad'] and abs(mx-q['bond_max'])<1e-5,(k,s,n,mx)
