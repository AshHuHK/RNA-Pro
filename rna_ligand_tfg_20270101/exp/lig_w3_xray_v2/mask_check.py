"""Independent coverage audit on final inference metadata only."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
def load(p):return json.loads(Path(p).read_bytes())
ref=load('chem/features.json')
total=0
rows=list(csv.DictReader(open('matrix.tsv'),delimiter='\t'))
assert len(rows)==15
for r in rows:
    k=r['id'];p=Path('results')/k/r['seed']/'L0'
    m=load(p/'meta.json')
    z=load(p/'features.json')['ref_mask']
    assert ref[k]['atom_sha']==m['atoms_sha']
    assert all(c['mask']==c['atoms'][1]-c['atoms'][0] for c in ref[k]['chains'])
    n=m['atoms']
    assert z['dtype']=='torch.int64' and z['shape']==[n]
    assert hashlib.sha256(np.ones(n,dtype=np.int64).tobytes()).hexdigest()==z['sha256']==r['ref_mask']
    print(k,r['seed'],n,m['atom_order_sha'])
    total+=n
print('PASS all masks and atom layouts',len(rows),total)
