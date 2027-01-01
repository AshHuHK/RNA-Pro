"""Test only the molecule and ion feature path. No model or reference structure."""
import os,sys,hashlib,csv
from pathlib import Path
import numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']==''
src=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
sys.path.insert(0,str(src))
from protenix.data.inference.json_parser import build_ligand
from protenix.data.core import ccd
d=Path(__file__).resolve().parent
rows=list(csv.DictReader((d/'draft.tsv').open(),delimiter='\t'))
tokens=sorted({('ligand',r['ligand'].split('*')[0]) for r in rows if r['ligand']})+[('ion',k) for k in ('MG','K','NA')]
print('kind code heavy ref_conf_id ref_conf_type n_masked order_features_sha256')
for kind,k in tokens:
    try:
        q=ccd.get_component_rdkit_mol(k)
        a=build_ligand({kind:{kind:'CCD_'+k if kind=='ligand' else k,'count':1}})['atom_array']
        z=np.asarray(a.ref_pos,dtype=np.float32)
        assert z.shape==(len(a),3) and np.isfinite(z).all()
        h=hashlib.sha256(z.tobytes()+a.ref_mask.tobytes()+'|'.join(a.atom_name).encode()).hexdigest()
        print(kind,k,len(a),q.ref_conf_id,q.ref_conf_type,int((a.ref_mask==0).sum()),h)
    except Exception as e:print(kind,k,'ERROR',repr(e)[:180])
