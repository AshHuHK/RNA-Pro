"""Read-only local evidence helpers. All outputs stay in this campaign."""
import os,sys,hashlib,json,csv,itertools,collections,math
from pathlib import Path
import numpy as np
import gemmi
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
X=Path(__file__).resolve().parent;T=X.parents[1];E=T/'exp'
B43=X.parent/'lig_b43_review';B46=X.parent/'lig_w0_triage';A42=E/'lig_a42_audit'
A48=E/'lig_w1_d4_tfg';W=E/'lig_w1_rfm_pure21';B49=X.parent/'lig_w1_audit'
I=E/'lig_w2_ion_d2';C=E/'lig_w2_confirm_v1def';U=E/'lig_w2_confirm_v2';A=E/'lig_w2_blind_rfm_tfg'
MM=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def stop():
    if any((T/f).exists() for f in ['STOP','PAUSE']):raise SystemExit(3)
stop()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def load(q):return json.loads(q.read_bytes())
def read(q):return list(csv.DictReader(q.open(),delimiter='\t'))
def rows(b,t,c):return [tuple(map(gemmi.cif.as_string,x)) for x in b.find('_'+t+'.',c.split())]
def dump(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,default=lambda q:q.item() if isinstance(q,np.generic) else str(q))
def allowed(q):
    assert any(q.resolve().is_relative_to(p) and not (p/'SHA256SUMS').exists() for p in [X,C,I]),q
def put(q,v):
    allowed(q)
    with q.open('x') as f:f.write(dump(v)+'\n')
def table(q,rr):
    allowed(q);assert rr
    with q.open('x') as f:
        w=csv.DictWriter(f,delimiter='\t',lineterminator='\n',fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader()
        for r in rr:w.writerow({k:dump(v) if type(v) in (list,tuple,dict) else v for k,v in r.items()})
def verify(p,manifest='SHA256SUMS'):
    n=0
    for v in (p/manifest).read_text().splitlines():
        h,f=v.split('  ',1);q=(p/f).resolve()
        assert q.is_relative_to(p) and sha(q)==h,q
        n+=1
    assert n>0
    return sha(p/manifest)
def eq(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def index():
    assert sha(A42/'candidates.tsv')=='a7834fdc2461ea0e53fb7c610421843f6647c3e841ebf00064fd31cad6d7d5b5'
    return {r['pdb']:r for r in read(A42/'candidates.tsv')}
def block(k,record):
    assert k in '7KVU 7FHI 8ZNQ 7RWR 8T5O 7WII 8ZAU 9IWF 8Q6N 8ITS 7EQJ 8K2Z'.split()
    q=MM/(k+'.cif');assert sha(q)==record['sha256']
    assert '2021-09-30'<record['ordinal1']<='2025-06-30'
    b=gemmi.cif.read_file(str(q)).sole_block();assert b.name==k
    assert [v for i,v in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[record['ordinal1']]
    return b
def records(b):
    return rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol occupancy label_alt_id Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num')
