"""Public metadata and pre-21 nearest-neighbor caveats. No inference results."""
from pathlib import Path
import os,csv,hashlib,json,gemmi
D=Path(__file__).resolve().parent
A=D.parent/'lig_a42_audit'
B=D.parents[1]/'audits/lig_b43_review'
root=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
assert not os.environ['CUDA_VISIBLE_DEVICES']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def val(block,q):
    vs=block.find_values('_'+q)
    return [gemmi.cif.as_string(v) for v in vs]
allids='7FHI 8ZNQ 7RWR 8T5O 7KVU 7WII 8ZAU 9IWF 8Q6N'.split()
assert sha(A/'candidates.tsv')=='a7834fdc2461ea0e53fb7c610421843f6647c3e841ebf00064fd31cad6d7d5b5'
x={r['pdb']:r for r in read(A/'candidates.tsv') if r['pdb'] in allids}
assert set(x)==set(allids) and all('2021-10-01'<=q['ordinal1']<='2025-06-30' for q in x.values())
out={}
for k in allids:
    p=root/(k+'.cif')
    assert sha(p)==x[k]['sha256'] and p.resolve().parent==root.resolve()
    b=gemmi.cif.read_file(str(p)).sole_block()
    assert [d for n,d in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if n=='1']==[x[k]['ordinal1']]
    fields=['citation.title','entity.pdbx_description','struct.title','struct_keywords.text','entity_poly.pdbx_seq_one_letter_code','exptl.method','pdbx_nmr_ensemble.conformers_submitted_total_number','pdbx_nmr_ensemble.representative_conformer']
    z={f:val(b,f) for f in fields}
    z.update(ordinal1=x[k]['ordinal1'],source=x[k]['sha256'])
    refs=[r for r in read(B/'nominees.tsv') if r['pdb']==k]
    if refs:z.update({f:refs[0][f] for f in ['Pre_shared20','Pre_NW','Pre_NW_PDB','NC_shared20']})
    out[k]=z
    print(k,z['citation.title'][:1],z['entity.pdbx_description'][:2],z.get('Pre_shared20'))
with (D/'metadata.json').open('x') as f:json.dump(out,f,sort_keys=True)
