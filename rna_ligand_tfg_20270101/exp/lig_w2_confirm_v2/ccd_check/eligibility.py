"""Read only the eight authorized CIFs after the release metadata gate."""
import csv, datetime, hashlib, os
from pathlib import Path
import gemmi
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
root=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
release=root/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
raw=root/'template_data/mmcif'
allowed=dict(zip('7KVU 7FHI 8ZNQ 7RWR 8T5O 7WII 8ZAU 9IWF'.split(), '2ZY 53D NAZ FMN TAC NPR GUN XAN'.split(), strict=True))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dates():
    verified={}
    with release.open() as f:
        for r in csv.DictReader(f):
            k=r['Entry ID']
            if k not in allowed:continue
            day=datetime.date.fromisoformat(r['Release Date']).isoformat()
            assert '2021-10-01'<=day<='2025-06-30' and k not in verified,(k,day)
            verified[k]=day
    assert set(verified)==set(allowed)
    return verified
def rows(b,z,keys):
    return [[gemmi.cif.as_string(v) for v in r] for r in b.find('_'+z+'.',keys.split())]
def targets():
    checked=dates()
    for k,c in allowed.items():
        p=raw/(k+'.cif')
        assert p.resolve()==p
        b=gemmi.cif.read(str(p)).sole_block()
        assert b.find_value('_entry.id').upper()==k
        first=[d for i,d in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']
        assert first==[checked[k]],(k,first,checked[k])
        yield k,c,checked[k],b,p
if __name__=='__main__':
    for k,c,date,b,p in targets():
        print(k,date,rows(b,'exptl','method'),rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list'))
        print(rows(b,'struct_asym','id entity_id'),rows(b,'pdbx_entity_nonpoly','entity_id comp_id'),rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code'))
        print([r for r in rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_atom_id ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_atom_id pdbx_dist_value') if r[0]!='metalc'][:5])
