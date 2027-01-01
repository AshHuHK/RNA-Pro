from pathlib import Path
import csv,hashlib,json,re
import gemmi
D=Path(__file__).resolve().parent
R=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
C=D.parents[1]/'exp/lig_a42_audit'
days={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader((R/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv').open()) if '1900-01-01'<r['Release Date']<='2021-09-30'}
refs={r['pdb']:r for r in csv.DictReader((C/'candidates.tsv').open(),delimiter='\t')}
with (D/'pre_support.tsv').open('x') as f:
 print('query','pre','ordinal1','same_RNA','same_CCD','title','sha256',sep='\t',file=f)
 for q,k in [('7E9I','3GCA'),('7TD7','2HOO'),('8Q6N','7ELP'),('8U5J','6E8T'),('8D28','1EHT'),('9BZC','4XW7'),('8VQV','4XW7'),('8K7W','5OB3')]:
    assert k in days
    p=R/'template_data/mmcif'/(k+'.cif')
    if not p.is_file():
        p=R/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA'/(k.lower()+'.cif')
    if not p.is_file():print('unavailable',k);continue
    b=gemmi.cif.read_file(str(p)).sole_block()
    assert [v for i,v in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if i=='1']==[days[k]]
    title=' '.join(gemmi.cif.as_string(b.find_value('_struct.title')).split())
    mols=list(b.find_values('_pdbx_entity_nonpoly.comp_id'))
    seqs=[''.join(gemmi.cif.as_string(z).split()) for t,z in b.find('_entity_poly.',['type','pdbx_seq_one_letter_code_can']) if gemmi.cif.as_string(t)=='polyribonucleotide']
    r=refs[q]
    print(q,k,days[k],r['seq'] in seqs,r['ligand'].split('*')[0] in mols,title,hashlib.sha256(p.read_bytes()).hexdigest(),sep='\t',file=f)
