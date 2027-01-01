"""Pre-cutoff metadata census, strict calendar before path lookup."""
from pathlib import Path
import os,re,sys,hashlib,json,csv,itertools,collections,math
import gemmi
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
T=D.parents[1]
C=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
P=C/'template_data/mmcif'
CAL=C/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cat(b,name,keys):
    return [tuple(gemmi.cif.as_string(x) for x in row) for row in b.find('_'+name+'.',keys.split())]
def val(b,s):return gemmi.cif.as_string(b.find_value('_'+s) or '?')
def table(file,rows):
    rows=list(rows)
    with (D/file).open('x') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if type(v) in (list,dict,tuple) else v for k,v in r.items()})
def read(file):
    with (D/file).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def guard():
    assert not (D/'SHA256SUMS').exists() and not (T/'STOP').exists() and not (T/'PAUSE').exists()
assert sha(CAL)=='66b99fab2a2a38e5c262894a3b2dc386aeafd5832185c099d8d72face353c6f9'
with CAL.open() as f:
    dates={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader(f) if '1900-01-01'<r['Release Date']<='2021-09-30'}
def path(k):
    assert re.fullmatch('[A-Z0-9]{4}',k) and dates[k]<='2021-09-30'
    return P/(k+'.cif')
def get(k):
    f=path(k);assert f.resolve().parent==P.resolve()
    b=gemmi.cif.read_file(str(f)).sole_block()
    assert b.name.upper()==k and val(b,'entry.id').upper()==k
    assert [day for i,day in cat(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[dates[k]]
    return b
def stream(b):
    t={v for v, in cat(b,'entity_poly','type')}
    if 'polyribonucleotide' not in t:return 'other'
    if len(t)==1:return 'RNA'
    if t.issubset({'polyribonucleotide','polypeptide(L)','polypeptide(D)'}):return 'RNP'
    return 'mixed'
def out_scope(b):
    meta=' '.join([val(b,'struct.title'),val(b,'struct_keywords.pdbx_keywords')]+[i for tag in ['_entity.pdbx_description','_entity_src_nat.pdbx_organism_scientific','_entity_src_gen.pdbx_gene_src_scientific_name','_pdbx_entity_src_syn.organism_scientific','_citation.title'] for i in b.find_values(tag)])
    return bool(re.search(r'virus|viral|viroid|HIV|HCV|HBV|dengue|phage|covid|SARS|mers-cov|ebola|herpes|hepatitis|influenza|pathogen|toxin|anthracis|tuberculosis|ricin\b|botulin|vaccinia|variola|poliomyelitis|zika|ribozyme from HDV|\bHDV\b|cholerae|pestis\b|salmonella|aureus|pseudomonas|smallpox|corona[- ]?vir',meta,re.I))
DROP=set('HOH WAT DOD K NA MG MN AG HG IR IR3 IRI ZN LI CA BA SR CS NH4 CO NI CD RB CU FE FE2 CL BR I TL SO4 PO4'.split())
BUFFER=set('EDO MPD GOL EOH PEG PGE PG4 FMT ACT BME TRS CAC DMS MES EPE HEP 1PE BOG TLA ACO P6G DTT'.split())
