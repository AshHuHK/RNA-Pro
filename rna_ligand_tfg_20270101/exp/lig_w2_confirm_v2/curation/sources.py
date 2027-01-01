"""Read only requested public candidate structures after local release and sha gates."""
import csv, os, hashlib, io, json, sys, re
from pathlib import Path
import gemmi
assert sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
D=Path(__file__).resolve().parent
T=D.parents[2]
root=T.parent
B=T/'audits/lig_b43_review'
A=T/'exp/lig_a42_audit'
U=T/'exp/lig_w1_rfm_pure21/prep'
assert Path(os.environ['TMPDIR']).resolve().parent==D
assert Path(os.environ['XDG_CACHE_HOME']).resolve().parent==D
BASE=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
DATES=BASE/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
MM=BASE/'template_data/mmcif'
TARGETS={'7KVU':'2ZY','7FHI':'53D','8ZNQ':'NAZ','7RWR':'FMN','8T5O':'TAC','7WII':'NPR','8ZAU':'GUN','9IWF':'XAN'}
inputs={}
def pin(p,h=None):
    with p.open('rb') as f:s=hashlib.file_digest(f,'sha256').hexdigest()
    if h:assert h==s,p
    inputs[str(p.relative_to(root) if p.is_relative_to(root) else p)]=s
    return s
def tab(p,h=None,delim='\t'):
    pin(p,h)
    with p.open() as f:return list(csv.DictReader(f,delimiter=delim))
def rows(b,t,cols):
    return [[gemmi.cif.as_string(v) for v in r] for r in b.find('_'+t+'.',cols.split())]
def norm(q):return ''.join(q.split()).upper()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
calendar=[(r['Entry ID'],r['Release Date']) for r in tab(DATES,'66b99fab2a2a38e5c262894a3b2dc386aeafd5832185c099d8d72face353c6f9',',') if r['Entry ID'] in TARGETS]
assert len(calendar)==len(TARGETS) and set(dict(calendar))==set(TARGETS)
assert all('2021-10-01'<=d<='2025-06-30' for k,d in calendar)
dates=dict(calendar)
metadata={q['pdb']:q for q in tab(A/'candidates.tsv','a7834fdc2461ea0e53fb7c610421843f6647c3e841ebf00064fd31cad6d7d5b5') if q['pdb'] in {*TARGETS,'8Q6N'}}
assert all(metadata[k]['ordinal1']==dates[k] for k in TARGETS)
def open_cif(k):
    assert k in TARGETS and '2021-10-01'<=dates[k]<='2025-06-30'
    p=MM/(k+'.cif')
    assert p.resolve().parent==MM.resolve() and p.name==k+'.cif'
    pin(p,metadata[k]['sha256'])
    b=gemmi.cif.read_file(str(p)).sole_block()
    assert rows(b,'entry','id')==[[k]]
    rev=rows(b,'pdbx_audit_revision_history','ordinal revision_date')
    assert [v for i,v in rev if i=='1']==[dates[k]] and min(z for _,z in rev)==dates[k]
    return b
