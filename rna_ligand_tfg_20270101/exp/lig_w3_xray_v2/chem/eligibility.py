"""Read only the authorized CIFs after the release metadata gate."""
import csv, datetime, hashlib, os
from pathlib import Path
import gemmi
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
root=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
release=root/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
raw=root/'template_data/mmcif'
allowed=dict(zip("7WIE 8HB8 8K7W 7EDL 7V2Z 8JOZ 8TG4 8KBF 9BUN".split(),"7DG NMN 2ZY GET ATP SFG 9SO OJC FH8".split(),strict=True))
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
