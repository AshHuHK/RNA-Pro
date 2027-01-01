"""No structure may be accessed before a date lookup for that exact accession."""
import sys,os,hashlib,csv,io,itertools,json,re
from pathlib import Path
from collections import Counter,defaultdict
import gemmi
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.dont_write_bytecode
D=Path(__file__).resolve().parent
T=D.parents[2]
root=T.parent
assert Path(os.environ['TMPDIR']).resolve().parent==D
assert Path(os.environ['XDG_CACHE_HOME']).resolve().parent==D
base=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
MM=base/'template_data/mmcif'
cal=base/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
priority=dict(zip('7WIE 8HB8 8K7W 7EDL 7V2Z 8JOZ 8TG4 8KBF'.split(),'7DG NMN 2ZY GET ATP SFG 9SO OJC'.split(),strict=True))
requests={**priority,'9BUN':'FH8','8QMH':'W53','8IPM':'SFG','7V9E':'GUN','8K85':'A1EBI'}
inputs={}
def pin(p,h=None):
    with p.open('rb') as f:v=hashlib.file_digest(f,'sha256').hexdigest()
    if h:assert v==h,p
    inputs[str(p.relative_to(root) if p.is_relative_to(root) else p)]=v
    return v
def read(p,h=None,sep='\t'):
    pin(p,h)
    with p.open() as f:return list(csv.DictReader(f,delimiter=sep))
def rows(b,t,n):return [[gemmi.cif.as_string(z) for z in y] for y in b.find('_'+t+'.',n.split())]
def norm(s):return ''.join(s.split())
def words(s):return {s[i:i+20] for i in range(len(s)-19)}
def table(data):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(data[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(data)
    return buf.getvalue()
def put(name,text):
    if sys.argv[1:]==['--emit']:
        assert not (D/'SHA256SUMS').exists()
        with (D/name).open('xb') as f:f.write(text.encode())
    else:assert (D/name).read_bytes()==text.encode(),name
dates=defaultdict(list)
for r in read(cal,'66b99fab2a2a38e5c262894a3b2dc386aeafd5832185c099d8d72face353c6f9',','):
    dates[r['Entry ID']].append(r['Release Date'])
dates={k:a[0] for k,a in dates.items() if len(a)==1 and '2021-10-01'<=a[0]<='2025-06-30' and re.fullmatch('[A-Z0-9]{4}',k)}
assert set(requests)<=set(dates)
w0=read(T/'audits/lig_b43_review/w0_inputs.tsv','c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868')
c4=read(T/'exp/lig_w2_confirm_v2/confirm_inputs.tsv','84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc')
def opening(k):
    assert k in dates and '2021-10-01'<=dates[k]<='2025-06-30' and k in requests
    p=MM/(k+'.cif')
    assert p.resolve().parent==MM.resolve()
    pin(p)
    b=gemmi.cif.read_file(str(p)).sole_block()
    assert rows(b,'entry','id')==[[k]]
    rev=rows(b,'pdbx_audit_revision_history','ordinal revision_date')
    assert [v for i,v in rev if i=='1']==[dates[k]] and min(z for _,z in rev)==dates[k]
    assert rows(b,'exptl','method')==[['X-RAY DIFFRACTION']]
    return b
