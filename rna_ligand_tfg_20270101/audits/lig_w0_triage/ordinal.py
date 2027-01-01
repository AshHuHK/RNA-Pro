"""Only pre-cutoff training/development IDs, prefiltered against release metadata. Read the audit header alone."""
from pathlib import Path
import csv,json,hashlib,os,re
import gemmi
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
W=D.parents[2]/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222/data'
T=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv')
dates={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader(T.open()) if '1900-01-01'<r['Release Date']<='2021-09-30'}
root=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
other=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/mmcif')
fallback=D.parents[2]/'RFMcoFold_data_recovery_20261202/raw_mmcif_10825'
targets={}
for f in ('train','dev','k23_train'):
    for r in map(json.loads,(W/('omni_temporal_'+f+'.jsonl')).open()):
        name=(r['pdb'] if 'pdb' in r else r['source_id']).upper()
        assert re.fullmatch('[0-9][0-9A-Z]{3}',name) and name in dates and r.get('release_date',dates[name])<='2021-09-30'
        targets.setdefault(name,{})[f]=r.get('release_date','')
def header(p,k):
    marker=b'_pdbx_audit_revision_history.'
    with p.open('rb') as f:
        chunk=f.read(262144)
        assert chunk.splitlines()[0].strip().upper()==('DATA_'+k).encode()
        ix=chunk.find(marker)
        if ix<0 or chunk.find(b'\n#',ix)<0:
            # Some mmCIF exports store audit metadata in a trailer. Parse the revision block only.
            import mmap
            with mmap.mmap(f.fileno(),length=0,access=mmap.ACCESS_READ) as mm:
                q=mm.find(marker,max(0,len(mm)-262144))
                if q<0:q=mm.find(marker)
                if q<0:return
                chunk=mm[max(0,q-120):q+65536]
                ix=chunk.find(marker)
                assert ix>0 and chunk.find(b'\n#',ix)>0
        x=chunk[ix:chunk.find(b'\n#',ix)];tag=b'data_A\n'+(b'loop_\n' if chunk[:ix].rstrip().endswith(b'loop_') else b'')
        block=gemmi.cif.read_string(tag+x+b'\n').sole_block()
        days=[d for n,d in block.find(marker.decode(),['ordinal','revision_date']) if n=='1']
        if len(days)==1:return days[0],hashlib.sha256(x).hexdigest()
assert not (D/'SHA256SUMS').exists()
rows=[]
for k,fs in sorted(targets.items()):
    day=h=src=''
    for p in [root/(k+'.cif'),other/(k.lower()+'.cif'),fallback/(k.lower()+'.cif')]:
        if not p.is_file():continue
        q=header(p,k)
        if q:
            src=str(p);day,h=q;break
    rows.append(dict(id=k,streams=','.join(fs),record_date=max(fs.values()),index_date=dates[k],ordinal1=day,sha_audit_block=h,source=src))
print('coverage',sum(bool(v['ordinal1']) for v in rows),len(rows),'max',max(v['ordinal1'] for v in rows))
for f in ('train','dev','k23_train'):
    z=[v for v in rows if f in v['streams'].split(',')]
    print(f,len(z),sum(bool(v['ordinal1']) for v in z),max(v['ordinal1'] for v in z))
for v in rows:
    if v['ordinal1'] and (v['ordinal1']!=v['index_date'] or (v['record_date'] and v['record_date']!=v['ordinal1'])):print(v['id'],v['ordinal1'],v['index_date'],v['record_date'])
assert not any(v['ordinal1']>'2021-09-30' for v in rows)
with (D/'ordinal.tsv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
