"""Only release-allowlisted local candidates. No reference scoring."""
import sys,json,csv,hashlib,re,collections
from pathlib import Path
import gemmi
here=Path(__file__).resolve().parent
root=here.parents[2]
raw=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
cache=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/common/release_date_cache.json')
dates={}
with open('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv') as f:
    for r in csv.DictReader(f):
        if '2021-09-30'<r['Release Date']<='2025-06-30':
            dates[r['Entry ID'].lower()]={'release_date':r['Release Date']}
nc=root/'work_rfmcofold_nc_bench_20261227'
ions=set('K NA MG MN AG HG IR IR3 IRI ZN LI CA BA SR CS NH4 CO NI CD RB CU FE FE2 CL BR I'.split())
water=set('HOH DOD WAT'.split())
background=set('EDO SO4 PO4 MPD GOL EOH PEG PGE PG4 FMT ACT BME TRS CAC DMS MES EPE HEP EDO 1PE BOG TLA ACO P6G DTT'.split())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def words(seq,k=20):return {seq[i:i+k] for i in range(len(seq)-k+1)}
train=set()
for f in (nc/'train_nc_data/train_pre2021_dual_nc.jsonl',nc/'monomer_hr/train_pre2021_monomers_nc.jsonl'):
    rs=[json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    assert all(r['release_date']<='2021-09-30' for r in rs)
    for r in rs:
        for q in ([c['sequence'] for c in r['chains']] if 'chains' in r else [r['sequence']]):train.update(words(q))
    print(f.name,len(rs),min(r['release_date'] for r in rs),max(r['release_date'] for r in rs))
def rows(b,z,keys):
    return [[gemmi.cif.as_string(v) for v in r] for r in b.find(z+'.',keys.split())]
def val(b,key):return gemmi.cif.as_string(b.find_value(key) or '?')
def candidate(p,release):
    b=gemmi.cif.read(str(p)).sole_block()
    if val(b,'_entry.id').upper()!=p.stem:return
    actual=[day for i,day in rows(b,'_pdbx_audit_revision_history','ordinal revision_date') if i=='1']
    if actual!=[release]:return
    poly=rows(b,'_entity_poly','entity_id type pdbx_seq_one_letter_code_can pdbx_seq_one_letter_code')
    if not poly or any(x[1]!='polyribonucleotide' for x in poly):return
    poly.sort(key=lambda x:len(x[2]),reverse=True)
    eid,_,seq,plain=poly[0]
    seq=''.join(seq.split())
    plain=''.join(plain.split())
    if not 15<=len(seq)<=185 or set(seq)-set('ACGU'):return
    asym=collections.Counter(t for a,t in rows(b,'_struct_asym','id entity_id'))
    non=rows(b,'_pdbx_entity_nonpoly','entity_id comp_id')
    allids={c:asym[i] for i,c in non if c not in water}
    lig=set(allids)-ions-background
    ion=set(allids)&ions
    if not lig and not ion:return
    con={u for t,c,d in rows(b,'_struct_conn','conn_type_id ptnr1_label_comp_id ptnr2_label_comp_id') if t.startswith('coval') for u in (c,d)}
    def join(ids):return ','.join(f'{k}*{allids[k]}' for k in sorted(ids))
    return dict(pdb=p.stem,ordinal1=release,L=len(seq),copies=sum(asym[x[0]] for x in poly),standard=int(seq==plain),
        ligand=join(lig),ion=join(ion),additives=join(set(allids)&background),linked=','.join(sorted(lig&con)),
        resolution=val(b,'_refine.ls_d_res_high'),NC_pool20=len(words(seq)&train),
        MHR_cache=int((nc/'stage2_nc_v2/preds_monomer_hr'/('mhr_'+p.stem.lower()+'_A.npz')).is_file()),
        title=' '.join(val(b,'_struct.title').split()),seq=seq,sha256=sha(p),entities=len(poly),mod=",".join(re.findall(r"\(([^)]*)\)",plain)))
records=[]
n=0
for pdb in sorted(dates):
    day=dates[pdb].get('release_date','')
    if not day or not ('2021-09-30'<day<='2025-06-30') or not re.fullmatch('[0-9a-z]{4}',pdb):continue
    p=raw/(pdb.upper()+'.cif')
    if not p.is_file() or p.stat().st_size>6000000:continue
    n+=1
    try:row=candidate(p,day)
    except (ValueError,IndexError,RuntimeError) as e:
        print("invalid CIF skipped",p.stem,type(e).__name__)
        continue
    if row:records.append(row)
print('eligible by date and size',n,'RNA candidates',len(records),'with ligand token',sum(bool(r['ligand']) for r in records))
with (here/'candidates.tsv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(records)

