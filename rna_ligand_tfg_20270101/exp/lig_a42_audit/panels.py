"""Manual nominations, before any outcome data. Pair identities refer to longest canonical RNA."""
import csv,hashlib,itertools,json
from pathlib import Path
import gemmi
here=Path(__file__).resolve().parent
raw=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
def table(name):return {r['pdb']:r for r in csv.DictReader((here/name).open(),delimiter='\t')}
c=table('candidates.tsv')
tr=table('candidate_train_ids.tsv')
# All provisional, no ligand counts or ion identities may be mined by the blind model.
draft={
'D1':{
'single':'7E9I 7EOI 7TD7 8K7W 8Q6N 8U5J 8VQV 9BZC',
'fragment':'7MLW',
'assembly':'8D28 8EYU 8KHH 9J6P 9DXL 7MKT',
'multiligand':'8HB8',
'terminal_mod':'7WIB 7KVU 6XKN',
'ensemble_review':'7FHI 8ZNQ 7RWR'},
'D2':{'single':'8ITS','assembly':'7EQJ 8K1E 8K2Z 8Z8U 8ZA0 9JGM','duplex':'8FEO 9MDW'},
'D3':{'43_holo_apo':'8T5O 8TKJ','thiM_holo_apo':'7TD7 8F4O','ZTP_switch':'8VQV 8VVJ','theophylline_switch':'8D28 8D5O'}}
def words(s):return {s[i:i+20] for i in range(len(s)-19)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
records=[]
for panel,tags in draft.items():
    chosen=[]
    for tag,flat in tags.items():
        names=flat.split()
        if panel=='D3':assert len({c[k]['seq'] for k in names})==1
        for k in names:
            r=c[k]; seq=r['seq']
            assert '2021-09-30'<r['ordinal1']<='2025-06-30' and not r['linked']
            if panel=='D1':assert r['ligand'] and seq not in [c[a]['seq'] for a in chosen]
            if panel=='D2':assert not r['ligand'] and r['ion']
            p=raw/(k+'.cif')
            assert sha(p)==r['sha256']
            b=gemmi.cif.read(str(p)).sole_block()
            meth=gemmi.cif.as_string(b.find_value('_exptl.method') or '?')
            other=[a for a in chosen if words(seq)&words(c[a]['seq'])]
            chosen.append(k)
            records.append(dict(panel=panel,tier=tag,pdb=k,method=meth,**{x:r[x] for x in ('ordinal1','L','copies','entities','mod','ligand','ion','NC_pool20','MHR_cache')},
                       prior20=','.join(other),train_split=tr.get(k,{}).get('splits',''),seq_id=hashlib.sha256(seq.encode()).hexdigest(),cif_sha256=r['sha256']))
    print(panel,'records',len(chosen),'distinct representative sequences',len(set(c[k]['seq'] for k in chosen)),
          'with ion flag',sum(bool(c[k]['ion']) for k in chosen),'with exact NC pool 20-mer',sum(int(c[k]['NC_pool20'])>0 for k in chosen),
          'PDB train-id shared',[(k,tr[k]['splits']) for k in chosen if k in tr])
with (here/'draft.tsv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(records)
