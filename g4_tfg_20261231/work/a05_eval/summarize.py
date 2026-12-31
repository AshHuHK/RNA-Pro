import csv,statistics
from pathlib import Path
def get(name):
    with (Path(__file__).resolve().parent/name).open() as h:
        return list(csv.DictReader(h,delimiter='\t'))
rows=get('batch.tsv')
def n(r,key):return int(r[key])
print('total/median diffusion_s',sum(float(r['seconds']) for r in rows),statistics.median(float(r['seconds']) for r in rows))
for name in dict.fromkeys(r['id'] for r in rows):
    t=[r for r in rows if r['id']==name]
    assert len(t)==3
    print(name,'hits valid safety lt15 lt20 gt2',[(n(r,'hits'),n(r,'valid'),n(r,'safety_ok'),n(r,'lt15'),n(r,'lt20'),n(r,'gt2')) for r in t])
    print('mean ring recall',statistics.mean(n(r,'valid')/n(r,'rings') for r in t),
          'safe',statistics.mean(n(r,'valid')/n(r,'rings')*n(r,'safety_ok') for r in t))
print('n_safe_with_valid',sum(n(r,'valid')>0 and n(r,'safety_ok')==1 for r in rows))
for r in get('ions.tsv'):
    print(r['id'],r['arm'],'hits / valid / lt15 / lt20 / gt2 / chirality / ranking / min RNA distance',
          *(r[k] for k in ('hits','valid','lt15','lt20','gt2','c1_nonpos','ranking_score','min_ion_RNA_A')))
