"""Only file keys, fold assignments and 2D candidate edges. No measured coordinates."""
import csv, json, zipfile
from pathlib import Path
base = Path(__file__).resolve().parents[3]/'work_rfmcofold_v4_g4_20261230'
r = base/'results'
keys = {x:set(zipfile.ZipFile(r/(x+'.npz')).namelist()) for x in ('cwh','canonical')}
cand=json.loads((r/'frozen_candidates.json').read_text())
joint=json.loads((base/'phase1/joint/predictions.json').read_text())
print('id\tteacher\tOOF_pair_files\tfrozen_count\tjoint\tfirst_directed_edges\tlt4_in_first')
with (r/'routes.tsv').open() as f:
    for row in csv.DictReader(f,delimiter='\t'):
        name=row['id']
        if name[:4] in ('8VV2','9HRD','9HRF','9HRG'): continue
        t=row['teacher']
        ok=t in ('fold1','fold2','fold3') and all(t+'_'+name+'.npy' in s for s in keys.values())
        first=(cand.get(name) or [{}])[0]
        edges=[(u,v) for ring in first.get('rings',[]) for u,v in zip(ring,ring[1:]+ring[:1])]
        print(name,t,int(ok),len(cand.get(name,[])),int(name in joint),len(edges),sum(abs(i-j)<4 for i,j in edges),sep='\t')
