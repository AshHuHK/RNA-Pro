"""OOF boundaries. Read three verified training manifests and use ordinal-1 dates for only the approved panel."""
from pathlib import Path
import os,sys,json
D=Path(__file__).resolve().parent;T=D.parents[1];ROOT=T.parent;B=D.parent/'b03_panel_audit'
sys.path.insert(0,str(B))
from census import sha,tsv,table,load
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (D/'SHA256SUMS').exists()
pan={r['id']:r for r in tsv(B/'Post21.tsv')}
assert len(pan)==12 and all('2021-09-30'<row['ordinal1']<='2025-06-30' for row in pan.values())
v=load(ROOT/'RFMcoFold_v4_recap_20261230/verified_checkpoints.json')
pred=load(D/'oof_candidates.json')
assert sha(D/'oof_candidates.json')=='0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a'
rows=[]
for teacher in ['fold1','fold2','fold3']:
    spec=v['teachers'][teacher]['manifest'];file=Path(spec['path'])
    assert file.name==f'v4_{teacher}_train.jsonl' and sha(file)==spec['sha256']
    with file.open() as f:
        pdb={r['pdb_id'].upper() for r in map(json.loads,f) if r['source']=='PDB'}
    assert not pdb.intersection({'8VV2','9HRD','9HRF','9HRG'})
    known=sorted(k for k in pan if k[:4] in pdb)
    for key,d in pan.items():
        if d['teacher']!=teacher:continue
        assert key not in known and key[:4] not in pdb and pred[key]['fold']==teacher
        fam=[k for k in known if pan[k]['family']==d['family']]
        later=[k for k in known if pan[k]['ordinal1']>d['ordinal1']]
        rows.append(dict(id=key,fold=teacher,ordinal1=d['ordinal1'],clean18=d['clean18'],same_pdb=False,
            shared18=d['shared18'],same_panel_family=fam,n_other_Post21=len(known),later_panel=later,
            latest_panel_date=max((pan[k]['ordinal1'] for k in known),default=''),Post21_in_train=known,train_sha=spec['sha256']))
assert len(rows)==11
table(D/'oof_scope.tsv',sorted(rows,key=lambda r:r['id']))
for group,r in [('all',rows),('clean18',[x for x in rows if x['clean18']=='True'])]:
    print(group,len(r),{name:sum(bool(x[name]) for x in r) for name in ('same_panel_family','later_panel','Post21_in_train')})
