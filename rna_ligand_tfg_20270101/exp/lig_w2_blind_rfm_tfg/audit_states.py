"""Offline consistency checks and pre-specified paired summaries. No model imports."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,hashlib,json,sys,statistics as st
import numpy as np
D=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def out(path,rows):
    assert rows
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x') as f:
        w=csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def key(r):
    return r['base'],r['target'],str(r['seed']),r['arm']
def avg(a,k):
    z=[r[k] for r in a if r.get(k) is not None]
    return st.mean(z) if z else None
states=['raw','fixed_budget','with_rollback']
counts='geo2 geo4 valid valid4 safe pb_pass full15 full20 outside_narrow tetra_fail lig_chiral_fail lig_ez_fail bond_bad break_link short_link'.split()
metrics='lrms pocket_c1 c1 pli lddt30 ligand_contact_f1 cww_f1 nc17_f1 clashscore probe_worst'.split()
def stats(rows):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in counts},**{k:avg(rows,k) for k in metrics})
def audit(data):
    grouped=defaultdict(dict)
    for r in data:
        assert r['state'] not in grouped[key(r)]
        grouped[key(r)][r['state']]=r
    checked=[]
    for (m,k,s,a),v in sorted(grouped.items()):
        base=D/'poses'/m/k/s/a
        p=load(base/'polish.json')
        assert set(v)==set(states)
        assert all(r['probe_ok'] and r['pb_complete'] and r['pb_n']==22 and r['horn_delta']<.001 for r in v.values())
        for tag,r in v.items():
            assert p[tag+'_sha']==sha(base/(tag+'.npz'))==r['pose_sha']
            info=p['raw' if tag=='raw' or (tag=='with_rollback' and p['rollback']) else 'fixed_budget']
            for x,y in (('nb20','full20'),('nb15','full15'),('narrow','outside_narrow'),('bond_bad','bond_bad'),('flipped','tetra_fail'),('safe','safe')):
                assert info[x]==r[y],(m,k,s,a,tag,x,info[x],r[y])
            assert all(info['chem'][j]==r[j] for j in ('pb_pass','stereo_ok','lig_chiral_fail','lig_ez_fail','pb_complete'))
        original=v['raw'];end=v['with_rollback']
        assert p['skipped']==original['safe'] and p['rollback']==bool(p['why'])
        assert not (p['skipped'] and p['rollback'])
        fixed=p['fixed_budget']
        if p['skipped'] or p['rollback']:
            assert original['pose_sha']==end['pose_sha']
        else:
            assert end['safe'] and end['outside_narrow']==0
            assert fixed['max_move']<=1.48001 and fixed['lig_move']<=.22001
        assert end['pose_sha']==v['raw' if p['rollback'] else 'fixed_budget']['pose_sha']
        assert not original['safe'] or end['safe']
        assert all(end[j]<=original[j] for j in counts[6:])
        checked.append(dict(base=m,target=k,seed=s,arm=a,skipped=p['skipped'],rollback=p['rollback'],
                           why=','.join(p['why']),native_top1=original['native_top1'] and a=='NoForce',
                           **{f:fixed[f] for f in ('max_move','lig_move','rms_move','lig_internal_delta_max',
                             'volume_delta_max','volume_min_signed','link_min','link_max','rr_min','rl_min','ll_min','rl_pb_margin')},
                           **{t+'_'+f:v[t][f] for t in states for f in ('safe','valid','lrms','pb_pass','full20','full15','outside_narrow','pli','lddt30','clashscore')}))
    return checked

