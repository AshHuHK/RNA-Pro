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

def native(folder,data):
    board=[];loo=[];deltas=[]
    for m in ['v2','v1def']:
        pool=[r for r in data if r['base']==m and r['arm']=='NoForce']
        assert len(pool)==72
        for sample in ('top1','pooled','20270101','20270102','20270103'):
            z=[r for r in pool if sample=='pooled' or (sample=='top1' and r['native_top1']) or str(r['seed'])==sample]
            assert len(z)==(72 if sample=='pooled' else 24) and len({r['family'] for r in z})==8
            groups={t:sorted([r for r in z if r['state']==t],key=key) for t in states}
            x=groups['raw']
            for t,y in groups.items():
                assert list(map(key,x))==list(map(key,y))
                gain=[q['target'] for p,q in zip(x,y) if q['valid'] and not p['valid']]
                loss=[q['target'] for p,q in zip(x,y) if p['valid'] and not q['valid']]
                row=dict(base=m,sample=sample,state=t,**stats(y),wins=','.join(gain),losses=','.join(loss),
                         dvalid=len(gain)-len(loss),dpli=avg(y,'pli')-avg(x,'pli'),
                         severe_new=sum(q[k]>p[k] for p,q in zip(x,y) for k in ['full15','full20','lig_chiral_fail','lig_ez_fail','tetra_fail','bond_bad','break_link','short_link']),
                         safety_loss=sum(p['safe'] and not q['safe'] for p,q in zip(x,y)))
                board.append(row)
                if sample!='top1' or t=='raw':continue
                for p,q in zip(x,y):
                    deltas.append(dict(base=m,state=t,target=p['target'],seed=p['seed'],family=p['family'],
                        **{phase+'_'+k:r[k] for phase,r in [('before',p),('after',q)] for k in ('valid','safe','pb_pass','full20','lrms','pli','pocket_c1','lddt30','clashscore')},
                        dpli=q['pli']-p['pli'],dlrms=q['lrms']-p['lrms']))
                for r in y:
                    a,b=[[u for u in seq if u['family']!=r['family']] for seq in (x,y)]
                    assert len(a)==len(b)==7
                    loo.append(dict(base=m,state=t,excluded=r['target'],family=r['family'],n=len(a),
                                    dvalid=sum(u['valid'] for u in b)-sum(u['valid'] for u in a),
                                    dpli=avg(b,'pli')-avg(a,'pli')))
    out(folder/'d4.tsv',board);out(folder/'top1_changes.tsv',deltas);out(folder/'drop_family.tsv',loo)
    for r in board:
        if r['sample'] in ('top1','pooled'):
            print(*(r[k] for k in 'base sample state n valid safe pb_pass full20 full15 outside_narrow wins losses dpli severe_new safety_loss'.split()))

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('native','all')
    data=load(D/'eval'/mode/'poses.json')
    assert len(data)==(144 if mode=='native' else 279)
    folder=D/('checks_'+mode)
    a=audit(data)
    out(folder/'decision_audit.tsv',a)
    print('records',len(data),'trajectories',len(a),'skipped',sum(r['skipped'] for r in a),'rolled',sum(r['rollback'] for r in a))
    native(folder,data)
