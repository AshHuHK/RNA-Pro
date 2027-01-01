"""Offline only, after reference-free prediction and ranking freeze.
Compare blind edges with reference consensus to distinguish prediction
quality and ability of the 3D sampler to implement correct constraints.
Never use this script as a generator of priors.
"""
import os,sys
from collections import defaultdict
from statistics import mean
from audit_states import D,sha,load,out
assert __debug__ and not os.environ['CUDA_VISIBLE_DEVICES']
assert (D/'ranks.sha256').is_file() and (D/'poses.sha256').is_file()
for name in ['poses.sha256','ranks.sha256','plan.sha256','engine.sha256']:
    for line in (D/name).read_text().splitlines():
        h,p=line.split('  ',1);assert sha(D/p)==h
data=load(D/'eval/all/poses.json')
assert len(data)==144 and all(r['probe_ok'] and r['pb_complete'] for r in data)
tr=D.parents[1]/'audits/lig_w0_triage'
sys.path.insert(0,str(tr))
import lig_eval_core as C
z=load(D/'blind.json')
assert set(z)=={'7EOI','8D28','8KHH','9BZC'}
ref={}
for line in (tr/'annotations.jsonl').read_text().splitlines():
    a=C.json.loads(line)
    if a['id'] in z:ref[a['id']]=a['joint']
assert set(z)==set(ref)
graphs=[];follow=[]
for k,v in z.items():
    valid=C.resolved(k,C.reference(k)[0])
    actual={tuple(e) for e in ref[k] if set(e[:2])<=valid}
    for name,edges in v.items():
        e=[(i+1,j+1,c) for i,j,c in edges]
        r=C.lw_metrics(ref[k],e,valid,'')
        graphs.append(dict(id=k,graph=name,edges=len(e),valid_nt=len(valid),**r))
    prior={(i+1,j+1,c) for i,j,c in v['blind'] if {i+1,j+1}<=valid}
    for r in data:
        if r['target']!=k:continue
        outedges={tuple(e) for e in load(D/'eval'/r['annotation_file'])['joint'] if set(e[:2])<=valid}
        assert C.lw_metrics(ref[k],outedges,valid,'')['nc17_f1']==r['nc17_f1']
        for tag,test in [('cww',True),('nc17',False)]:
            delivered={e for e in prior if (e[2]=='cWW')==test}
            correct=delivered&actual;incorrect=delivered-actual
            follow.append(dict(target=k,seed=r['seed'],state=r['state'],arm=r['arm'],type=tag,
                  prior_correct=len(correct),prior_other=len(incorrect),
                  realized_correct=len(correct&outedges),realized_other=len(incorrect&outedges),
                  observed_other_true=len({e for e in (outedges&actual)-delivered if (e[2]=='cWW')==test})))
out(D/'checks_all/graph_quality.tsv',graphs)
out(D/'checks_all/attainment.tsv',follow)
for r in graphs:print(r['id'],r['graph'],r['edges'],*(r[k] for k in 'cww_tp cww_pred cww_true nc17_tp nc17_pred nc17_true'.split()))
for tag in ['cww','nc17']:
    for a in ['NoForce','Blind_RFM_PurePre21_TFG','J_2D_shuf','NonSpec_Compress']:
        items=[q for q in follow if q['type']==tag and q['state']=='with_rollback' and q['arm']==a]
        assert len(items)==12
        print(tag,a,*(sum(q[t] for q in items) for t in ('realized_correct','prior_correct','realized_other','prior_other','observed_other_true')))
