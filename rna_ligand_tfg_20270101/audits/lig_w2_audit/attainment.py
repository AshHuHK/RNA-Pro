"""After rank lock, verify graph precision and whether edges occur in terminal models."""
from lig import *
def edgecheck():
    r=load(X/'blind_scores.json');assert len(r)==144
    raw=load(A/'blind.json');quality=[];effective=[]
    for k in W0:
        valid=L.resolved(k,L.reference(k)[0])
        def select(edges,shift=0):
            return {(i+shift,j+shift,c) for i,j,c in edges if i+shift in valid and j+shift in valid}
        gold=select(load(X/'lw'/(k+'.json'))['joint'])
        armsets={n:select(edges,1) for n,edges in raw[k].items()}
        for name,ss in armsets.items():
            v=L.lw_metrics(gold,ss,valid,'')
            quality.append(dict(id=k,graph=name,edges=len(raw[k][name]),valid_nt=len(valid),**v))
        prior=armsets['blind']
        for q in r:
            if q['target']!=k:continue
            got=select(load(X/'lw'/(q['pose_sha']+'.json'))['joint'])
            for kind in ['cww','nc17']:
                f=lambda a:{e for e in a if (e[2]=='cWW')==(kind=='cww')}
                assert len(f(got&gold))==q[kind+'_tp']
                effective.append(dict(target=k,seed=q['seed'],state=q['state'],arm=q['arm'],type=kind,
                        prior_correct=len(f(prior&gold)),prior_other=len(f(prior-gold)),
                        realized_correct=len(f(prior&gold&got)),realized_other=len(f((prior-gold)&got)),
                        observed_other_true=len(f((got&gold)-prior))))
    return quality,effective
def check(v,source,keys):
    a=read(A/'checks_all'/source);assert len(v)==len(a)
    project=lambda x:tuple(str(x[k]) for k in keys)
    m={project(x):x for x in a};assert len(m)==len(v)
    for q in v:
        t=m[project(q)]
        for k,z in q.items():
            assert ('' if z is None else str(z))==t[k],(q,k,t[k])
if __name__=='__main__':
    quality,data=edgecheck()
    check(quality,'graph_quality.tsv',['id','graph'])
    check(data,'attainment.tsv',['target','seed','state','arm','type'])
    table(X/'quality.tsv',quality);table(X/'delivered.tsv',data)
    for kind in ['cww','nc17']:
        for a in ARMS:
            q=[x for x in data if x['arm']==a and x['type']==kind and x['state']=='with_rollback']
            print(kind,a,*[sum(x[t] for x in q) for t in ('realized_correct','prior_correct','realized_other','prior_other','observed_other_true')])
