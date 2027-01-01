"""Reference-domain oracle direction checks. All and clean mid points retain rejected steps."""
from base75 import *
from statistics import median,mean
ACTIVE=('type','geo','dist','TrueForce','J_perm_DA','J_shift_stack','J_ortho_stack','NonSpec_Compress')
CONTROLS=ACTIVE+('RepulsionOnly','Reverse','Random')
PRIMARY=('type','geo','dist','RepulsionOnly','TrueForce')
def assess(r):
    layer,name=r['layer'],r['name']
    group=next(z for z in rows('groups.tsv') if z['name']==name)
    assert sha(r['file'])==r['sha256']
    d=fetch(r['file']);a=fetch(f'data/{name}_ref.npz')
    assert t.equal(a['hard'],d['hard']) and t.equal(a['bin']==1,d['moved_mask'])
    arms=[k[6:] for k in d if k.startswith('delta_')]
    assert set(CONTROLS)<=set(arms)
    for clean in ('clean','all'):
        keep=d['moved_mask']&(~d['hard'] if clean=='clean' else True)
        for kind,index in [('both',None),('rigid',0),('flex',1)]:
            mask=keep if index is None else keep & (a['kind']==index)
            N=int(mask.sum())
            if N==0 and kind!='both':continue
            def get(tag,k):return d[tag+'_'+k][mask]
            def med(z):return median(z.tolist()) if N else 0.
            tf=get('step','full');attr=get('att','full')
            def valid(u,v):
                return (u>1.e-7)&(v>1.e-7)&(u>=.95*v)&(u<=1.05*v)
            all_match=t.ones_like(attr,dtype=t.bool)
            for k in ACTIVE:
                all_match &= valid(get('step',k),tf)&valid(get('att',k),attr)&(get('gap',k)>=.1*attr)
            for k in arms:
                u,v,step,delta=[get(tag,k) for tag in ('att','gap','step','delta')]
                active=valid(step,tf)&valid(u,attr)&(v>=.1*attr)
                accepted=(step>1.e-7)
                drop=int(((delta<0)&accepted).sum())
                rate=drop/max(1,N)
                dm=med(delta)
                assert step.max().item()<=.100001 if N else True
                yield dict(layer=layer,name=name,split=group['split'],block=group['block'],mask=clean,kind=kind,arm=k,n=N,
                  nonzero=int(accepted.sum()),improved=drop,rate=rate,med_delta=dm,qualified=int(rate>=.6 and dm<=-.02),
                  median_step=med(step),max_step=max(step.tolist(),default=0.),median_att=med(u),median_gap=med(v),
                  dose_ok=int(valid(step,tf).sum()),att_ok=int(valid(u,attr).sum()),dir_ok=int((v>=.1*attr).logical_and(attr>1e-7).sum()),
                  identifiable=int(active.sum()),jointly_identifiable=int(all_match.sum()))
def groups(q):
    groups=collections.defaultdict(list)
    for r in q:
        if r['kind']=='both':
            groups[tuple(r[k] for k in ('layer','split','mask','arm','block'))].append(r)
    for (layer,s,m,arm,block),v in groups.items():
        rate=mean(r['rate'] for r in v);dm=median(r['med_delta'] for r in v)
        yield dict(layer=layer,split=s,mask=m,arm=arm,block=block,n=sum(r['n'] for r in v),
            rate=rate,med_delta=dm,qualified=int(rate>=.6 and dm<=-.02),
            all_target_pass=int(all(r['qualified'] for r in v)),
            joint_n=sum(r['jointly_identifiable'] for r in v),identifiable=sum(r['identifiable'] for r in v))
def main():
    guard()
    q=list(itertools.chain.from_iterable(assess(r) for r in rows('scored.tsv')))
    v=list(groups(q));dump('direction_target.tsv',q);dump('direction_family.tsv',v)
    main=[];gate=[]
    for layer,s in (('main','dev'),('main','w0'),('joint','dev')):
        for m in ('clean','all'):
            h=collections.defaultdict(list)
            for r in v:
                if (r['layer'],r['split'],r['mask'])==(layer,s,m):h[r['arm']].append(r)
            rates={arm:mean(r['rate'] for r in w) for arm,w in h.items()}
            for arm,w in h.items():
                main.append(dict(layer=layer,split=s,mask=m,arm=arm,groups=len(w),pass_groups=sum(r['qualified'] for r in w),
                   macro=rates[arm],diff_pp=(rates['full']-rates[arm])*100,
                   n=sum(r['n'] for r in w),identified=sum(r['identifiable'] for r in w),
                   joint=sum(r['joint_n'] for r in w)))
            p=h['full'];n=sum(r['n'] for r in p)
            passed=sum(r['qualified'] for r in p)
            dose=sum(r['joint_n'] for r in p)
            best=max(CONTROLS,key=rates.get)
            margin=rates['full']-rates[best]
            gate.append(dict(layer=layer,split=s,mask=m,passed=passed,groups=len(p),macro=rates['full'],
                  worst_seed=min(rates[f'full_{i}'] for i in (7501,7502,7503)),rep=rates['RepulsionOnly'],
                  hand=rates['TrueForce'],strongest=best,max_control=rates[best],min_delta_pp=100*margin,
                  min_primary_pp=100*(rates['full']-max(rates[k] for k in PRIMARY)),
                  jointly_identifiable=dose,n=n,local_pass=int(layer=='main' and 4*passed>=3*len(p) and margin>=.05 and dose==n and n>0)))
    dump('direction.tsv',main);dump('direction_gate.tsv',gate)
if __name__=='__main__':main()

