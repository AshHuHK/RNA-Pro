"""Independent gates from the raw long tables, after checking the remeasurement receipts."""
from base69 import *
from statistics import median,mean
from fractions import Fraction
from collections import defaultdict,Counter
from decimal import Decimal
root=A/'diagnostic'
panels=sorted(r['id'] for r in read(U/'lig_b43_review/w0_inputs.tsv'))
keys=['w%02d'%i for i in range(1,9)]
target=dict(zip(keys,panels))
true='TrueForce'
controls=['J_perm_DA','J_shift_stack','NonSpec_Compress','RepulsionOnly']
diag='J_ortho_stack';aa=[true]+controls+[diag]
bb=aa+['Reverse','Random']
def records(phase):
    cnt=Counter()
    with (root/('p0'+phase+'.tsv')).open() as f:
        for line in csv.DictReader(f,delimiter='\t'):
            cnt[(line['id'],line['domain'],line['kind'],line['idx'],line['arm'])]+=1
            yield {k:v if k in ['id','domain','kind','arm'] else float(v) for k,v in line.items()}
    assert set(cnt.values())=={1}
def subsets(g,fn):
    s=defaultdict(list)
    for t in g:s[fn(t)].append(t)
    return s
def numeric(g,code):return [t[code] for t in g]
def win(nn,mm):
    u=np.array(numeric(nn,'E'))[:,None]-np.array(numeric(mm,'E'))
    return (np.sum(u<0)+.5*np.sum(u==0))/u.size
def rank(a):
    g=subsets(records('a'),lambda r:(r['id'],r['domain'],r['arm']))
    out=[];reals=[]
    for key,domain,arm in itertools.product(keys,['ref','pred'],aa):
        z=g[key,domain,arm]
        r,=[t for t in z if t['kind']=='real']
        c,=[t for t in z if t['kind']=='crystal']
        a[key,domain,arm]=r
        for subset in ('all','clean'):
            pool=[t for t in z if t['kind'] in ('rigid','flex') and (subset=='all' or not t['hard'])]
            near=[t for t in pool if t['lrms']<2]
            mid=[t for t in pool if 2<=t['lrms']<4]
            by=defaultdict(list);n=0
            for (kind,stratum),z1 in subsets(pool,lambda t:(t['kind'],t['strain'])).items():
                x=[t for t in z1 if t['lrms']<2];y=[t for t in z1 if 2<=t['lrms']<4]
                if x and y:by[kind].append(win(x,y));n+=len(x)*len(y)
            raw=mean([mean(w) for w in by.values()]) if by else None
            ok=bool(by) and min(len(near),len(mid))>=16
            score=raw if ok else .5
            out.append(dict(id=key,k=target[key],domain=domain,arm=arm,split=subset,n=len(pool),near=len(near),mid=len(mid),
                pairs=n,observed=raw,coverage=int(ok),A=score,pass_target=int(ok and score>=.65)))
            if subset=='clean':
                m=median(numeric(near,'E')) if near else None
                ni=median([t['E']-t['I'] for t in near]) if near else None
                reals.append(dict(id=key,k=target[key],domain=domain,arm=arm,real_L=r['lrms'],real_E=r['E'],real_hard=int(r['hard']),
                     n_near=len(near),median_near_E=m,near_better=int(m is not None and m<r['E']),wrong_pred=int(r['lrms']>=2),
                     crystal_E=c['E'],crystal_hard=int(c['hard']),crystal_I=c['I'],real_I=r['I'],
                     median_subtracted=ni,posthoc_I_removed=int(ni is not None and ni<r['E']-r['I'])))
    return out,reals
def weighted(lists):
    samples=sorted((y,Fraction(1,len(x)*len(lists))) for x in lists for y in x)
    total=Fraction(0)
    for i,(value,weight) in enumerate(samples):
        total+=weight
        if total==Fraction(1,2):return (value+samples[i+1][0])/2
        if total>Fraction(1,2):return value
def down(r):return int(r['accepted']==1 and r['D']>1.e-7 and r['dl']<0)
def directions(real):
    s=list(records('b'))
    assert all(t['rna_move']==0 and t['D']<=.10 and abs(t['lrms']+t['dl']-t['after_lrms'])<1.e-5 for t in s)
    groups=subsets(s,lambda t:(t['id'],t['arm']))
    summary=[];realrows=[]
    for k,arm in itertools.product(keys,bb):
        z=groups[k,arm]
        actual=sorted([t for t in z if t['kind']=='real'],key=lambda t:t['idx'])
        assert len(actual)==3
        anchor=real[k,'pred',true]
        assert actual[0]['lrms']==anchor['lrms']
        realrows.append(dict(id=k,k=target[k],arm=arm,was_wrong=int(anchor['lrms']>=2),n_down=sum(map(down,actual)),
                           changes=numeric(actual,'dl'),hit_before=sum(t['lrms']<2 for t in actual),hit_after=sum(t['after_lrms']<2 for t in actual),
                           hard_before=sum(int(t['hard']) for t in actual),hard_after=sum(int(t['hard_after']) for t in actual)))
        for lab in ('all','clean','hard_only'):
            u=[t for t in z if t['kind']!='real' and (lab=='all' or t['hard']==int(lab=='hard_only'))]
            assert all(2<=t['lrms']<4 for t in u)
            by=subsets(u,lambda t:t['kind'])
            rate=mean([mean(list(map(down,g))) for g in by.values()]) if by else 0.
            med=weighted([numeric(g,'dl') for g in by.values()]) if by else None
            summary.append(dict(id=k,k=target[k],arm=arm,split=lab,n=len(u),hard=int(sum(numeric(u,'hard'))),down=sum(map(down,u)),
                         rate=rate,median_dl=med,pass_target=int(rate>=.60 and med is not None and med<=-.02),
                         n_after_safe_distance=sum(not t['hard_after'] for t in u),hit_after=sum(t['after_lrms']<2 for t in u),
                         hit_after_nohard=sum(t['after_lrms']<2 and not t['hard_after'] for t in u)))
    dose=[]
    for (k,kind,idx),rows in subsets(s,lambda t:(t['id'],t['kind'],int(t['idx']))).items():
        h={r['arm']:r for r in rows};assert set(h)==set(bb)
        p=h[true]
        for arm in controls[:3]+[diag]:
            r=h[arm];out=dict(id=k,k=target[k],kind=kind,idx=idx,arm=arm)
            for name in ['D','Datt','Dpart']:
                den=r['Dpart_true'] if name=='Dpart' else p[name]
                num=r[name]
                ratio=num/den if den>=1.e-7 else None
                out[name+'_ratio']=ratio
                out[name+'_ok']=int(ratio is not None and num>0 and .95<=ratio<=1.05)
            out['gap_ok']=int(r['Dpart_true']>=1.e-7 and r['part_gap']>=.1*r['Dpart_true'])
            out['identifiable']=min(out[v+'_ok'] for v in ['gap','D','Datt','Dpart'])
            dose.append(out)
    return summary,realrows,dose
def compare(new,source,ids,metrics):
    keys=lambda r:tuple(str(r[k]) for k in ids)
    ref={keys(r):r for r in read(root/source)}
    err=Counter();n=0
    for row in new:
        z=ref[keys(row)]
        for k in metrics:
            v=row[k];s=z[k];n+=1
            if v is None and not s:continue
            if v is None or not s or abs(float(v)-float(s))>1.e-10:err[k]+=1
    return dict(n=n,mismatches=err)
def run():
    replays=[load(D/'recheck'/(p+k+'.json')) for p in ('a','b') for k in keys]
    for z in replays:
        f=root/(z['phase']+z['id']+'.tsv')
        assert not z['errors'];check(f,z['sha']);check(f.with_suffix('.jsonl'),z['meta'])
    for phase in ('a','b'):
        files=[(root/(phase+name+'.tsv')).read_bytes().splitlines(keepends=True) for name in keys]
        assert b''.join(files[0][:1]+sum([f[1:] for f in files],[]))==(root/('p0'+phase+'.tsv')).read_bytes()
    real={}
    a,ar=rank(real);b,br,d=directions(real)
    core=[r for r in b if r['split']=='all']
    check1=[compare(a,'a/target.tsv',['id','domain','arm','split'],['near','mid','pairs','A','pass_target']),
           compare(ar,'a/real.tsv',['id','domain','arm'],['real_L','real_E','real_hard','n_near','median_near_E','near_better','crystal_E','crystal_hard']),
           compare(core,'b/target.tsv',['id','arm','split'],['n','hard','rate','median_dl','pass_target','down']),
           compare(d,'b/doses.tsv',['id','arm','kind','idx'],['identifiable'])]
    summary={q:sum(t['counts'][q] for t in replays) for q in ['arm_rows','poses','fields','tapes']}
    summary.update(checks=check1)
    for dom in ['ref','pred']:
        z=[t for t in a if t['domain']==dom and t['split']=='clean']
        v=[t for t in z if t['arm']==true]
        w=[t for t in ar if t['domain']==dom and t['arm']==true and t['wrong_pred']]
        summary[dom]=dict(eligible=sum(numeric(v,'coverage')),pass_n=sum(numeric(v,'pass_target')),
            scores={arm:median([r['A'] for r in z if r['arm']==arm]) for arm in aa},real=sum(numeric(w,'near_better')))
    for lab in ('all','clean','hard_only'):
        xs=[t for t in b if t['split']==lab]
        ys=[r for r in xs if r['arm']==true]
        summary[lab]=dict(n=sum(numeric(ys,'n')),down=sum(numeric(ys,'down')),pass_n=sum(numeric(ys,'pass_target')),
           scores={arm:mean([r['rate'] for r in xs if r['arm']==arm]) for arm in bb},hit=sum(numeric(ys,'hit_after')),nohardhit=sum(numeric(ys,'hit_after_nohard')))
    summary['direction_wrong']={arm:sum(t['n_down']>=2 for t in br if t['arm']==arm and t['was_wrong']) for arm in bb}
    summary['dose']={arm:dict(n=len(w),**{k:sum(numeric(w,k)) for k in ['D_ok','Datt_ok','Dpart_ok','gap_ok','identifiable']}) for arm,w in subsets(d,lambda x:x['arm']).items()}
    print(dump(summary))
    for q,rows in [('a_targets',a),('a_real',ar),('b_targets',b),('b_real',br),('dose',d)]:table(D/(q+'.tsv'),rows)
    put(D/'gate69.json',summary)
if __name__=='__main__':run()
