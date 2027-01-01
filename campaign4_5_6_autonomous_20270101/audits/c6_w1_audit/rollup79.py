"""K=3 versus K=5 and within-seed contrasts. No threshold or candidate selection here."""
from common import *
from statistics import mean,median,pstdev
def main():
    r=load(D/'scores.json');p=load(D/'pairs.json');cross=load(D/'cross_arm.json');gates=load(D/'gates.json')
    checks=[];site=[];failures=[];pairs=[]
    assert len(r)==240 and len(p)==480
    for a,k,m in itertools.product(AA,KG,['raw','v4']):
        local=[v for v in r if (v['arm'],v['id'],v['mode'])==(a,k,m)]
        assert len(local)==5 and {v['seed'] for v in local}==set(SD)
        for n in [3,5]:
            keep=set(list(SD)[:n]);f=[v for v in local if v['seed'] in keep]
            q=[v for v in p if (v['arm'],v['id'],v['mode'])==(a,k,m) and {v['s1'],v['s2']}<=keep]
            assert len(q)==n*(n-1)//2
            s=sorted(f,key=lambda v:(-v['score'],v['seed']))
            safe=[z for z in s if z['safe']]
            best=min(z['lrms'] for z in safe) if safe else None
            if n==5:
                assert s[0]['native'] and sum(v['native'] for v in s)==1 and sum(v['safety'] for v in s)==bool(safe)
                if safe:assert safe[0]['safety']
            err=[v['lrms'] for v in f]
            site.append(dict(arm=a,id=k,mode=m,n=n,old=k in GOOD,sd=pstdev(err),span=max(err)-min(err),
                ligand_mean=mean(z['ligand'] for z in q),ligand_max=max(z['ligand'] for z in q),
                ligand_median=median(z['ligand'] for z in q),pocket_mean=mean(z['pocket'] for z in q),pocket_max=max(z['pocket'] for z in q),
                pocket_median=median(z['pocket'] for z in q),min_lrms=min(err),best_safe=best,valid=best is not None and best<2,
                native=s[0]['valid'],filtered=bool(safe and safe[0]['valid']),n_safe=len(safe)))
        if a!='S0':
            z=[v for v in cross if (v['arm'],v['id'],v['mode'])==(a,k,m)]
            pairs.append(dict(arm=a,id=k,mode=m,mean_same_seed_ligand=mean(v['ligand'] for v in z),mean_same_seed_pocket=mean(v['pocket'] for v in z),
                  mean_delta_lrms=mean(v['delta_lrms'] for v in z),max_shift=max(v['ligand'] for v in z)))
        for x in local:
            assert x['pb_complete'] and x['pb_n']==22
            if x['geo2'] and not x['safe']:
                failures.append({key:x[key] for key in ['arm','id','mode','seed','rank','lrms','pb_failed','tetra_fail','stereo_ok','full15','full20','break_link','short_link','bond_bad']})
    for a,m in itertools.product(AA,['raw','v4']):
        sub=[v for v in r if (v['arm'],v['mode'])==(a,m)]
        assert len(sub)==40
        gate=next(w for w in gates if w['arm']==a and w['pick']=='all')
        assert sum(v['valid'] for v in sub)==gate[m+'_valid']
        out={f:sum(v[f] for v in sub) for f in 'full15 full20 rr20 rl20 ll20 missing_link short_link break_link outside_narrow tetra_fail sugar1 sugar2 sugar3 sugar4 lig_chiral_fail lig_ez_fail bond_bad pb_pass pb_complete safe valid geo2 probe_clashes'.split()}
        out.update(lrms=mean(z['lrms'] for z in sub),pli=mean(z['pli'] for z in sub),probe_rate=1000*out['probe_clashes']/sum(z['probe_atoms'] for z in sub),
            status=collections.Counter(v['status'] for v in sub),pb_reasons=collections.Counter(key for v in sub for key in v['pb_failed']))
        checks.append(dict(arm=a,mode=m,**out))
    summaries=[]
    for a,m,n in itertools.product(AA,['raw','v4'],[3,5]):
        vs=[v for v in site if (v['arm'],v['mode'],v['n'])==(a,m,n)];wrong=[v for v in vs if not v['old']]
        assert len(vs)==8 and len(wrong)==5
        z=dict(arm=a,mode=m,n=n,pool=[v['id'] for v in vs if v['valid']],native=[v['id'] for v in vs if v['native']],filtered=[v['id'] for v in vs if v['filtered']])
        for field in ['sd','span','ligand_mean','ligand_median','pocket_mean','pocket_median','min_lrms']:
            z[field+'_wrong']=mean(v[field] for v in wrong);z[field+'_all']=mean(v[field] for v in vs)
        if n==5 and m=='v4':
            for name,policy in [('pool','all'),('native','native'),('filtered','safety')]:assert sorted(z[name])==next(w['hits'] for w in gates if w['arm']==a and w['pick']==policy)
        summaries.append(z)
    for name,vs in [('geometry',checks),('by_k',site),('pool_by_k',summaries),('paired_trajectory',pairs),('invalid_close',failures)]:
        put(D/(name+'.json'),vs)
        if vs:tab(D/(name+'.tsv'),vs)
    print('PB entries',sum(z['pb_n'] for z in r),'invalid close',len(failures))
    for z in summaries:
        if z['mode']=='v4':print(z['arm'],z['n'],z['pool'],z['native'],z['filtered'],*[round(z[k+'_wrong'],4) for k in ('sd','ligand_mean','pocket_mean','min_lrms')])
if __name__=='__main__':main()
