"""Analyze B-replayed fields only, then compare with A's sealed tables."""
from base76 import *
from collections import defaultdict,Counter
from fractions import Fraction
from statistics import median,mean
R=D/'runtime'/'same_order'
roster={r['name']:r for r in read(A/'groups.tsv')}
core=['type','geo','dist','TrueForce','RepulsionOnly']
other=['J_perm_DA','J_shift_stack','NonSpec_Compress']
active=core[:-1]+other+['J_ortho_stack']
def cases():
    return [(layer,k) for k,r in sorted(roster.items()) if r['split']!='train' for layer in (['main','joint'] if r['joint']=='True' else ['main'])]
def inp(layer,k):
    z=R/f'{layer}_{k}.npz'
    with np.load(z,allow_pickle=False) as f:s={b:f[b] for b in f.files}
    with np.load(A/'data'/f'{k}_ref.npz',allow_pickle=False) as f:p={b:f[b] for b in ['kind','stratum','bin','hard']}
    assert np.array_equal(s['hard'],p['hard']) and np.array_equal(s['moved_mask'],p['bin']==1)
    return s,p
def compare_scores():
    data=[]
    check(A/'eval.lock','371b1196946bfc4f7d41b54d77df4900d39687993be909e82bcd1e19a763a701')
    index={(r['layer'],r['name']):r for r in read(A/'scored.tsv')}
    assert set(index)==set(cases())
    for layer,k in cases():
        s,p=inp(layer,k);item=index[layer,k];f=check(A/item['file'],item['sha256'])
        assert int(item['n'])==len(s['hard']) and int(item['nmid'])==s['moved_mask'].sum()
        n=0;m=0;d={}
        with np.load(f,allow_pickle=False) as a:
            assert set(s)==set(a.files),(set(s)^set(a.files))
            for b,v in s.items():
                y=a[b]
                assert y.shape==v.shape and y.dtype==v.dtype and np.isfinite(v).all()
                if b.startswith(('delta_','step_','att_','gap_','maximum_','force_rms_')):
                    n+=int(s['moved_mask'].sum())
                    assert (v[~s['moved_mask']]==0).all()
                else:m+=len(v)
                if y.tobytes()!=v.tobytes():d[b]=[int((y!=v).sum()),float(np.abs(y.astype(float)-v).max())]
        sig=hashlib.sha256()
        for b in sorted(s):sig.update((b+s[b].dtype.str+str(s[b].shape)).encode());sig.update(s[b].tobytes())
        data.append(dict(layer=layer,name=k,positions=len(s['hard']),moved=int(s['moved_mask'].sum()),arrays=len(s),base=m,step=n,
                            ndiff=len(d),delta=d,fp=sig.hexdigest()))
    return data
def partition(p,s,view):
    sel=(p['bin']<2)
    if view!='all':sel&=~p['hard']
    both=defaultdict(lambda:[[],[]]);nn=Counter()
    for j in np.flatnonzero(sel):
        a,b=int(p['kind'][j]),int(p['stratum'][j])
        c=int(s['contacts'][j]) if view=='clean_contact' else 0
        z=int(p['bin'][j]);both[(a,b,c)][z].append(j);nn[z]+=1
    cells=defaultdict(list)
    for (a,b,c),(x,y) in both.items():
        if x and y:cells[a,b].append((np.array(x),np.array(y)))
    npair=sum(len(x)*len(y) for v in cells.values() for x,y in v)
    return cells,dict(near=nn[0],mid=nn[1],pairs=npair,eligible=int(min(nn[0],nn[1])>=16 and npair>0),
        matched_near=sum(len(x) for v in cells.values() for x,y in v),matched_mid=sum(len(y) for v in cells.values() for x,y in v))
def rank(cells,energy):
    w=defaultdict(list)
    for (kind,t0),sub in cells.items():
        score=n=0
        for x,y in sub:
            near=energy[x];middle=np.sort(energy[y]);n0=len(near)*len(middle)
            # Count cases where middle energy is strictly higher + 1/2 ties.
            score+=int(2*n0-sum(np.searchsorted(middle,near,side=z).sum() for z in ('left','right')))
            n+=2*n0
        w[kind].append(Fraction(score,n))
    return mean([mean(v) for v in w.values()])
def evaluate(layer,name):
    s,p=inp(layer,name);rr=roster[name]
    h=dict(layer=layer,name=name,split=rr['split'],block=rr['block'])
    ranks=[];dirs=[];contrast=[]
    for view in ('clean','all','clean_noI','clean_contact'):
        cells,info=partition(p,s,view)
        scores={arm[2:]:rank(cells,s['E0_'+arm[2:] if view=='clean_noI' else arm]) if info['eligible'] else Fraction(1,2)
                for arm in sorted(s) if arm.startswith('E_')}
        ranks.append(dict(**h,view=view,**info,**scores))
    for group in ['clean','all']:
        use=s['moved_mask'].copy()
        if group=='clean':use&=~s['hard']
        N=int(use.sum());assert N
        def arr(z,arm):return s[z+'_'+arm][use]
        def good(arm):return (arr('delta',arm)<0)&(arr('step',arm)>1e-7)
        def ok(a,b):return (a>1e-7)&(b>1e-7)&(a>=b*.95)&(a<=b*1.05)
        total=arr('step','full');a=arr('att','full')
        ratio=a/np.maximum(total,1e-7)
        valid={}
        for arm in (k[6:] for k in s if k.startswith('delta_')):
            match=ok(arr('step',arm),total)&ok(arr('att',arm),a)&(arr('gap',arm)>=.1*a)
            valid[arm]=match
            improvements=int(good(arm).sum());rate=improvements/N;delta=median(arr('delta',arm).tolist())
            dirs.append(dict(**h,mask=group,arm=arm,n=N,improved=improvements,rate=rate,med_delta=delta,
                    qualified=int(rate>=.6 and delta<=-.02),identifiable=int(sum(match))))
        joint=lambda arms:int(np.logical_and.reduce([valid[arm] for arm in arms]).sum())
        contrast.append(dict(**h,mask=group,n=N,step_median=median(total.tolist()),specific_med_A=median(a.tolist()),
              specific_frac_median=median(ratio.tolist()),below1pct=int((ratio<.01).sum()),
              full_only=int((good('full')&~good('RepulsionOnly')).sum()),rep_only=int((good('RepulsionOnly')&~good('full')).sum()),
              all_models=joint(core[:3]),models_hand=joint(core[:-1]),primary_active=joint(active[:-1]),all_active=joint(active)))
    return ranks,dirs,contrast
def agg(ranks,dirs):
    by=defaultdict(list);groups=defaultdict(list)
    for r in ranks:by[r['layer'],r['split'],r['view']].append(r)
    for r in dirs:groups[r['layer'],r['split'],r['mask'],r['arm']].append(r)
    summary=[];direction=[]
    for (layer,split,view),rr in by.items():
        blocks=sorted(set(r['block'] for r in rr))
        def one(arm):return [mean(r[arm] for r in rr if r['block']==block) for block in blocks]
        ref=one('full')
        for arm in ['full']+core+other+['J_ortho_stack','infer_type','infer_geo']+[f'{a}_{s}' for a in ['full','type','geo','dist'] for s in range(7501,7504)]:
            vals=one(arm)
            summary.append(dict(layer=layer,split=split,view=view,arm=arm,n=len(vals),votes=sum(y>=Fraction(13,20) for y in vals),
                median=float(median(vals)),diff=float(median(ref)-median(vals)),wins=sum(x>y for x,y in zip(ref,vals)),losses=sum(x<y for x,y in zip(ref,vals)),
                min_omit=float(min(median(ref[:i]+ref[i+1:])-median(vals[:i]+vals[i+1:]) for i in range(len(ref))))))
    def avgs(data):
        blocks=sorted(set(r['block'] for r in data))
        return [(mean(r['rate'] for r in data if r['block']==b),median(r['med_delta'] for r in data if r['block']==b)) for b in blocks]
    for (layer,split,mask,arm),v in groups.items():
        rate=mean(y for y,_ in avgs(v))
        actual=mean(y for y,_ in avgs(groups[layer,split,mask,'full']))
        direction.append(dict(layer=layer,split=split,mask=mask,arm=arm,groups=len(avgs(v)),pass_groups=sum(y>=.6 and z<=-.02 for y,z in avgs(v)),
              macro=rate,diff_pp=100*(actual-rate),n=sum(y['n'] for y in v),identified=sum(y['identifiable'] for y in v)))
    return summary,direction
def calc():
    a=[];b=[];c=[]
    for layer,k in cases():
        stop();x,y,z=evaluate(layer,k);a.extend(x);b.extend(y);c.extend(z)
    v,w=agg(a,b)
    a=[{k:float(x) if isinstance(x,Fraction) else x for k,x in r.items()} for r in a]
    return dict(ranked=a,moving=b,increments=c,rank_summary=v,step_summary=w)
if __name__=='__main__':
    out=calc()
    for k,v in out.items():table(D/(k+'.tsv'),v)
    for k in ('rank_summary','step_summary'):
        for r in out[k]:
            if r['arm']=='full':print(r)
