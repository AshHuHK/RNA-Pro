"""Independent global compression check from the stored coordinates of the same pose pairs."""
from fold82 import *
def pairs(r):
    name=r['name'];k=r['key'];s=r['seed'];b=r['base']
    config(r['panel'])
    while not available(k):stop();time.sleep(6)
    a=cif62.decode(name,pinned(k).read_bytes());rp=[j for j,(t,i,u) in enumerate(a['keys']) if t=='r' and u=="C1'"]
    pp=[j for j,(t,i,u) in enumerate(a['keys']) if t=='p' and u=='CA']
    assert len(rp)==len(cases[name]['seq']) and len(pp)==len(cases[name]['protein'])
    def calc(t):
        coords=t['xyz'].astype(float);x=coords[rp];x0=x.mean(0);c=x-x0
        q=dict(c1_rg=np.linalg.norm(c)/np.sqrt(len(c)),c1_span=np.linalg.norm(x[-1]-x[0]))
        if pp:
            p0=coords[pp].mean(0);q['centers']=np.linalg.norm(x0-p0)
        return q
    out=[];raw=calc(a)
    for m in modes(r):
        if m=='raw':z=a
        else:
            o=dst(k,m);u=load(o/'entry.json')
            if not u['ok']:continue
            z=cif62.decode(name,check(o/'final.cif',u['output']).read_bytes())
        v=calc(z);assert a['keys']==z['keys']
        movement=z['xyz'].astype(float)-a['xyz'].astype(float);centroid=movement[rp].mean(0)
        x0=a['xyz'][rp].astype(float);x1=z['xyz'][rp].astype(float)
        c=x0-x0.mean(0);d=x1-x1.mean(0)
        scale=np.sum(c*d)/np.sum(c*c)
        strain=c*(scale-1.)
        energy=np.sum((d-c)**2)
        out.append(dict(key=k,panel=r['panel'],base=b,target=r['target'],seed=s,mode=m,**v,
            **{t+'_change':q-raw[t] for t,q in v.items()},c1_scale=scale,shift=np.linalg.norm(centroid),
            fraction_isotropic=np.sum(strain**2)/energy if energy else 0.))
    return out
if __name__=='__main__':
    labels=[dict(key=k,**v) for k,v in data.items() if k[0]!='p']
    rows=[]
    for entry in labels:rows+=pairs(entry)
    tab(D/'global_shift.tsv',rows)
    groups=[]
    for pn in ('MON','RNP','old8UPT'):
        for m in ('raw','v4_allh','v42_allh','v42_rnp','openmm'):
            vs=[r for r in rows if r['panel']==pn and r['mode']==m]
            if not vs:continue
            cols=['shift','fraction_isotropic','c1_scale','c1_rg_change','c1_span_change']
            if pn=='RNP':cols.append('centers_change')
            groups.append(dict(panel=pn,mode=m,n=len(vs),shrink=sum(r['c1_rg_change']<0 for r in vs),
                **{k+'_'+f:fn(v[k] for v in vs) for k in cols for f,fn in [('mean',statistics.mean),('max',max),('min',min),('median',statistics.median)]}))
    tab(D/'global_summary.tsv',groups)
