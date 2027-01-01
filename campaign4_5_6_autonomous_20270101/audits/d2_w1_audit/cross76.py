"""Compare sealed numerical tables. Include the order-of-addition control, without relaxing any gate."""
import metrics76 as met
from metrics76 import *
def comp_metrics(out):
    refs=[
      ('ranked','rank/targets.tsv',['layer','name','view'],{},None),
      ('moving','direction_target.tsv',['layer','name','mask','arm'],{},'both'),
      ('rank_summary','rank/effects.tsv',['layer','split','view','arm'],{'diff':'full_minus_arm','min_omit':'min_leaveout_delta'},None),
      ('step_summary','direction.tsv',['layer','split','mask','arm'],{},None)]
    audit=[]
    for tab,fn,fields,recode,kind in refs:
        def tag(r):return tuple(r[k] for k in fields)
        recorded={tag(r):r for r in read(A/fn) if not kind or r['kind']==kind}
        actual={tag(r):r for r in out[tab]}
        assert set(recorded)<=set(actual) and len(actual)==len(out[tab])
        checked=0;errors=[];approx=fn.startswith('rank/')
        for key,r in recorded.items():
            for k,v in actual[key].items():
                x=r[recode.get(k,k)]
                if k=='min_omit' and r['arm']=='full':assert x=='';continue
                expected=format(v,'.12g') if isinstance(v,float) and approx else str(v)
                checked+=1
                if expected!=x:errors.append([key,k,expected,x])
        audit.append(dict(file=fn,n=len(recorded),fields=checked,ndiff=len(errors),sample=errors[:2]))
    joint={tuple(r[k] for k in ['layer','split','mask']):int(r['jointly_identifiable']) for r in read(A/'direction_gate.tsv')}
    for (lay,s,mode),cnt in joint.items():
        assert cnt==sum(r['all_active'] for r in out['increments'] if (r['layer'],r['split'],r['mask'])==(lay,s,mode))
    return audit
def first_schedule():
    met.R=D/'runtime'/'recomputed'
    diag=met.compare_scores()
    changes=[]
    for layer,name in cases():
        s,p=met.inp(layer,name)
        with np.load(A/'scores'/f'{layer}_{name}.npz') as f:
            select=s['moved_mask']
            for key in sorted(s):
                x=s[key];y=f[key]
                if not np.array_equal(x,y):
                    assert key.startswith(('delta_','step_','gap_','maximum_','att_','force_rms_'))
                    changes.append(dict(layer=layer,name=name,field=key,n_delta=int((x!=y).sum()),maximum=float(abs(x-y).max()),
                                        sign_changes=int(((x<0)!=(y<0)).sum())))
    met.R=R
    return diag,changes
def summarize():
    out=met.calc()
    s=met.compare_scores()
    audit=comp_metrics(out)
    assert all(r['ndiff']==0 for r in s+audit)
    diag,changes=first_schedule()
    out.update(fields=s,cross_tables=audit,order_summary=diag,order_delta=changes)
    return out
if __name__=='__main__':
    z=summarize()
    for key,v in z.items():table(D/(key+'.tsv'),v)
    print(z['cross_tables'])
    print({k:sum(t[k] for t in z['fields']) for k in ['positions','moved','arrays','base','step','ndiff']})
    print('different order',len(z['order_delta']),sum(t['sign_changes'] for t in z['order_delta']))
