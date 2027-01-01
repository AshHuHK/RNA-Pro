"""Secondary summaries, without model selection or new candidate generation."""
from metrics76 import *
def audit():
    report=[]
    for l,split in [('main','dev'),('main','w0'),('joint','dev')]:
        entries=[n for q,n in cases() if q==l and roster[n]['split']==split]
        for view in ['clean','all']:
            values=defaultdict(list)
            for n in entries:
                s,p=inp(l,n)
                ids=(p['bin']==1)&(~p['hard'] if view=='clean' else True)
                for key,v in s.items():values[key].append(v[ids])
            x={k:np.concatenate(v) for k,v in values.items()}
            att=x['att_full'];frac=att/np.maximum(x['step_full'],1e-7)
            full=(x['delta_full']<0)&(x['step_full']>1e-7)
            result=dict(layer=l,split=split,mask=view,n=len(full),max_step=float(max(x['step_full'])),median_specific_A=median(att.tolist()),
                    median_ratio=median(frac.tolist()),lt1pct=int((frac<.01).sum()))
            for key in core:
                c=(x['delta_'+key]<0)&(x['step_'+key]>1e-7)
                result['full_not_'+key]=int((full&~c).sum())
                result[key+'_not_full']=int((c&~full).sum())
            report.append(result)
    return report
if __name__=='__main__':
    out=audit();table(D/'specific.tsv',out)
    for r in out:
        if r['mask']=='clean':print(r)
