"""Measure realized interventions without accessing reference coordinates or scores."""
from summarize import *
from collections import defaultdict
from statistics import mean
def analyse():
    pair=[];trace=[];total=[];idx={}
    meta=sorted((D/'poses/v2').glob('*/*/Diag_*/meta.json'))
    assert len(meta)==45
    for p in meta:
        q=load(p)
        a=q['arm'].replace('Diag_','')
        z=load(p.parent/'steps.json')
        s=z['steps']
        assert len(s)==66 and all(t['eff_amp']==.10 for t in s)
        req=sum(t['requested_rms'] for t in s)
        got=sum(t['actual_rms'] for t in s)
        denom=sum(t['requested_rms']*min(1.,t['vjp_rms']/.01) for t in s)
        assert got<=denom*1.00001<=req*1.00002
        for t in s:
            trace.append(dict(target=q['name'],seed=q['seed'],arm=a,**t))
        r=dict(target=q['name'],seed=q['seed'],arm=a,request=req,applied=got,ratio=got/req,
            fraction_missing_rms_floor=(req-denom)/req,fraction_missing_atom_clip=(denom-got)/req,
            rms_below_floor=sum(t['vjp_rms']<.01 for t in s),
            atom_clip_detected=sum(t['actual_rms']<t['requested_rms']*min(1.,t['vjp_rms']/.01)*.9999 for t in s))
        idx[r['target'],r['seed'],a]=r
    for (k,s,a),r in idx.items():
        if a.startswith('Oracle'):
            other='J_2D_shuf' if a=='Oracle_cWW_NC17_TFG' else ('J_wrong_pocket' if (k,s,'J_wrong_pocket') in idx else 'J_wrong_pocket_relaxed')
            c=idx[k,s,other]
            assert c['request']==r['request']
            pair.append(dict(target=k,seed=s,guide=a,decoy=other,relative=r['ratio'],ctrl_relative=c['ratio'],
                         diff=r['ratio']-c['ratio'],guide_over_decoy=r['applied']/c['applied']))
    for a in sorted({r['arm'] for r in idx.values()}):
        rows=[r for r in idx.values() if r['arm']==a]
        ratio=[r['ratio'] for r in rows]
        total.append(dict(arm=a,n=len(rows),min_=min(ratio),mean_=mean(ratio),max_=max(ratio),
          loss_rms=mean(r['fraction_missing_rms_floor'] for r in rows),loss_clip=mean(r['fraction_missing_atom_clip'] for r in rows),
          steps_den_floor=sum(r['rms_below_floor'] for r in rows),steps_clipped=sum(r['atom_clip_detected'] for r in rows)))
    for name,rows in [('dose_steps',trace),('dose_individual',list(idx.values())),('dose_pairs',pair),('dose_summary',total)]:
        out(D/(name+'.tsv'),rows)
    print('steps',len(trace))
    for r in total:print(r['arm'],r['n'],*[round(r[k],6) for k in ('min_','mean_','max_','loss_rms','loss_clip')])
    for name in sorted(set(x['decoy'] for x in pair)):
        y=[r['guide_over_decoy'] for r in pair if r['decoy']==name]
        print(name,len(y),min(y),mean(y),max(y))
if __name__=='__main__':analyse()
