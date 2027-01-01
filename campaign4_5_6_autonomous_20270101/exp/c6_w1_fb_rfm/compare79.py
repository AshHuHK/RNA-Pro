"""Report independent calls on identical residue masks. Score raw confidence Top1, never use truth for rank."""
import sys
sys.path.insert(0,'../../audits/c6_w1_audit')
from common import *
from fractions import Fraction
from statistics import mean
ann=('joint','fr','rna')
def annotations(node,valid):
    q=load(F/'lw_calls'/(node+'.json'));s=load(F/'lw_input'/(node+'.json'))
    assert q['id']==s.pop('id')==node and q['input_hash']==hashlib.sha256(dump(s).encode()).hexdigest()
    assert {i for i,a,w in s['xyz']}==valid
    assert all(i<j and i in valid and j in valid for key in ann for i,j,t in q[key])
    assert set(map(tuple,q['fr']))&set(map(tuple,q['rna']))==set(map(tuple,q['joint']))
    return {key:set(map(tuple,q[key])) for key in ann}
def metrics(ref,got,typ):
    d={}
    for label in ('cww','nc17'):
        keys=[{(i,j,t) for i,j,t in w if (t=='cWW')==(label=='cww')} for w in (ref,got)]
        real,pred=keys
        n=len(real)+len(pred);tp=len(real&pred)
        avail=typ or label=='cww'
        d.update({label+'_'+k:v for k,v in dict(true=len(real),n=len(pred) if avail else None,tp=tp if avail else None,
                 f1=2*tp/n if n and avail else None,precision=tp/len(pred) if pred and avail else None,recall=tp/len(real) if real and avail else None).items()})
    return d
def exact(r):
    n=r['cww_true']+r['cww_n']
    if n:return Fraction(2*r['cww_tp'],n)
def gt(r,x):
    if r is None or x is None:return None
    return r-x>Fraction(1,10)
def main():
    before=load(F/'before_scoring.json')
    assert sha(F/'native.json')==before['locked'] and before['blind']==verify(F/'blind') and before['controls']==verify(F/'J_2D_shuf')
    meta=[v for v in load(F/'declared.json') if v['name']]
    geo=load(F/'geometry.json');assert len(geo)==54
    results=[];summary=[];contrasts=[]
    for v in meta:
        k=v['name'];i=v['id'];vis=set(load(F/'masks'/(k+'.json'))['mask']['lw_ids'])
        y=annotations('ref_'+k,vis)
        pred=load(F/'blind'/(k+'_calls.json'));check(F/'blind'/(k+'.npz'),pred['sha'])
        control=load(F/'J_2D_shuf'/(k+'.json'));assert control['call_sha']==sha(F/'blind'/(k+'_calls.json'))
        assert control['real']==[z for z in pred['rfm'] if z[2]=='cWW']
        tests={a:[tuple(z[:3]) for z in pred[a]] for a in ('rfm','bpp','mfe')}
        tests['J']=[tuple(z[:3]) for z in control['exact']['edges']]
        tests['Jbin']=[tuple(z[:3]) for z in control['bucket']['edges']]
        for key in ann:
            data={}
            for method,calls in tests.items():
                q=metrics(y[key],{(a,b,t) for a,b,t in calls if a in vis and b in vis},method=='rfm');data[method]=q
                results.append(dict(id=i,name=k,scope=v['id_tier'],caller=key,mode=method,**q))
            for z in geo:
                if z['name']!=k:continue
                q=metrics(y[key],annotations(z['node'],vis)[key],True)
                data[z['mode'],z['rank']]=dict(z,**q)
                results.append(dict(id=i,name=k,scope=v['id_tier'],caller=key,**data[z['mode'],z['rank']]))
            r=data['rfm'];x=data['raw',1];w=data['v4',1];trio=[data['raw',rank] for rank in (1,2,3)]
            er=exact(r);ex=exact(x);ew=exact(w);mu=mean(exact(z) for z in trio)
            gap=float(er-ex);passgap=gt(er,ex);dec=control['exact']
            line=dict(id=i,name=k,declared=v['declared'],tier=v['id_tier'],title_screen=v['title_screen'],joint_primary=v['joint_primary'],caller=key,
              n_eval=len(vis),n_cww=r['cww_true'],n_nc17=r['nc17_true'],rfm_cww=r['cww_f1'],rfm_nc17=r['nc17_f1'],bpp=data['bpp']['cww_f1'],mfe=data['mfe']['cww_f1'],
              seed=x['seed'],v2_cww=x['cww_f1'],v2_nc17=x['nc17_f1'],r30=x['r30'],c1=x['c1'],safe_raw=x['safe'],v2_cww_mean=float(mu),
              v4_cww=w['cww_f1'],v4_nc17=w['nc17_f1'],v4_r30=w['r30'],v4_c1=w['c1'],safe_v4=w['safe'],
              gap=gap,gt010=passgap,mean_gt010=gt(er,mu),v4_gt010=gt(er,ew),n_seed_gt010=sum(gt(er,exact(z)) for z in trio),
              J_changed=dec['n_changed'],J_edges=dec['n'],J_usable=dec['usable'],J_f1=data['J']['cww_f1'] if dec['usable'] else None,
              Jbin_f1=data['Jbin']['cww_f1'],trigger=passgap and dec['usable'] and v['joint_primary'])
            contrasts.append(line)
            if key=='joint':summary.append(line)
    assert len(summary)==9 and len(results)==9*3*11
    tab(F/'per_call.tsv',results);tab(F/'per_target.tsv',summary);tab(F/'tool_sensitivity.tsv',contrasts)
    put(F/'per_target.json',summary)
    groups={}
    for label,sub in [('declared_clean',[z for z in summary if z['tier']=='declared_clean']),('joint_primary',[z for z in summary if z['joint_primary']]),
                      ('broad_title_only',[z for z in summary if z['tier']=='declared_clean' and not z['joint_primary']]),('terminal_GTP',[z for z in summary if z['tier']=='normalized'])]:
        ids=[z['id'] for z in sub];fam=sorted({z['declared'] for z in sub})
        fields='rfm_cww bpp mfe v2_cww v2_cww_mean v4_cww gap r30 c1 v4_r30 v4_c1'.split()
        groups[label]=dict(n=len(sub),nfamily=len(fam),ids=ids,hits=[z['id'] for z in sub if z['gt010']],
            hits_with_control=[z['id'] for z in sub if z['gt010'] and z['J_usable']],robust=[z['id'] for z in sub if z['n_seed_gt010']==3],
            mean={m:mean(z[m] for z in sub) for m in fields},family_mean={m:mean(mean(z[m] for z in sub if z['declared']==f) for f in fam) for m in fields})
    put(F/'groups.json',groups)
    for z in summary:print(z['id'],z['tier'],*[round(z[t],4) for t in ('rfm_cww','bpp','v2_cww','gap','v4_cww','r30','c1')],z['J_usable'],z['trigger'])
if __name__=='__main__':main()
