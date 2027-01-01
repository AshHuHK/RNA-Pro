"""Family-weighted endpoint tables and paired audit. Never pool seeds as independent families."""
from tools55 import *
def tot(rows,key):
    if all(q.get(key)!=None for q in rows):return sum(q[key] for q in rows)
def avg(rows,key):
    if all(q.get(key)!=None for q in rows):return mean(q[key] for q in rows)
def reduceout(rows):
    assert rows
    out=dict(n=len(rows),families=len({r['target'] for r in rows}))
    keys='safe safe_narrow pb_pass pb_complete stereo_ok geo2 geo4 valid valid4 valid_narrow valid_all all_including_protein_safe probe_clashes full15 full20 break_link short_link bond_bad tetra_fail outside_narrow pp15 pp20 skip rollback n_hit tp2 tp3'
    out.update({k:tot(rows,k) for k in keys.split()})
    out.update({k:avg(rows,k) for k in 'c1 lddt30 lrms lrms_joint pocket_rms pocket_c1 pli rna_pli ligand_contact_f1 cww_f1 nc17_f1 clashscore all_f1_2 all_safe_f1_2 all_f1_3 all_safe_f1_3'.split()})
    if out['lrms']!=None:out.update(best=min(z['lrms'] for z in rows),worst=max(z['lrms'] for z in rows),hits=[r['target'] for r in rows if r['valid']])
    return out
def exchange(delta):
    values=list(delta.values())
    obs=abs(sum(values))
    count=sum(abs(sum(a*b for a,b in zip(values,sign)))>=obs-1e-10 for sign in itertools.product((-1,1),repeat=len(values)))
    return count/2**len(values)
def compare(m,n):
    assert len(m)==len(n) and m
    delta=collections.Counter()
    for a,b in zip(m,n,strict=True):
        for t in 'target rank seed arm base raw_sha'.split():assert a[t]==b[t]
        delta[a['target']]+=a['probe_clashes']-b['probe_clashes']
    out=dict(delta_probe=sum(delta.values()),per_family=dict(delta),signflip_p_two=exchange(delta))
    for k in ('valid','safe','safe_narrow','pb_pass','geo2','stereo_ok'):
        if k in m[0]:
            out['lost_'+k]=sum(r[k] and not z[k] for z,r in zip(m,n))
            out['new_'+k]=sum(not r[k] and z[k] for z,r in zip(m,n))
    for t in ('pli','lrms','rna_pli','lddt30','c1','all_safe_f1_3'):
        if avg(m,t)!=None:out['d_'+t]=avg(m,t)-avg(n,t)
    out['introduced_15']=sum(a['full15']>0==b['full15'] for a,b in zip(m,n))
    out['introduced_20']=sum(a['full20']>0==b['full20'] for a,b in zip(m,n))
    return out
def pool(rows):
    out=[];pairs=[]
    for model in MODELS:
        for name,source,exclude,want in [
            ('W0','W0',[],None),('W0_no8U5J','W0',['8U5J'],None),('C4','C4',[],None),
            ('D2','D2',[],None),('D2_RNA','D2',[],'RNA'),('D2_MG','D2',[],'RNA_MG2'),
            ('X4','X4',[],None),('X4_no7EDL','X4',['7EDL'],None),('X4_no8HB8','X4',['8HB8'],None),
            ('X4_no8K7W','X4',['8K7W'],None),('X2_matched','X4',['8K7W','7EDL'],None),
            ('X1_restricted','X4',['8K7W','7EDL','8HB8'],None),('X3_ternary','X3',[],None)]:
            subset=[q for q in rows if q['base']==model and q['panel']==source and q['target'] not in exclude and (not want or want==q['arm'])]
            if not subset:
                assert source=='D2' and model=='v1def';continue
            for pick in ('top1','all3'):
                data=[v for v in subset if pick=='all3' or v['rank']==1]
                key=dict(base=model,group=name,pick=pick)
                rec={}
                for method in ('raw','v30','v31'):
                    for state in (['raw'] if method=='raw' else ['fixed_budget','with_rollback']):
                        g=sorted([v for v in data if v['method']==method and v['state']==state],key=lambda r:(r['target'],r['arm'],r['seed']))
                        if method=='v30' and len(g)!=len(rec['raw','raw']):continue
                        assert g
                        assert len({(q['target'],q['arm'],q['seed']) for q in g})==len(g)
                        assert set(collections.Counter(q['target'] for q in g).values())=={(1 if pick=='top1' else 3)*(2 if name=='D2' else 1)}
                        rec[method,state]=g
                        out.append(dict(key,method=method,state=state,**reduceout(g)))
                        if method=='raw':continue
                        for v,w in [('raw','raw')]+([('v30',state)] if method=='v31' and ('v30',state) in rec else []):
                            pairs.append(dict(key,method=method,state=state,against=v,**compare(g,rec[v,w])))
    table(D/'summary.tsv',out);put(D/'summary.json',out);table(D/'pairs.tsv',pairs);put(D/'pairs.json',pairs)
    for r in out:
        if r['group'] in ('W0','C4','D2','X4','X2_matched','X3_ternary') and r['state']!='fixed_budget':
            print(*(r[k] if r[k]!=None else '-' for k in 'base group pick method n safe safe_narrow pb_pass geo2 valid probe_clashes full15 full20 break_link short_link tetra_fail pp20 rollback'.split()),round(r['pli'],5) if r['pli']!=None else '-',r.get('hits',''))
def early():
    from earlycheck import NF,O,J2,OT,JT
    rows=load(D/'early_scores.json');out=[]
    for a in (NF,OT,JT,O,J2):
        for st in ('raw','fixed_budget','with_rollback'):
            arows=[r for r in rows if r['arm']==a and r['state']==st]
            assert len(arows)==6
            for key in ['both','8KHH','8D28']:
                for rank in ['all','rank','w0_rank']:
                    z=[r for r in arows if (key=='both' or r['target']==key) and (rank=='all' or r[rank]==1)]
                    out.append(dict(arm=a,state=st,target=key,pick=rank,seeds=[r['seed'] for r in z],**reduceout(z)))
    put(D/'early_summary.json',out);table(D/'early_summary.tsv',out)
def adapter():
    assert verify(OLD)=='949dc429d5fa3a3a910a908f75ce5632bbf524938237ffcfd19a4849b3e592d7'
    raw=read(OLD/'ion_sensitivity.tsv');assert len(raw)==36
    out=[]
    for arm in ('both','RNA','RNA_MG2'):
        for state in ('fixed_budget','with_rollback'):
            for pick in ['top1','all3']:
                z=[r for r in raw if r['state']==state and (pick=='all3' or r['rank']=='1') and (arm=='both' or r['arm']==arm)]
                out.append(dict(arm=arm,state=state,pick=pick,method='W2_adapter_only',n=len(z),safe=sum(t['safe']=='True' for t in z),
                         probe_clashes=sum(int(t['probe_clashes']) for t in z),full20=sum(int(t['full20']) for t in z),tp2=sum(int(t['tp2']) for t in z)))
    table(D/'ion_adapter_only.tsv',out)
if __name__=='__main__':
    data=load(D/'history_scores.json')+sum([load(D/('xray_'+m+'.json')) for m in MODELS],[])
    assert len(data)==528
    early();adapter();pool(data)
    table(D/'targets.tsv',[r for r in data if r['rank']==1])
