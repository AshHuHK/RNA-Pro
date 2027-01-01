"""All registries, comparisons and results split by input/output, base, stratum, and selection."""
from facts import *
annotators=('joint','rna','fr')
labels=('cww','nc17')
def annotation(k,node):
    f=D/'lw_calls'/(node+'.json');r=load(f);z=load(D/'lw_input'/f.name)
    assert r['id']==z.pop('id')==node and r['input_hash']==hb(dump(z).encode())
    ok=set(load(D/'masks'/(k+'.json'))['mask']['lw_ids'])
    assert {i for i,a,v in z['xyz']}==ok
    groups={a:set(map(tuple,r[a])) for a in annotators}
    assert groups['joint']==groups['rna']&groups['fr']
    for g in groups.values():assert all(i in ok and j in ok and i<j and re.fullmatch('[ct][WHS][WHS]',t) for i,j,t in g)
    return groups
def lw(k,node):
    ref=annotation(k,'ref_'+k);v=annotation(k,node);out={}
    for a,c in itertools.product(annotators,labels):
        p=a+'_'+c+'_'
        r,x=[{(i,j,t) for i,j,t in z[a] if (t=='cWW')==(c=='cww')} for z in (ref,v)]
        n=len(r)+len(x);out[p+'true']=len(r);out[p+'pred']=len(x);out[p+'tp']=len(r&x)
        out[p+'f1']=2*len(r&x)/n if n else None
    return out
def collect():
    ranked=load(D/'ranks.json');rows=[];failures=[];ran={}
    for row in ranked:
        b,k,s=row['base'],row['code'],row['seed'];key=tag(b,k,s)
        m=load(D/'measure'/key/'three.json');assert [r['mode'] for r in m]==list(MODES)
        for z in m:
            name=z['id'];assert name==key+'_'+z['mode']
            assert row['score']==z['ranking_score'] and row['tape']==z['tape'] and row['cif']==z['source']
            assert z['n_missing_pred']==0 and z['link_missing']==0
            z.update(rank=row['rank'],**lw(k,name))
            if z['status']=='rollback':
                q=load(cli(b,k,s,z['mode'])/'receipt.json');assert z['pose']==z['source']
                failed={t:z[t] for t in ['id','base','panel','rank','target','seed','mode','reasons','rr15','rr20','rp15','rp20','pp20','safe','probe_clashes']}
                for part in ['before','candidate','after']:
                    for term in ['extra_min','rr_min','nb15','nb20','rr20','rp20','link_bad','flipped','bond_bad','narrow','max_move']:
                        failed[part+'_'+term]=q.get(part,{}).get(term)
                failures.append(failed)
            rows.append(z)
    assert len({z['id'] for z in rows})==len(rows)==162
    return rows,failures
def avg(g,t):
    if all(q.get(t) is not None for q in g):return mean(q[t] for q in g)
def tot(g,t):
    if all(q.get(t) is not None for q in g):return sum(q[t] for q in g)
counts='safe safe_narrow safe_plus_pp rr15 rr20 rp15 rp20 pp15 pp20 nb15 nb20 link_count link_short link_break link_missing link_bad narrow bond_count bond_bad sugar_count flipped sugar1 sugar2 sugar3 sugar4 probe_clashes probe_atoms n_contacts pred_contacts tp_contacts'.split()
rates='clashscore r30 r15 c1 p15 p30 c15 c30 i15 i30 ca dock_c1 fnat precision contact_f1 fnat_reverse fnat_shift'.split()
def stats(g):
    result=dict(n=len(g),**{k:tot(g,k) for k in counts},**{k:avg(g,k) for k in rates})
    for status in ('accepted','unchanged','rollback'):result[status]=sum(z['status']==status for z in g)
    result.update(max_move=max(q['max_move'] for q in g),link_min=min(q['link_min'] for q in g),link_max=max(q['link_max'] for q in g),
        max_protein_move=max(q['prot_move'] for q in g),probe_pooled=1000*result['probe_clashes']/result['probe_atoms'])
    if result['n_contacts']:result['fnat_micro']=result['tp_contacts']/result['n_contacts']
    for a,c in itertools.product(annotators,labels):
        p=a+'_'+c+'_'
        for t in ('tp','true','pred'):result[p+t]=tot(g,p+t)
        n=result[p+'true']+result[p+'pred']
        result[p+'f1']=2*result[p+'tp']/n if n else None
    return result
def flip(d):
    v=list(d.values())
    return sum(abs(sum(w*t for w,t in zip(signs,v)))>=abs(sum(v)) for signs in itertools.product((-1,1),repeat=len(v)))/2**len(v)
def changes(g,f):
    assert [(a['code'],a['seed'],a['rank']) for a in g]==[(a['code'],a['seed'],a['rank']) for a in f]
    out={}
    for t in ('safe','safe_narrow','safe_plus_pp'):
        out['lost_'+t]=[a['id'] for a,b in zip(g,f) if b[t] and not a[t]]
        out['gained_'+t]=[a['id'] for a,b in zip(g,f) if not b[t] and a[t]]
    for t in ['probe_clashes']+rates:
        if avg(g,t) is None or avg(f,t) is None:continue
        delta=[a[t]-b[t] for a,b in zip(g,f)]
        out['d_'+t]=mean(delta);out['min_'+t]=min(delta);out['max_'+t]=max(delta)
        out['n_down_'+t]=sum(z<0 for z in delta);out['n_up_'+t]=sum(z>0 for z in delta)
    by=collections.Counter()
    for a,b in zip(g,f):by[a['target']]+=a['probe_clashes']-b['probe_clashes']
    out['probe_by_target']=dict(by);out['probe_sum']=sum(by.values());out['p_probe_2s']=flip(by)
    return out
def group(rows):
    result=[];comparisons=[];verdicts=[];pairwise=[];by=[]
    for b in PRED:
        for p in ['RNA','RNP','related','partial']:
            for select in ['top1','all']:
                match=[q for q in rows if q['base']==b and q['panel']==p and (select=='all' or q['rank']==1)]
                g={m:[q for q in match if q['mode']==m] for m in MODES}
                rec=dict(base=b,panel=p,selection=select)
                for m,z in g.items():
                    assert len(z)==dict(RNA=2,RNP=5,related=1,partial=1)[p]*(3 if select=='all' else 1)
                    summary=stats(z);result.append(dict(rec,mode=m,**summary))
                    for k in sorted({r['code'] for r in z}):by.append(dict(rec,mode=m,code=k,target=cases[k]['id'],**stats([q for q in z if q['code']==k])))
                    if m=='raw':continue
                    delta=changes(z,g['raw']);comparisons.append(dict(rec,mode=m,against='raw',**delta))
                    if m=='v4_allh':comparisons.append(dict(rec,mode=m,against='v31',**changes(z,g['v31'])))
                    check=dict(safety=summary['safe']==summary['n'],probe=delta['probe_sum']<=0,lddt_rna=delta['d_r30']>=0,
                               lddt_interface=delta.get('d_i15',0)>=0 if 'd_i15' in delta else None)
                    bounded=all(delta.get('d_'+t,0)>=-.01 for t in ['r30','p15','c15','i15','fnat']) and delta['d_c1']<=.10
                    verdicts.append(dict(rec,mode=m,**check,strict=all(v for v in check.values() if v is not None),bounded=bounded,no_new_unsafe=not delta['lost_safe']))
                    if select=='all':
                        for a,raw in zip(z,g['raw']):
                            tag0={k:a[k] for k in ['id','target','seed','rank','status','reasons','safe','safe_narrow','mode','base','panel']}
                            pairwise.append(dict(tag0,raw_safe=raw['safe'],raw_probe=raw['probe_clashes'],final_probe=a['probe_clashes'],
                                **{'d_'+t:a[t]-raw[t] for t in rates+['probe_clashes','nb20','rr20','rp20','pp20'] if a.get(t)!=None and raw.get(t)!=None}))
    return {'summary':result,'effects':comparisons,'criteria':verdicts,'deltas':pairwise,'per_target':by}
def publish():
    rows,reject=collect()
    content=dict(scores=rows,rollbacks=reject,**group(rows))
    for label,values in content.items():
        put(D/(label+'.json'),values)
        t=D/(label+'.tsv')
        if not t.exists():table(t,values)
    for r in content['summary']:
        if r['mode']!='v4_allh':continue
        print(*(r[k] for k in 'base panel selection n safe safe_narrow rr20 rp20 pp20 probe_clashes'.split()),flush=True)
    print('done',stamp())
if __name__=='__main__':publish()
