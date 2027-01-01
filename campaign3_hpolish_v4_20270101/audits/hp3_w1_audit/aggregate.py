from c3 import *
def code(r):return (r['base'],r['target'],r['seed'],r['arm'] if r['panel']=='D2' else 'L0')
def validate(rows):
    prior=load(B55/'history_scores.json')+sum([load(B55/f'xray_{v}.json') for v in C4],[])
    refs={(code(q),q['method']):q for q in prior if q['state'] in ('raw','with_rollback') and q['method'] in ('raw','v31')}
    gd={(q['id'],q['seed'],q['entity'],q['stage']):q for q in load(B39/'a_graded.json')+load(B39/'b_graded.json')}
    counts=collections.Counter()
    inv={r['slug']:r for r in load(D/'inventory.json')}
    for p in rows:
        if p['panel'] in ['C4','X4','T1','D2'] and p['mode'] in ('raw','v31'):
            u=refs[code(p),p['mode']]
            for t in 'safe safe_narrow tetra_fail bond_bad short_link break_link outside_narrow probe_clashes probe_atoms clashscore full15 full20 rr15 rr20 ri15 ri20 rl15 rl20 ll15 ll20 rp15 rp20 pl15 pl20 pp15 pp20 lddt30 c1 pli lrms pb_pass valid geo2 stereo_ok n_hit tp2 tp3'.split():
                if t in p:assert p[t]==u[t],(p['slug'],t);counts['prior_ligand_ion']+=1
        if p['panel'] in ['G4','PostGuard','PreRegression'] and p['mode'] in ('raw','oldV2'):
            ref=gd[p['target'],p['seed'],p['arm'],'raw' if p['mode']=='raw' else 'polished']
            for t,u in [('full15','full_lt15'),('full20','full_lt20'),('probe_clashes','probe_clashes'),('outside_narrow','out152_170'),('safe','safe7_full'),('safe_path','safe_path_full'),('valid','valid'),('false_paths','paths')]:
                if p.get(t)!=None:assert p[t]==ref[u];counts['prior_g4_control']+=1
        if p['mode'] in ['v31','v4_allh']:
            parent=inv[p['slug']];q=load(D/'pred'/p['mode']/(p['slug']+'.json'))
            assert q['output_sha256']==p['pose'] and q['input_sha256']==parent['cif_sha']
            counts['prediction_terms']+=11+3*('pb_pass' in p)
    assert load(D/'repeat.json')['exact']==268 and len(rows)==464
    return counts
def avg(g,t):
    if all(z.get(t)!=None for z in g):return mean(z[t] for z in g)
def tot(g,t):
    if all(z.get(t)!=None for z in g):return sum(z[t] for z in g)
def stat(g):
    vals={t:tot(g,t) for t in 'safe safe_narrow full15 full20 rr20 rl20 ll20 ri20 rp20 pl20 pp20 outside_narrow short_link break_link missing_link bond_bad tetra_fail pb_pass stereo_ok geo2 valid tp2 tp3 safe_path safe_rings safe_hits path_ok ext_safe_path Jrev_path Jswap_path false_paths probe_clashes'.split()}
    vals.update({t:avg(g,t) for t in 'lrms pli c1 rna_pli lddt30 clashscore core_c1'.split()})
    return dict(n=len(g),**vals)
def paired(x,y):
    assert [q['slug'] for q in x]==[q['slug'] for q in y]
    out={};diff=collections.Counter()
    for t in ('safe','safe_narrow','valid','safe_path'):
        if tot(x,t)==None or (x[0]['panel']=='G4' and t=='valid'):continue
        for key,which in [('lost',(False,True)),('gained',(True,False))]:
            out[key+'_'+t]=[a['slug'] for a,b in zip(x,y) if (a[t],b[t])==which]
    for t in ['pli','lrms','c1','clashscore','lddt30']:
        if avg(x,t)!=None:
            ds=[q[t]-r[t] for q,r in zip(x,y)]
            out['delta_'+t]=mean(ds);out['min_delta_'+t]=min(ds);out['max_delta_'+t]=max(ds)
    for q,r in zip(x,y):
        diff[q.get('family',q['target'])]+=q['probe_clashes']-r['probe_clashes']
    delta=[q['probe_clashes']-r['probe_clashes'] for q,r in zip(x,y)]
    out['probe_delta']=sum(delta);out['probe_up']=sum(d>0 for d in delta);out['probe_down']=sum(d<0 for d in delta)
    out['family_deltas']=dict(diff)
    values=list(diff.values())
    out['probe_p2']=sum(abs(sum(v*w for v,w in zip(values,s)))>=abs(sum(delta)) for s in itertools.product([-1,1],repeat=len(values)))/2**len(values)
    return out
def report():
    rows=load(D/'baseline.json')+load(D/'final.json');v=validate(rows);print(v)
    data={(r['slug'],r['mode']):r for r in rows};assert len(data)==len(rows)
    strict={r['slug'] for r in load(D/'strict.json')}
    assert strict=={q['slug'] for q in rows if q['mode']=='v4_allh' and q['probe_clashes']>data[q['slug'],'raw']['probe_clashes']}
    groups=[(p,p,lambda q:True) for p in ('C4','X4','T1','D2','G4','PostGuard','PreRegression')]
    groups+= [('G4_noW0','G4',lambda r:r['target']!='8U5J_A'),
              ('G4_noW0X4','G4',lambda r:r['target'] not in ('8U5J_A','8K7W_A')),
              ('X4_no7EDL','X4',lambda r:r['target']!='7EDL'),
              ('D2_MG','D2',lambda r:r['arm']=='RNA_MG2'),('D2_RNA','D2',lambda r:r['arm']=='RNA')]
    stats=[];effects=[]
    for name,p,test in groups:
        for m in C4:
            sel=[r for r in rows if r['panel']==p and r['base']==m and r['mode']=='raw' and test(r)]
            if not sel:continue
            for pick in (['top1','all'] if sel[0]['rank'] else ['all']):
                ids=[q['slug'] for q in sel if pick=='all' or q['rank']==1]
                tag=dict(panel=name,base=m,pick=pick)
                compare={'raw':[data[s,'raw'] for s in ids]}
                if (ids[0],'oldV2') in data:compare['oldV2']=[data[s,'oldV2'] for s in ids]
                for t in ('v31','v4_allh'):compare[t]=[data[s,t] for s in ids]
                compare['strict_effective']=[data[s,'raw' if s in strict else 'v4_allh'] for s in ids]
                for method,g in compare.items():
                    if p=='G4':assert all(not q['Jrev_path'] and not q['Jswap_path'] for q in g)
                    z=dict(tag,mode=method,**stat(g));stats.append(z)
                    if name==p and method in ('v4_allh','strict_effective') and (pick=='top1' or p in ('G4','PostGuard','D2','PreRegression')):
                        print(*(z[t] for t in 'panel base pick mode n safe safe_narrow full20 pb_pass valid safe_path probe_clashes'.split()),*[round(z[t],5) if z[t]!=None else '-' for t in ['pli','lrms','clashscore']])
                    if method not in ('v4_allh','strict_effective'):continue
                    for base in ('raw','v31','oldV2'):
                        if base not in compare:continue
                        effect=paired(g,compare[base])
                        effects.append(dict(tag,mode=method,against=base,**effect))
                        if name==p and method=='v4_allh' and base=='raw' and pick=='top1':
                            print('delta',name,m,*[round(effect.get(t,0),7) for t in ('delta_pli','delta_lrms','probe_p2')])
    put(D/'summary.json',stats);table(D/'summary.tsv',stats)
    put(D/'effects.json',effects);table(D/'effects.tsv',effects)
    put(D/'validation_counts.json',v)
    table(D/'all_scores.tsv',rows)
if __name__=='__main__':report()
