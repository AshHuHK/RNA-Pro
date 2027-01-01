"""Prespecified family-level analysis. Folds, generators, decoys and random seeds are never pooled."""
from lig import *
from statistics import mean
import ast
D=X/'tables'
def frozen(file,expected,names):
    assert sha(file)==expected
    parts=[n for n in ast.parse(file.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names or
           isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names]
    assert len(parts)==len(names)
    exec(compile(ast.Module(body=parts,type_ignores=[]),str(file),'exec'),globals())
frozen(B49/'comparison.py','76d71eef1349518dfeed8b8c8c50651be641cda8cb21ce02bd6210a7330112cc',
       {'stats','pair','summarize','sums','avg'})
frozen(B46/'summarize.py','3be2d17bf362c2cb91c0930e7183a59379182c90a4d2a4fdd8694c4f248cc983',{'choose'})
seeds=SEEDS
def flip(values):
    assert len(values)==4
    perms=[abs(math.fsum(x*y for x,y in zip(values,sign))) for sign in itertools.product([-1,1],repeat=len(values))]
    ge=sum(x>=abs(math.fsum(values))-1.e-14 for x in perms)
    return dict(statistic=mean(values),n_extreme=ge,total=len(perms),p=ge/len(perms))
def test_pairs(rows,meta):
    tests=[]
    for key in ['net','net_narrow','net_plus','d_pli','d_lddt30','d_c1','d_clashscore']:
        groups={k:mean(z[key] for z in rows if z['family']==k) for k in sorted({z['family'] for z in rows})}
        tests.append(dict(**meta,endpoint=key,primary=(meta['task']=='D4' and meta['state']=='with_rollback'
                     and meta['rule']=='top1' and key=='net'),by_family=groups,**flip(list(groups.values()))))
    return tests
def holm(tests):
    primary=sorted((q for q in tests if q['primary']),key=lambda t:t['p'])
    assert len(primary)==2 and len({q['model'] for q in primary})==2
    carry=0
    for j,q in enumerate(primary):
        carry=max(carry,min(1,(len(primary)-j)*q['p']))
        q['holm_p']=carry
    return primary
def describe(rows):
    r=stats(rows)
    for k in 'A A_geom A_2D low_cww low_nc17 B D probe_ok pb_complete geo4'.split():
        r[k]=sum(t[k] for t in rows)
    r.update(fr_cww_f1=mean(z['fr_cww_f1'] for z in rows),rna_cww_f1=mean(z['rna_cww_f1'] for z in rows),
           safe_narrow=sum(z['safe'] and not z['outside_narrow'] for z in rows),
           valid_ids=[z['target'] for z in rows if z['valid']],min_lrms=min(z['lrms'] for z in rows),
           pb_reasons=dict(collections.Counter(j for z in rows for j in z['pb_failed'])))
    return r
def triage(rows):
    out=[]
    for k in sorted(Q):
        block=[r for r in rows if r['target']==k]
        top,best,safest,c=choose(block)
        r={col:top[col] for col in ('target family base state seed rank lrms c1 pocket_c1 pli lddt30 cww_f1 cww_pred cww_true '
           'cww_tp nc17_f1 nc17_pred nc17_true nc17_tp A A_geom A_2D low_cww low_nc17 B D geo2 safe valid '
           'pb_pass pb_failed full15 full20 probe_clashes bond_bad tetra_fail outside_narrow lig_chiral_fail rollback').split()}
        r.update(c)
        out.append(r)
    return out
def d4(rows):
    model=rows[0]['base'];assert all(r['base']==model for r in rows) and len(rows)==36
    raw={(r['target'],r['seed']):r for r in rows if r['state']=='raw'}
    for state in STATES:
        group=[r for r in rows if r['state']==state]
        for rule in ['top1','paired']:
            picks=[r for r in group if rule=='paired' or r['rank']==1]
            meta=dict(task='D4',model=model,state=state,rule=rule,arm='HpolishV3',baseline='raw')
            comp=[pair(r,raw[r['target'],r['seed']]) for r in picks]
            yield meta,comp,dict(**meta,**describe(picks)),triage(group) if rule=='top1' else []
def d1(rows):
    assert len(rows)==144
    for state in STATES:
        for rule in ['top1','fixed','paired']:
            z=[r for r in rows if r['state']==state and (rule=='paired' or r['rank' if rule=='top1' else 'w0_rank']==1)]
            def items(a):
                return {(r['target'],r['seed'] if rule!='top1' else 0):r for r in z if r['arm']==a}
            meta=dict(task='D1',model='v2',state=state,rule=rule)
            g=items(BL)
            for a in ARMS:
                b=items(a);assert b.keys()==g.keys() and len(g)==(12 if rule=='paired' else 4)
                comp=[pair(g[k],b[k]) for k in sorted(g)]
                yield dict(**meta,arm=BL,baseline=a),comp if a!=BL else [],dict(**meta,arm=a,baseline='',**describe(b.values())),[]
def aggregate(groups):
    rec=collections.defaultdict(list)
    for meta,comp,arm,tri in groups:
        rec['arms'].append(arm);rec['triage'].extend(tri)
        if not comp:continue
        rec['comparisons'].append(dict(**meta,**summarize(comp)))
        rec['tests'].extend(test_pairs(comp,meta))
        for row in comp:
            record=dict(**meta,**row);rec['detail'].append(record)
            if row['severe'] or row['safe_loss'] or row['c1_alarm'] or row['lddt_alarm']:rec['alarms'].append(record)
        for k in sorted({r['target'] for r in comp}):
            rec['leave_out'].append(dict(**meta,omit=k,**summarize([r for r in comp if r['target']!=k])))
    return rec
def decision(rec,rows):
    decisions=[]
    prim=holm(rec['tests'])
    locked=load(X/'rank_blind.json')
    dose=all(.9<=q['ratio']<=1.1 and .9<=1/q['ratio']<=1.1 for q in locked['ratios'])
    assert len(locked['ratios'])==36 and len(locked['calibration'])==4
    top={r['arm']:r for r in rows if r['rank']==1 and r['state']=='with_rollback' and r['target']=='9BZC'}
    assert set(top)==set(ARMS) and top[NO]['valid']
    for q in rec['comparisons']:
        if q['state']!='with_rollback' or q['rule']!='top1':continue
        matched,=[r for r in rec['comparisons'] if (r['task'],r['model'],r['baseline'],r['state'],r['rule'])==
                    (q['task'],q['model'],q['baseline'],q['state'],'paired')]
        gates=dict(net2=q['net']>=2,two_families=q['gained_families']>=2,no_severe=q['severe']==0)
        if q['task']=='D1':
            gates.update(protected=top[BL]['valid'],pli=q['d_pli']>=.02,chain=q['d_lddt30']>=-.01,dose=dose,chain_alert_free=not (q['c1_alarm'] or q['lddt_alarm']))
        else:
            gates.update(retention=q['losses']==0,pli=q['d_pli']>=-.01)
        decisions.append(dict(task=q['task'],model=q['model'],baseline=q['baseline'],gates=gates,pass_top=all(gates.values()),
                           no_severe_all=not matched['severe'],alarms_all=matched['c1_alarm']+matched['lddt_alarm'],
                           passed=all(gates.values()) and not matched['severe']))
    assert len(decisions)==5
    return dict(primary=prim,criteria=decisions,pass_d1=all(r['passed'] for r in decisions if r['task']=='D1'),
             pass_d4_both=all(r['passed'] for r in decisions if r['task']=='D4'),
             original_dose_fail=sum(not x['pass_original'] for x in locked['calibration']),
             conditional_dose=dose,protect_9bzc={k:q['valid'] for k,q in top.items()})
def main():
    assert flip([1]*4)['p']==.125 and flip([1,1,0,0])['p']==.5 and flip([1,-1,0,0])['p']==1
    assert flip([0,0,0,0])['p']==1
    assert sha(X/'PROTOCOL.md')=='104279a9d60582d8f1878e8c7a4f11b751352e3ddf8227f55c52c2bf79ce67d7'
    a,b,c=[load(X/(q+'_scores.json')) for q in ('v2','v1def','blind')]
    rec=aggregate(itertools.chain(d4(a),d4(b),d1(c)))
    conclusions=decision(rec,c)
    assert len(rec['triage'])==24 and len(rec['arms'])==48 and len(rec['comparisons'])==39
    assert len(rec['tests'])==273 and len(rec['leave_out'])==156
    D.mkdir()
    for k,v in rec.items():
        if v:table(D/(k+'.tsv'),v)
    put(D/'judgment.json',conclusions)
    put(D/'summary.json',dict(rec))
    print(dump(conclusions))
    for r in rec['arms']:
        if r['rule']=='top1':print(*(r[k] for k in ['task','model','state','arm','safe','valid','valid_narrow','full15','full20','probe_clashes','pli','lddt30']))
    for r in rec['comparisons']:
        if r['rule']=='top1' and r['state']=='with_rollback':print(dump(r))
if __name__=='__main__':main()
