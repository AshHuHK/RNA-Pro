"""After locking and scoring, cross-check public aggregate metrics from original records."""
from blindcheck import *
def num(r,k):return int(r[k])
def bit(r,k):return r[k] in ('1','True','true')
def check():
    guard();verify('choice.lock')
    run=read('eval/run.json')
    assert run['choice_lock']==sha('choice.lock') and not run['safe_mismatch'] and run['w0_exact']==24
    assert run['row_count']==240 and run['pb_version']=='0.7.1'
    e=rows('eval/poses.tsv')
    g={(r['arm'],r['target'],int(r['seed']),r['version']):r for r in e}
    assert len(g)==len(e)==240
    q=rows('stats/summary.tsv');c=rows('polish/choice.tsv')
    survivors={'7TD7','8Q6N','9BZC'}
    for r in e:
        assert bit(r,'valid')==(bit(r,'safe') and float(r['lrms'])<2)
        assert bit(r,'safe')==(bit(r,'geometry_full') and bit(r,'pb') and bit(r,'chiral'))
        assert int(r['tetra_fail'])==sum(int(r[f'sugar{i}']) for i in [1,2,3,4])
    comp=[]
    for a in EXPECTED:
        u=[r for r in e if r['arm']==a and r['version']=='v4']
        for t in sorted(roster()):
            b=[r for r in u if r['target']==t]
            P=[s for s in c if s['arm']==a and s['target']==t]
            assert len(b)==len(P)==5
            assert sum(bit(r,'native_top') for r in b)==1
            assert sum(bit(r,'safe_top') for r in b)==int(any(bit(r,'safe') for r in b))
            v=[r for r in b if bit(r,'valid')];ok=[r for r in b if bit(r,'safe')]
            z=next(r for r in rows('stats/best5.tsv') if r['arm']==a and r['target']==t and r['version']=='v4')
            assert num(z,'n_valid')==len(v) and num(z,'n_safe')==len(ok)
            l=np.array([r['lrms'] for r in b],dtype=np.float32)
            div=next(r for r in rows('stats/diversity.tsv') if r['arm']==a and r['target']==t and r['version']=='v4')
            assert abs(float(div['lrms_std'])-float(l.std()))<1.e-5
            chosen=next(r for r in b if bit(r,'native_top'))
            comp.append(dict(arm=a,target=t,protected=int(t in survivors),valid=len(v),safe=len(ok),
                valid_control_seeds=sum(bit(g['S0',t,int(r['seed']),'v4'],'valid') for r in b),
                lost_seeds=','.join(r['seed'] for r in b if bit(g['S0',t,int(r['seed']),'v4'],'valid') and not bit(r,'valid')),
                improved_seeds=','.join(r['seed'] for r in b if not bit(g['S0',t,int(r['seed']),'v4'],'valid') and bit(r,'valid')),
                best=float(l.min()),native_seed=chosen['seed'],native_l=float(chosen['lrms']),native_valid=int(chosen['valid']),
                native_pli=float(chosen['pli']),pair_c1=div['pair_c1_mean'],pair_lig=div['pair_lig_mean'],l_std=div['lrms_std'],l_range=div['lrms_range']))
        for policy in ('native_top','safe_top','all40'):
            x=[r for r in u if policy=='all40' or bit(r,policy)]
            y=[g[a,r['target'],int(r['seed']),'raw'] for r in x]
            z=next(r for r in rows('stats/quality.tsv') if r['arm']==a and r['policy']==policy)
            assert num(z,'n')==len(x)
            for rec,name in ((x,'v4'),(y,'raw')):
                for k in ('valid','safe','pb','chiral','probe_clashes'):
                    assert sum(num(r,k) for r in rec)==num(z,name+'_'+k)
            if policy!='all40':
                h=next(r for r in q if r['arm']==a and r['policy']==policy)
                assert num(h,'valid')==num(z,'v4_valid')
                assert num(h,'protected')==sum(int(r['valid']) for r in x if r['target'] in survivors)
    assert len(rows('stats/pairs.tsv'))==480
    print('recomputed rows',len(e),'distributions',len(comp),'paired metadata and policy checks passed')
    return comp
if __name__=='__main__':
    values=check()
    if (D/'checks.tsv').exists():
        assert [dict(zip(v,map(str,v.values()))) for v in values]==rows('checks.tsv')
    else:
        assert not (D/'SHA256SUMS').exists()
        table('checks.tsv',values)

