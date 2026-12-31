"""Paired panel readouts after independent input and selection locks."""
from common32 import *
POOLS=['P6','P6plus2','P6_Jmax']
NAMES={'P6':6,'P6plus2':8,'P6_Jmax':6}
VIEWS={'main':'','extended':'ext_'}
FIELDS=['self_edges','self_rings','self_path','coord_contacts','unmasked_rings','unmasked_path','ranking_score','clashscore','safe7_full']
CLEAN=[k for k in IDS if IDX[k]['clean18']]
PANELS=dict(All12=list(IDS),Folded11=[k for k in IDS if k!='8FYH'],clean18=CLEAN,replaceable7=sorted(pre['wrong']),unrelated6=[k for k in CLEAN if k!='8U5R_A'])
assert list(map(len,PANELS.values()))==[12,11,7,7,6]
def participants(pool):return PANELS['replaceable7'] if pool=='P6_Jmax' else list(IDS)
def feats(pool,k):
    owner='wrong' if pool=='P6_Jmax' else 'original'
    return decisions(owner)[k]
@lru_cache(None)
def decisions(owner):return load(D/(owner+'_locked.json'))['targets']
def candidates(pool,k):
    if k=='8FYH':return []
    return [('W' if pool=='P6_Jmax' else 'A')+str(s) for s in range(1,NAMES[pool]+1)]
def slot(pool,s):
    if s is None:return None
    return ('W' if pool=='P6_Jmax' and s else 'A')+str(s)
def chosen(pool,k,rule):
    return slot(pool,feats(pool,k)['pools'][pool]['selected'][rule])
def value(r,p,name):
    if r is None:return 0
    return int(r[p+name])
def rings(r,p=''):return value(r,p,'safe_valid_full')
def paths(r,p=''):return value(r,p,'safe_path_full')
def frac(a,b):return a/b if b else 'NA'
def avg(records,item):
    ys=[r[item] for r in records if r is not None and r.get(item) is not None]
    return mean(ys) if ys else 'NA'
def subset(r):
    if not r:return {'tag':None,'safe7_full':False}
    return {k:r.get(k) for k in ['tag','safe7_full','hits','safe_valid_full','safe_path_full','ext_hits','ext_safe_valid_full',
        'ext_safe_path_full','rms_core_AA','ext_rms_core_AA','rg_core','full_lt15','full_lt20','break_gt2','c1_wrong',
        'coverage','ext_coverage','coord_reference','ext_coord_reference','cww_tp','cww_gold','scale_upper','ext_scale_upper',*FIELDS]}
class Scores:
    def __init__(self,main_only=False):
        self.rs=load(D/'original_endpoints.json')+([] if main_only else load(D/'wrong_endpoints.json'))
        self.t={(r['id'],r['tag'],r['stage']):r for r in self.rs}
        self.pools=POOLS[:2] if main_only else POOLS
        self.baselines=['K2_F'] if main_only else ['K2_F','RNA_F']
        assert len(self.t)==len(self.rs)==(200 if main_only else 322)
        assert all(self.t[k,tag,'polished']['tape']==self.t[k,'A0','polished']['tape'] for k,tag,_ in self.t if tag!='RNA')
    def row(self,k,t,s='polished'):
        return self.t[k,t,s] if t is not None else None
    def best(self,k,pool,p,includeF):
        tags=candidates(pool,k)+(['A0'] if includeF else [])
        live=[self.row(k,t) for t in tags if self.row(k,t)['safe7_full']]
        return min(live,key=lambda r:(-paths(r,p),-rings(r,p),-r[p+'hits'],r[p+'rms_core_AA'],int(r['tag'][1:])),default={}).get('tag')
    def pick(self,pool,k,rule,p=''):
        if rule in RULES:return chosen(pool,k,rule)
        if rule in self.baselines:return 'A0' if rule=='K2_F' else 'RNA'
        if rule in ('Best_guided','Best_with_F'):return self.best(k,pool,p,rule=='Best_with_F')
        raise ValueError(rule)
    def eligible(self,pool,panel):
        return [k for k in PANELS[panel] if k in participants(pool)]
    def outcome(self,pool,rule,panel,view,st):
        p=VIEWS[view];kk=self.eligible(pool,panel)
        rr=[self.row(k,self.pick(pool,k,rule,p),st) for k in kk]
        f=[self.row(k,'A0',st) for k in kk]
        plus=[k for k,r,c in zip(kk,rr,f) if paths(r,p)>paths(c,p)]
        minus=[k for k,r,c in zip(kk,rr,f) if paths(r,p)<paths(c,p)]
        denom=sum(len((primary if not p else extended)(k)) for k in kk)
        ring_n=sum(rings(r,p) for r in rr)
        diff=ring_n-sum(rings(r,p) for r in f)
        return dict(pool=pool,rule=rule,panel=panel,view=view,stage=st,n=len(kk),n_rings=denom,
             safe=sum(bool(r and r['safe7_full']) for r in rr),null=sum(r is None for r in rr),
             n_F=sum(bool(r and r['tag']=='A0') for r in rr),
             n_guided=sum(bool(r and r['q']) for r in rr),hits=sum(value(r,p,'hits') for r in rr),
             safe_rings=ring_n,safe_paths=sum(paths(r,p) for r in rr),
             dR=diff,dP=len(plus)-len(minus),gained=plus,lost=minus,
             core_A=avg(rr,p+'rms_core_AA'),clashscore=avg(rr,'clashscore'),lddt30=avg(rr,'lddt30'),
             lt15=sum(r['full_lt15'] for r in rr if r),lt20=sum(r['full_lt20'] for r in rr if r),
             breaks=sum(r['break_gt2'] for r in rr if r),passed_pair=len(plus)>0 and not minus and diff>=0)
    def allrows(self):
        return [self.outcome(pool,rule,panel,view,st) for pool in self.pools
                for rule in self.baselines+RULES+['Best_guided','Best_with_F']
                for panel in PANELS for view in VIEWS for st in ('polished','raw')]
    def allselections(self):
        for pool in self.pools:
            for k in participants(pool):
                for rule in self.baselines+RULES+['Best_guided','Best_with_F']:
                    for view,p in (VIEWS.items() if rule.startswith('Best') else [('both','')]):
                        tag=self.pick(pool,k,rule,p)
                        for st in STAGES:
                            r=self.row(k,tag,st);f=self.row(k,'A0',st)
                            yield dict(id=k,pool=pool,rule=rule,optimized_for=view,stage=st,
                                dR=rings(r)-rings(f),dP=paths(r)-paths(f),
                                ext_dR=rings(r,'ext_')-rings(f,'ext_'),ext_dP=paths(r,'ext_')-paths(f,'ext_'),
                                **subset(r))
    def changes(self):
        for k,rule in product(IDS,RULES):
            a=chosen('P6',k,rule);b=chosen('P6plus2',k,rule)
            x=self.row(k,a);y=self.row(k,b)
            yield dict(id=k,rule=rule,P6=a,P6plus2=b,changed=a!=b,P6_rings=rings(x),P8_rings=rings(y),
                 P6_paths=paths(x),P8_paths=paths(y),dR=rings(y)-rings(x),dP=paths(y)-paths(x),
                 ext_dR=rings(y,'ext_')-rings(x,'ext_'),ext_dP=paths(y,'ext_')-paths(x,'ext_'),
                 core_delta=y['rms_core_AA']-x['rms_core_AA'] if x and y else None)
    def panel_gates(self,results):
        for pool in self.pools[:2]:
            for rule in RULES:
                chosen_rows=[r for r in results if r['pool']==pool and r['rule']==rule and r['stage']=='polished' and
                             r['panel'] in ['All12','clean18'] and r['view']=='main']
                assert len(chosen_rows)==2
                active=all(row['passed_pair'] for row in chosen_rows)
                official=(rule==RULES[0])
                kind=('primary' if pool=='P6' else 'new_hypothesis') if official else 'diagnostic'
                z=chosen_rows[0];v=chosen_rows[1]
                yield dict(pool=pool,rule=rule,role=kind,all_delta_path=z['dP'],all_delta_ring=z['dR'],all_gain=z['gained'],all_lost=z['lost'],
                     clean_delta_path=v['dP'],clean_delta_ring=v['dR'],clean_gain=v['gained'],clean_lost=v['lost'],
                     meets_numeric_thresholds=active,verdict=('PASS' if active else 'KILL') if official else 'diagnostic')
def panel_tables(s):
    results=s.allrows()
    out('panels',results);out('selections',s.allselections());out('pool_changes',s.changes())
    out('gates',s.panel_gates(results))
if __name__=='__main__':
    s=Scores(main_only=(len(sys.argv)>1 and sys.argv[1]=='main'))
    if 'main' not in sys.argv:panel_tables(s)
    for pool in s.pools:
        for name in s.baselines+RULES+['Best_guided','Best_with_F']:
            for sub in ['All12','clean18']:
                r=s.outcome(pool,name,sub,'main','polished')
                print(pool,name,sub,r['safe_rings'],r['safe_paths'],r['gained'],r['lost'],round(r['core_A'],3))
