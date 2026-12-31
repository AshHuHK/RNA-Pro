"""Before score unsealing. Test the metric and table construction with no Wave 2 endpoints."""
from common18 import *
import wave2 as w2
from selection import audit_source
def verify_scanner():
    from negatives import scan
    records=load(B15/'endpoints.json')
    pos=neg=0
    for z in records:
        if z['stage']!='polished':continue
        seq=IDX[z['id']]['seq']
        with np.load(T/z['source']) as atoms:x=frozen.atoms(atoms,0,seq)
        res=scan(x,seq)
        assert res['cycles']==len(z['all_cycles']) and res['valid_rings']>=z['valid']
        assert not z['path_ok'] or res['paths']>0
        pos+=bool(z['path_ok'])
        neg+=not res['cycles']
    print('scanner positive controls with path',pos,'without any cycle',neg)
def test_tables():
    original=w2.load
    # A fictitious rank list, no observed scores. No output files are created.
    blind={k:dict(selected=dict(zip(RULES,((1,len(r['candidates']),0) if r['candidates'] else (0,0,0))))) for k,r in O.items()}
    w2.load=lambda p:{'targets':blind} if p==SEL else original(p)
    printed={}
    def check(name,r,*args):
        json.dumps(r,allow_nan=False)
        printed[name]=len(r)
    w2.output=check;w2.dump=check
    def sample(k,t,n,u,q,s):
        r={f:0 for f in w2.DETAIL};r.update(id=k,clean18=IDX[k]['clean18'],family=IDX[k]['family'],phase=q,stage=t,
            seed=s,slot=n,variant=u,tape=0 if u=='RNA' else 1,n_ring=len(IDX[k]['rings0']),ext_n_ring=len(score9.EXT.get(k,IDX[k]['rings0'])))
        return r
    data=[]
    for t in STAGES:
        for k,r in O.items():
            for u in BASE:data.append(sample(k,t,0,u,'oof',SEED))
            for n in range(1,len(r['candidates'])+1):
                for u in ('Q',*J):data.append(sample(k,t,n,u,'oof',SEED))
        for k in FAMILY:
            for s in NEW:
                for u in (*BASE,'Q',*J):data.append(sample(k,t,0,u,'family',s))
        for k in ROSTER:
            for e in BASE:data.append(dict(phase="negative",id=k,stage=t,variant=e,entity=e))
    w2.report(data)
    print('synthetic only',printed)
    assert printed['selections']==312 and printed['w2a_groups']==104 and printed['w2b_families']==30
if __name__=='__main__':
    assert len(audit_source())==15
    verify_scanner();test_tables()
