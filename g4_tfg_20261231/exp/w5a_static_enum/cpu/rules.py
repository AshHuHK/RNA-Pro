"""Predeclared rankers for slots 1..6 or 1..8. Slot 0 is always the paired K2 control."""
from math import isfinite
RULES=('R_SelfCmd','R_SelfUnmasked_WithF','R_SelfPlusRFM','R_Conf3D','R_RFM2D_Only','R_Slot1_ABCD')

def choose(rows,prelocked):
    assert set(rows)==set(range(len(rows))) and len(rows) in (1,7,9)
    assert prelocked in rows
    safe=[s for s,r in rows.items() if r['safe']]
    f=0 if 0 in safe else None
    ranks={}
    def pick(rule,slot,why,eligible):
        ranks[rule]=dict(slot=slot,reason=why,eligible=eligible)
    def fallback(rule,why):
        pick(rule,f,why+('_F' if f==0 else '_unsafe_F_null'),[])
    if len(rows)==1:
        assert prelocked==0
        for rule in RULES:fallback(rule,'no_fold')
        return ranks
    assert prelocked>0
    pool=[s for s in safe if s!=0]
    cmds=[s for s in pool if rows[s]['self_rings']>=1]
    def rank(rule,candidates,fields):
        if not candidates:return fallback(rule,'no_eligible')
        def key(s):
            terms=tuple(rows[s][k] if k!='-probe' else -rows[s]['clashscore'] for k in fields)
            assert all(isfinite(v) for v in terms)
            return terms+(-s,)
        pick(rule,max(candidates,key=key),'lexicographic',candidates)
    rank(RULES[0],cmds,('self_path','self_rings','self_edges','coord_contacts','-probe'))
    if not safe or all(rows[s]['unmasked_rings']==0 for s in safe):
        fallback(RULES[1],'no_unmasked_ring')
    else:
        rank(RULES[1],safe,('unmasked_path','unmasked_rings','-probe'))
    rank(RULES[2],cmds,('self_path','self_rings','sum_log_p','-probe'))
    rank(RULES[3],pool,('ranking_score',))
    for rule,s in [(RULES[4],prelocked),(RULES[5],1)]:
        if s in pool:pick(rule,s,'precommitted',[s])
        else:fallback(rule,'unsafe_precommitted')
    return ranks
