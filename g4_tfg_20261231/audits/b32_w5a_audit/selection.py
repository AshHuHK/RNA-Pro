"""Independent lexicographic decision logic, no structure or label reads."""
from math import isfinite
RULES=['R_SelfCmd','R_SelfUnmasked_WithF','R_SelfPlusRFM','R_Conf3D','R_RFM2D_Only','R_Slot1_ABCD']
def rank(rows,pre):
    live={s:r for s,r in rows.items() if r['safe']}
    f=0 if 0 in live else None
    cmd=[i for i,r in live.items() if i and r['self_rings']>0]
    other=[i for i in live if i]
    def first(indices,fields):
        def objective(i):
            loss=tuple((1 if k=='clashscore' else -1)*live[i][k] for k in fields.split())
            assert all(map(isfinite,loss))
            return (*loss,i)
        return min(indices,key=objective,default=f)
    return dict(zip(RULES,(
      first(cmd,'self_path self_rings self_edges coord_contacts clashscore'),
      first(live,'unmasked_path unmasked_rings clashscore') if any(r['unmasked_rings'] for r in live.values()) else f,
      first(cmd,'self_path self_rings sum_log_p clashscore'),
      first(other,'ranking_score'),pre if pre in other else f,1 if 1 in other else f)))
