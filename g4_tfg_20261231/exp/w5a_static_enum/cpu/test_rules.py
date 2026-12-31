from rules import RULES,choose
def selected(rows,prelocked):
    r=choose(rows,prelocked)
    return [r[k]['slot'] for k in RULES]
for n in [6,8]:
    rows={s:dict(self_path=0,self_rings=0,self_edges=0,coord_contacts=0,clashscore=4.,
                 ranking_score=.4,unmasked_path=0,unmasked_rings=0,safe=True,sum_log_p=-9.)
          for s in range(n+1)}
    assert selected({0:rows[0]},0)==[0]*6
    assert selected(rows,n)==[0,0,0,1,n,1]
    for v in rows.values():v.update(self_rings=1,unmasked_rings=1)
    assert selected(rows,n)==[1,0,1,1,n,1]
    rows[2]['self_edges']=7
    rows[3]['sum_log_p']=-5.
    rows[4]['unmasked_path']=1
    rows[5]['ranking_score']=.6
    assert selected(rows,n)==[2,4,3,5,n,1]
    rows[1].update(safe=False,self_path=1)
    rows[n].update(safe=False)
    assert selected(rows,n)==[2,4,3,5,0,0]
    rows[0]['safe']=False
    assert selected(rows,n)==[2,4,3,5,None,None]
    rows[4].update(self_path=1)
    assert selected(rows,n)==[4,4,4,5,None,None]
    for v in rows.values():v.update(safe=False)
    assert selected(rows,n)==[None]*6 and selected({0:rows[0]},0)==[None]*6
    print(n,'pass: exact ties, forced abstention, null fallback, single-slot commitment, score priority')
