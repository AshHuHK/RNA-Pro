"""Independent comparison after the actual A35 support clock has been fixed."""
from check_inputs import SCHEDULE_SHA
from train_stage15b_tbm_3arms import *

def main():
    cpu_only()
    slots,steps,U=read_schedule(SCHEDULE_SHA)
    draws=check(ORD/'h2draw363.jsonl','e28bacb236be5c99aed7ebfc4f5b3cf26fb5be521a8c72d79f3f7281a31df251')
    units=check(V/'units365.jsonl','1622f8fcf3ef6c7d50b6dbe532301692c68a921be3339378b30ec1b6621485e1')
    active=[s for s in slots if s['active']]
    result=Counter()
    for s,trial,unit in zip(active,rows(draws),rows(units),strict=True):
        j=s['step']
        record=steps[j-1]
        n=record['n']
        owner=s['rank_owner']
        group=[dict(a=c['aid'],draw=c['mode']=='uniform',m=k['n'],r=k['j']+1,row=k['row'])
               for c in s['plan']['chains'] for k in c['keep']]
        common=dict(i=s['slot_idx'],owner=owner,pdb=s['pdb_id'],step=j)
        expected=dict(**common,root=s['root'],n=n,loss=1/n,ddp_mean_pre=2/n,local=record['ranks'][owner],
                      proxy=sum(d['m']**2 for d in group),update=record['update'],lr_coeff=lr_factor(record['update'],U))
        require(canon(trial)==canon(dict(**common,drawn=group)),('draw mismatch',s['slot_idx']))
        require(canon(unit)==canon(expected),('unit mismatch',s['slot_idx']))
        result.update(active=1,drawn=len(group))
    emit(HERE/'extra_cpu/reference.json',dict(status='PASS',scope='Post hoc identity check only, independent of support replay.',
             matched=result,updates=U,draws=digest(draws),units=digest(units),schedule=SCHEDULE_SHA))
    print(result)

if __name__=='__main__':
    main()
