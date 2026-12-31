"""Slot events conditional on safety, true topology, and model self-closure."""
from panels import *
def indicators(r,f,p,kind):
    complete=kind=='path';ok=bool(r['safe7_full'])
    cmd=bool(r['self_path'] if complete else r['self_rings']>0)
    wrong=not r[p+'coverage']
    false_layers=r[p+'self_off_ref']
    true=bool(paths(r,p));f_success=bool(paths(f,p))
    return dict(safe=ok,wrong=wrong,closed=cmd,wrong_closed=wrong and cmd,wrong_true=wrong and true,
        wrong_closed_true=wrong and cmd and true,wrong_closed_F_success=wrong and cmd and f_success,
        closed_nonref=cmd and bool(false_layers),off_count=len(false_layers),command_rings=r['self_rings'],
        nonref_and_wrong=cmd and bool(false_layers) and wrong,
        closed_primary_miss=cmd and not true,wrong_replaced_F=wrong and f_success,
        wrong_lost_F=wrong and f_success and not true,closed_wrong_lost_F=wrong and f_success and cmd and not true,
        success=true,added_path=true and not f_success,replaced_success=f_success,lost=f_success and not true)
def matrix(ss,pool,subset,panel,view,kind,stage,scope):
    p=VIEWS[view];active=[];ks=ss.eligible(pool,panel);reverted=0;null=0
    for k in ks:
        if subset=='all_slots':
            tags=candidates(pool,k)
        elif subset=='extra_only':
            tags=candidates(pool,k)[6:]
        else:
            t=chosen(pool,k,subset)
            reverted+=t=='A0';null+=t is None
            tags=[] if t in ('A0',None) else [t]
        for tag in tags:active.append(ss.row(k,tag,stage))
    unsafe=sum(not r['safe7_full'] for r in active)
    if scope=='safe':active=[r for r in active if r['safe7_full']]
    data=[indicators(r,ss.row(r['id'],'A0',stage),p,kind) for r in active]
    def count(field):return sum(int(v[field]) for v in data)
    def nt(field):return len({r['id'] for r,v in zip(active,data) if v[field]})
    wc=count('wrong_closed');cl=count('closed');wr=count('wrong')
    return dict(pool=pool,panel=panel,rule=subset,ref=view,stage=stage,closure=kind,scope=scope,n_targets=len(ks),
        guided_targets=len({r['id'] for r in active}),reverted_F=reverted,null=null,n=len(active),unsafe_before_filter=unsafe,
        n_wrong=wr,n_closed=cl,n_wrong_closed=wc,P_closed_given_wrong=frac(wc,wr),P_wrong_given_closed=frac(wc,cl),
        wrong_closed_per_guided=frac(wc,len(active)),targets_wrong_closed=nt('wrong_closed'),targets_closed=nt('closed'),
        wrong_recovers_true_path=count('wrong_true'),wrong_closed_true_path=count('wrong_closed_true'),
        wrong_closed_replaces_successful_F=count('wrong_closed_F_success'),
        closed_nonref=count('closed_nonref'),wrong_closed_nonref=count('nonref_and_wrong'),
        targets_closed_nonref=nt('closed_nonref'),closed_without_ref_path=count('closed_primary_miss'),
        wrong_replaces_successful_F=count('wrong_replaced_F'),wrong_lost_F=count('wrong_lost_F'),
        closed_wrong_lost_F=count('closed_wrong_lost_F'),all_lost_F=count('lost'),n_ref_paths=count('success'),
        gains=count('added_path'),n_self_valid_rings=count('command_rings'),n_nonref_self_rings=count('off_count'))
def full(ss):
    for pool in ss.pools:
        subsets=['all_slots',*RULES]+(['extra_only'] if pool=='P6plus2' else [])
        for args in product(subsets,PANELS,VIEWS,['ring','path'],STAGES,['safe','all']):
            yield matrix(ss,pool,*args)
def annotate(ss):
    for pool in ss.pools:
        for k in participants(pool):
            for t in candidates(pool,k):
                r=ss.row(k,t);f=ss.row(k,'A0')
                for view,p in VIEWS.items():
                    y=primary(k) if not p else extended(k)
                    q=r['q']
                    yield dict(pool=pool,id=k,tag=t,view=view,rules=[rule for rule in RULES if chosen(pool,k,rule)==t],
                        safe=r['safe7_full'],command=q,command_members=sorted(set(sum(q,[]))),
                        membership_hit=r[p+'member_hits'],ref_size=4*len(y),edge_hit=r[p+'edge_overlap'],
                        matched_ref_layers=r[p+'hit_layers'],all_layers_correct=r[p+'layer_identity'],
                        contiguous_cover=r[p+'coverage'],exact=r[p+'exact'],
                        self_rings=r['self_rings'],self_path=r['self_path'],self_nonreference=r[p+'self_off_ref'],
                        unmasked_nonreference=r[p+'unmasked_off_ref'],recovered=r[p+'recovered'],
                        recovered_not_commanded=r[p+'new_layers'],ref_path=paths(r,p),ref_F_path=paths(f,p))
def coverage(ss):
    for pool,panel,view in product(ss.pools,PANELS,VIEWS):
        p=VIEWS[view];ks=ss.eligible(pool,panel)
        groups={k:[ss.row(k,t) for t in candidates(pool,k)] for k in ks}
        def count(field):return [k for k,rs in groups.items() if any(r[p+field] for r in rs)]
        cover=count('coverage');exact=count('exact')
        matched=[k for k,rs in groups.items() if any(r[p+'coverage'] and paths(r,p) for r in rs)]
        uncovered_hit=[k for k,rs in groups.items() if any(not r[p+'coverage'] and paths(r,p) for r in rs)]
        yield dict(pool=pool,panel=panel,view=view,n=len(ks),with_candidate=sum(bool(v) for v in groups.values()),
           n_covered=len(cover),covered=cover,n_exact=len(exact),exact=exact,
           n_layers_proposed=sum(len(set(i for r in g for i in r[p+'hit_layers'])) for g in groups.values()),
           n_layers=sum(len((primary if not p else extended)(k)) for k in ks),
           correct_command_true_path=matched,incorrect_command_true_path=uncovered_hit,
           correct_command_any_safe_ring=[k for k,rs in groups.items() if any(r[p+'coverage'] and rings(r,p)>0 for r in rs)])
if __name__=='__main__':
    s=Scores('main' in sys.argv)
    if 'main' in sys.argv:
        for z in full(s):
            if z['panel']=='All12' and z['stage']=='polished' and z['scope']=='safe' and z['rule'] in ('all_slots','R_SelfCmd') and z['closure']=='ring':
                print(*(z[k] for k in 'pool rule ref n n_wrong n_closed n_wrong_closed n_nonref_self_rings wrong_recovers_true_path wrong_replaces_successful_F wrong_lost_F'.split()))
        for z in coverage(s):
            if z['panel']=='Folded11':print(z)
    else:
        out('false_closure',full(s));out('slot_topology',annotate(s));out('coverage',coverage(s))
