"""Read-only, independent checks on the compact slot ledger and CPU replay."""
from plan import *
def read(name):return [json.loads(t) for t in (A/'data'/name).read_bytes().splitlines()]
def verify():
    plan=read('steps.jsonl');check(sha((A/'data/steps.jsonl').read_bytes())=='6133ca376743c737c163ee1ba44c98bc2645f6c27dd7af60f107e7fc669db4d0','tape')
    order=rows(K/'order365.jsonl')
    replay=read('replay.jsonl')
    crops={(s,w):c for s,w,*c in replay}
    check(len(crops)==len(replay)==8376,'coverage')
    seen=set();seeds=set();tags=set();previous=set()
    roi=Counter();shape=Counter();windows=Counter()
    for j,v in enumerate(plan[:500],1):
        aux=int((188*j)//500>188*(j-1)//500);w=25/188 if aux else 0.
        check(v['step']==j and v['aux_per_rank']==aux and v['main_micro_loss_multiplier']==(1-w)/4 and v['aux_micro_loss_multiplier']==w,j)
        s=v['slots']
        check(len({t['pdb_id'] for t in s})==len(s)==8+aux*2,'batch')
        for t in s:
            i=t['slot_idx'];d=order[i];name=t['slot_seed_tag']
            check(t['slot_sha256']==key({k:v for k,v in t.items() if k!='slot_sha256'}),'slot digest')
            check((i,t['draw'],name,j,t['rank_owner'])==(d['dest'],d['draw'],d['tag'],d['step'],d['rank']),'order')
            seen.add(i);tags.add(name);seeds.add((t['trunk_seed'],t['diff_seed']));previous.add(t['parent_slot'])
            roi[t['rfm_route']]+=1
            for size in [512,640]:
                spec=t['crop'+str(size)];target=crops[(i,512 if i>=4000 else size)]
                check(target==[spec[k] for k in ('ix','n','atoms','method')],(i,size))
                if i<4000:
                    windows[str(size)+'_tokens']+=spec['n']
                    windows[str(size)+'_atoms']+=spec['atoms']
                    windows[str(size)+'_pairs']+=spec['n']**2
            if i<4000 and t['crop512']['ix']!=t['crop640']['ix']:shape[t['domain']]+=1
    check(len(tags)==len(previous)==len(seeds)==len(seen)==4376,'RNGs')
    check(abs(lr(499)*5e-6-1.000043743239551e-6)<1e-20 and abs(math.fsum(lr(i)*5e-6 for i in range(500))-.001492)<1e-16,'schedule')
    cpu=json.loads((A/'data/cpu_probes.json').read_bytes())
    expected={(s['step'],s['slot_idx']):s for v in plan if v['step'] in (2330,108,293,27) for s in v['slots']}
    check(len(cpu)==len(expected)==38 and {(q['step'],q['slot']) for q in cpu}==set(expected),'stress IDs')
    for q in cpu:
        s=expected[q['step'],q['slot']]
        check((q['pdb'],q['rank'],q['cycles'],q['rfm_route'])==(s['pdb_id'],s['rank_owner'],s['n_cycle'],s['rfm_route']),'probe companion')
        check(not q['tpl']['violations'] and (s['stream']=='main' or q['L']<=512),'template')
        if q['step']!=2330:check(q['ix']==s['crop640']['ix'],'indices')
    z=dict(approved_for_training=False,steps=500,unique_draws=len(tags),aux_slots=376,unique_joint_seeds=len(seeds),
           windows=windows,changed=shape,route_counts=roi,replayed_crops=len(replay),probe_slots=len(cpu),
           probe_routes=Counter(q['rfm_route'] for q in cpu),verified_templates=sum(q['tpl']['selected_templates_verified'] for q in cpu),
           template_chains=sum(q['tpl']['chains_audited'] for q in cpu),budget_sha=sha((A/'budget.json').read_bytes()))
    emit('offline.json',encoded(z)+b'\n');print(z)
if __name__=='__main__':verify()
