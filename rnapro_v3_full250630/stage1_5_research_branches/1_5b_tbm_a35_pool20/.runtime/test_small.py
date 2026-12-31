import schedule15b as a
a.pool=a.Pool()
a.tr=a.runtime()
a.old_crop={c['i']:c for c in a.rows(a.ORD/'h2crop363.jsonl')}
a.by_pdb=a.defaultdict(list)
for d in a.frozen_draws(a.pool)[:24]:
    a.by_pdb[d['p']].append(d)
slots=[]
for p in a.by_pdb:
    group=a.one(p)
    print(p,group[0]['plan']['status'])
    slots.extend(group)
a.dump(a.HERE/'.runtime/mini/slots.jsonl',sorted(slots,key=lambda s:s['slot_idx']))
