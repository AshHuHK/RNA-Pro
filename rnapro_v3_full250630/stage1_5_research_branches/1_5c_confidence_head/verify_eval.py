"""CPU-only, JSON-only independent bank and comparison checks."""
from contract import *
from verify_run import folder,checked,read
import argparse
def validate(p):
    seal=checked(p)
    tm=read(p/'timing.json')
    event_counts=Counter(e['label']for e in tm['events'])
    check(tm['wall_seconds']>0 and all(e['wall_seconds']>0 for e in tm['events']),'timing')
    if tm['gpu']:
        check('H800' in tm['gpu'] and 0<tm['max_allocated']<=tm['max_reserved'],'GPU memory')
        check(all(q['cuda_event_seconds']>=0 for q in tm['events']),'events')
    if (p/'bank.json').is_file():
        plan=read(p/'bank.json')
        entries=plan['entries']
        n=len(entries)
        check(n==len(plan['targets']) and event_counts['rollout']==n*2 and event_counts['original native prediction']==n*2,'work')
        for tgt,e in zip(plan['targets'],entries,strict=True):
            check(e['pdb']==tgt['pdb_id'] and e['audit']['source']==tgt['pkl_sha256'] and e['seed']==plan['protocol']['seeds'][0],'target')
            r=e['rollouts']
            check(set(r)=={'20','200'} and r['200']['noise_groups'][:2]==r['20']['noise_groups'],'paired tape')
            for t,k in [(20,4),(200,5)]:
                d=r[str(t)]
                check(d['cycles']==10 and d['draws']==k and d['steps']==t and d['denoised_draw_steps']==k*t,'budget')
                check(sha(p/d['file'])==d['sha256'],'payload')
            for z in ('context','truth'):check(sha(p/e[z+'_file'])==e[z+'_sha256'],'side inputs')
        info=dict(bank_sha256=sha(p/'bank.json'),targets=n,denoised_draw_steps=1080*n)
    else:
        plan=read(p/'comparison.json')
        rows=read(p/'per_target.json')
        n=len(plan['targets'])
        check(len(rows)==n*3 and plan['candidate_order_shared'] and all(z=='UNDETERMINED'for z in plan['decisions'].values()),'comparison')
        check(all(event_counts[label]==2*n for label in ('F native self replay','C head','F C FP CP ranking','geometry quality and calibration')),'work')
        for t in plan['targets']:
            s=[q for q in rows if q['target']==t['pdb_id']]
            check(len(s)==3 and {(q['steps'],q['S']) for q in s}=={(200,5),(200,4),(20,4)},'budget')
            a,b=sorted((q for q in s if q['steps']==200),key=lambda q:q['S'])
            check(a['geometry']==b['geometry'][:4] and a['measures']==b['measures'][:4],'prefix geometry')
            for q in s:
                check(q['native_replay_exact'] and set(q['arms'])=={'F','C','FP','CP'} and q['draws']==list(range(q['S'])),'shared IDs')
                check(q['oracle']==max(z['utility']for z in q['measures']),'oracle')
                for arm,r in q['arms'].items():
                    indices=sorted(q['draws'],key=lambda j:(-r['scores'][j],j))
                    i=indices[0]
                    check(indices==r['order'] and i==r['selected'] and r['quality']==q['measures'][i] and r['geometry']==q['geometry'][i]
                          and r['calibration']==q['calibration'][arm[0]][i],'arm binding')
                if plan['control']:
                    check(q['arms']['F']==q['arms']['C'] and q['arms']['FP']==q['arms']['CP'],'native same-head parity')
        info=dict(bank_sha256=plan['bank_sha'],head_sidecar_sha256=plan['head_sidecar_sha'],targets=n,
                  comparison_sha256=sha(p/'comparison.json'),native_exact_replay=True,decisions=plan['decisions'])
    check(n=={'timing-1':1,'cpu-control':1,'mechanism-24':24}[plan['mode']],'target count')
    if plan['mode']=='timing-1':
        check(plan['targets'][0]['pdb_id']=='7q4l' and plan['protocol']['seeds']==[20261231],'dedicated timing')
    return dict(**info,mode=plan['mode'],sums_sha=seal,gpu=tm['gpu'],max_allocated=tm['max_allocated'],
                max_reserved=tm['max_reserved'],elapsed=tm['wall_seconds'],events=dict(event_counts))
if __name__=='__main__':
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=folder)
    print(canon(validate(parser.parse_args().run)))
