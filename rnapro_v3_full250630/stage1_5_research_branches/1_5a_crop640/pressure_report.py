"""Collect signed evidence for the four extreme steps and paired dry runs."""
from summarize import *
from collections import Counter
def report(name='probes_a', mode='probes',window=640):
    folder=A/'runs'/name
    stats,observed=audit(name,mode,window)
    boot=load(folder/'setup.json')
    check(boot['manifest']['code']=={k:sha((A/k).read_bytes()) for k in boot['manifest']['code']},'code drift')
    expected={'host':353658801,'new_2d':623390,'rnet2':444288,'tbm':15301}
    check(boot['parameters']==expected and 'H800' in boot['gpu'],'configuration')
    check(boot['manifest']['dates_sha256']==sha((R/'common/release_date_cache.json').read_bytes()),'date metadata')
    checkpoint=folder/('checkpoint_0004' if mode=='probes' else 'checkpoint_0002')
    refs={q['step']:q for q in rows(K/'probes365.jsonl')}
    initial={}
    for (phase,j),t in observed.items():
        if phase=='initial':initial[j]=t
        check(len(t['parity'])==2 and all(t['parity']),'rank parity')
        for i,r in enumerate(t['micros']):
            q=r['verified']
            check(not r['rfm_used'] or q['rfm_route'] in {'fold0','fold1','fold2','fold3'},'non OOF')
            check(not r['rnet2_used'] or q['rn']>0,'S coverage')
            check(r['input_sha256']==initial[j]['micros'][i]['input_sha256'],'initial vs replay input')
    gpu_micros=[r for j,t in initial.items() for r in t['micros']]
    shapes=[]
    if mode=='probes':
        for j,ref in refs.items():
            hit,=[r for r in initial[j]['micros'] if r['slot_idx']==ref['i']]
            q=hit['verified']
            keys=('pdb','rank','step','L','atoms','cycles','nmsa','depth','rn')
            check(all(q[k]==ref[k] for k in keys),'reference')
            shapes.append({**{k:q[k] for k in keys},'slot':ref['i'],'step_slots':len(initial[j]['micros'])})
        check(len(gpu_micros)==38 and len(observed)==12,'pressure count')
    else:check(len(gpu_micros)==26 and len(observed)==4,'smoke count')
    timing={p:{k:max(z['max_rank'][k] for z in stats['stats'] if z['phase']==p)
                 for k in stats['stats'][0]['max_rank']} for p,_ in observed}
    stats.update(NON_PRODUCTION_DEBUG=True,production_authorized=False,window=window,mode=mode,device=boot['gpu'],
        host=boot['host'],peak_by_phase=timing,extreme_targets=shapes,initial_slots=len(gpu_micros),
        initial_routes=Counter(r['verified']['rfm_route'] for r in gpu_micros),
        initial_effective_counts={k:sum(int(r[k]) for r in gpu_micros) for k in ('rfm_used','rnet2_used','tbm_used')},
        initial_template_checks=sum(r['n_templates'] for r in stats['stats'] if r['phase']=='initial'),
        initial_and_replayed_inputs_identical=True,restored_matches_continuation=True,
        save_s=load(folder/('save_0004.json' if mode=='probes' else 'save_0002.json'))['elapsed_s'],
        interpretation='Cold only for the first step after host initialization. Other initial steps are first visits within the same job. Separate warm continuation and restored replay are compared at identical optimizer states. No quality inference.')
    body=json.dumps(stats,allow_nan=False,indent=2,sort_keys=True)+'\n'
    result=folder/'run_audit.json'
    if result.exists():check(result.read_text()==body,'different prior receipt')
    else:result.write_text(body)
    print(name,stats['initial_effective_counts'],{phase:round(v['step_s'],3) for phase,v in timing.items()})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name');ap.add_argument('mode',choices=['probes','smoke']);ap.add_argument('window',type=int,choices=[512,640])
    args=ap.parse_args();report(args.name,args.mode,args.window)
