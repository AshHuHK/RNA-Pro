"""Read-only standard-library cross-check of the recorded counters and activation evidence."""
import ast
from collections import Counter
from copy import deepcopy
from datetime import date, timedelta
import hashlib
import json
import math
import os
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
RUN=BASE/'runs/smoke_011_v1'
FINAL=BASE/'final_013'
BRIDGES=['zero_geom','true_geom']
ARMS=['off',*BRIDGES]

def need(test,description):
    if not test:
        raise ValueError(description)

def load(file):
    return json.loads((BASE/file).read_bytes())

def lines(file):
    return [json.loads(line) for line in (BASE/file).read_bytes().splitlines()]

def sha(file):
    return hashlib.sha256((BASE/file).read_bytes()).hexdigest()

def check_pool_and_inputs():
    identities=load(FINAL/'input_ids.json')
    need(len(identities['inputs'])==28,'upstream identity count')
    local={'inputs24/receipts.jsonl','dates/pdb_dates.jsonl','dates_all/templates.jsonl','schedule/slots.jsonl','runs/smoke_011_v1/config.json'}
    need(set(identities['receipts'])==local and all(identities['receipts'][p]==sha(p) for p in local),'receipt identity')
    smoke=load(RUN/'config.json')
    need(smoke['host']==identities['native']['sha256'] and smoke['parent_sha'] is None,'native smoke')
    meta=lines('pool/metadata.jsonl')
    idx=load('pool/index.json')
    graph={g['pdb']:g for g in lines('pool/components.jsonl')}
    edges={v['exact']:set() for v in graph.values()}
    need(len(meta)==len(idx)==len({q['key'] for q in meta})==9572 and len(graph)==8516,'universe')
    packed={name:h for h,name in (line.split() for line in (BASE/'pool/SHA256SUMS').read_text().splitlines())}
    positives=set()
    donors=set()
    cnt=Counter()
    for q in meta:
        pdb=q['pdb']
        z=idx[q['key']]
        k=q['pool_k']
        need(z['pdb']==pdb and z['seq_sha256']==q['query_sha256'] and z['K']==k==len(q['ordered'])<=20,'mapping')
        need(q['root']==graph[pdb]['component'],'component ID')
        release=date.fromisoformat(q['release'])
        need(release<=date(2025,6,30) and (release-timedelta(days=60)).isoformat()==q['cut'],'release date')
        if not k:
            need(z['relpath'] is None and z['payload_sha256'] is None,'empty payload')
            cnt['empty']+=1
            continue
        need(packed[z['relpath']]==z['payload_sha256'],'payload identity')
        need(k==len({x[1] for x in q['ordered']})==len({x[3] for x in q['ordered']}),'duplicate donor')
        positives.add(pdb)
        cnt['positive_chains']+=1
        cnt['prefix']+=min(k,4)
        cnt['slots']+=k
        for _,d,_,seq,_,_,identity,first,revision,_ in q['ordered']:
            need(.35<=identity<=.95 and pdb!=d and seq!=q['query_sha256'] and first<=revision<=q['cut'],'A35')
            donors.add(d)
            a,b=graph[pdb]['exact'],graph[d]['exact']
            edges[a].add(b)
            edges[b].add(a)
    roots={}
    for key in sorted(edges):
        if key in roots:
            continue
        stack=[key]
        while stack:
            node=stack.pop()
            if node not in roots:
                roots[node]=key
                stack.extend(edges[node])
    for pdb,g in graph.items():
        need(g['positive']==(pdb in positives) and g['donor']==(pdb in donors) and g['component']==roots[g['exact']],'graph replay')
    cnt.update(queries=len(meta),donors=len(donors),positive_pdb=len(positives),all_roots=len(set(roots.values())),
               positive_roots=len({graph[p]['component'] for p in positives}))
    build=load('pool/build.json')
    need(all(build[k]==v for k,v in cnt.items()),'pool totals')
    cache={name:h for h,name in (line.split() for line in (BASE/'inputs24/SHA256SUMS').read_text().splitlines())}
    receipts=lines('inputs24/receipts.jsonl')
    need(len(receipts)==24 and all(r['slot']==j and r['filename']==f'slot{j:02d}.pt' and r['byte_sha']==cache[r['filename']]
                                  for j,r in enumerate(receipts)),'cache bindings')
    return dict(pool=cnt,cache_files=len(receipts),upstream_identities=len(identities['inputs']))

def check_plan():
    slots=lines('schedule/slots.jsonl')
    dates=lines('dates/slot_dates.jsonl')
    actual=lines('dates_all/templates.jsonl')
    clocks=lines('schedule/steps.jsonl')
    need(len(slots)==len(dates)==len(actual)==4000 and len(clocks)==500,'full plan')
    counts=Counter()
    kinds=Counter()
    for i,(s,d,t) in enumerate(zip(slots,dates,actual)):
        need(s['slot_idx']==d['slot']==t['slot']==i and s['pdb_id']==d['pdb']==t['pdb'],'query')
        need(s['rank_owner']==i%2 and s['step']==1+i//8 and s['positive']==(i%8<6),'layout')
        need(d['first']==t['first'] and d['pkl']==t['pkl'],'source dates')
        cutoff=min(map(date.fromisoformat,(d['first'],d['pkl'])))-timedelta(days=60)
        need(t['cutoff']==d['cutoff']==cutoff.isoformat() and len(t['selected'])==t['count'],'effective cutoff')
        for p,r in t['selected']:
            need(p.lower()!=t['pdb'].lower() and date.fromisoformat(r)<=min(cutoff,date(2025,6,30)),'self or late template')
        counts['templates']+=len(t['selected'])
        counts['protein_slots']+=d['protein']
        counts['date_mismatch']+=d['first']!=d['pkl']
        kinds[s['plan']['status']]+=1
        need(s['active']==(s['plan']['status']=='active'),'active route')
    for j,m in enumerate(clocks):
        g=slots[j*8:j*8+8]
        ranks=[sum(s['active'] for s in g[r::2]) for r in (0,1)]
        counts['updates']+=int(sum(ranks)>0)
        counts['empty']+=int(sum(ranks)==0)
        counts['single_rank']+=int(min(ranks)==0<max(ranks))
        need((m['step'],m['ranks'],m['n'],m['update'])==(j+1,ranks,sum(ranks),counts['updates']),'clock')
    need(counts==dict(templates=17055,protein_slots=2610,date_mismatch=28,updates=486,empty=14,single_rank=122),'plan totals')
    need(dict(kinds)==load('schedule/summary.json')['slots'],'kinds')
    return dict(counts=counts,slots=kinds),slots[:24],clocks[:3]

def log_slots():
    log=(BASE/'logs/smoke_011_v1.log').read_text().splitlines()
    need((BASE/'logs/smoke_011_v1.exit').read_text().strip()=='0','exit')
    need(log[-1]=='PASS NATIVE_V1_0630_SMOKE_ONLY '+sha(RUN/'SHA256SUMS'),'final hash')
    out={}
    for line in log:
        if line.startswith('slot '):
            _,rank,i,pdb,status,loss=line.split(maxsplit=5)
            need(int(i) not in out,'duplicate')
            out[int(i)]=(int(rank),pdb,status,ast.literal_eval(loss))
    need(sorted(out)==list(range(24)),'log coverage')
    return out

def gpu(steps,plan,clocks,log):
    cfg=load(RUN/'config.json')
    rpt=load(RUN/'report.json')
    paired=lines(RUN/'paired.jsonl')
    actual=lines('inputs24/receipts.jsonl')
    need(len(paired)==len(actual)==24,'roster')
    need(cfg['arms']==ARMS and rpt['status']=='PASS' and rpt['off_unchanged'] and rpt['frozen_zero_drift']
         and cfg['frozen']==rpt['frozen_before']==rpt['frozen_after'],'host')
    calls=[0,0]
    prev={}
    trace=[]
    changes=[]
    for j,step in enumerate(steps):
        m=step['clock']
        need(m==clocks[j],'order')
        inc=[m['n_cycle']*x for x in m['ranks']]
        calls=[a+b for a,b in zip(calls,inc)]
        timed=step['timing']['ranks']
        for rank,row in enumerate(timed):
            need(row['rank']==rank and all(row['bridge_calls'][a]==calls[rank] and row['cap_hits'][a]==0 for a in BRIDGES),'call counter')
        need(step['timing']==rpt['timing'][j],'timing')
        records=sorted(step['slots'],key=lambda t:t['slot'])
        need([s['slot'] for s in records]==list(range(8*j,8*j+8)),'step order')
        for s in records:
            i=s['slot']
            p=plan[i]
            active=p['active']
            need(s['active']==active and s['cpu']['sha']==p['slot_sha256']==actual[i]['sha'],'bound input')
            loss={a:s['arms'][a]['loss'] for a in ARMS}
            need(paired[i]['loss']==loss and paired[i]['input_sha']==actual[i]['input_sha'],'paired')
            need(log[i]==(i%2,p['pdb_id'],p['plan']['status'],{k:round(v,7) for k,v in loss.items()}),'worker log')
            for arm in ARMS:
                rec=s['arms'][arm]
                use=active and arm!='off'
                need(rec['tbm_used']==use and rec['loss_multiplier']==(round(2/m['n'],8) if use else 0),'weight')
                need(rec['slot_sha256']==p['slot_sha256'] and rec['input_sha256']==paired[i]['input_sha'],'input')
            if j==2 and active:
                need(len(set(loss.values()))==3,'post-activation')
                changes.append(dict(slot=i,pdb=p['pdb_id'],loss=loss,zero_minus_off=loss['zero_geom']-loss['off'],
                             true_minus_off=loss['true_geom']-loss['off'],true_minus_zero=loss['true_geom']-loss['zero_geom']))
            else:
                need(len(set(loss.values()))==1,'initial or bypass')
        arms={}
        for a in BRIDGES:
            g=step['gradients'][a]
            need(g['step']==j+1 and g['n']==m['n'] and g['update']==m['update'] and g['skipped']==(m['n']==0),'grad clock')
            if not m['n']:
                need(g['digest']==prev[a]==g['after_sha'] and g['lr'] is None and 'per_assembly' not in g,'empty')
            else:
                need(g['after_sha']!=prev.get(a) and math.isclose(g['lr'],m['update']*4e-6,rel_tol=1e-12),'advanced')
                need(0<g['preclip']<1 and not g['clipped'] and 0<=g['reconstruction_error']<=3e-6,'gradient')
                parts=g['per_assembly']
                need([v['slot'] for v in parts]==[s['slot'] for s in records if s['active']],'gradient roster')
                need(math.isclose(math.fsum(v['inner'] for v in parts),g['preclip']**2,rel_tol=1e-7,abs_tol=1e-18),'inner')
                need(all(math.isclose(math.fsum(v['inner'] for v in parts if v['root']==k),b['inner'],rel_tol=1e-7,abs_tol=1e-18) for k,b in g['by_root'].items()),'root')
            prev[a]=g['after_sha']
            arms[a]=dict(state=prev[a],lr=g['lr'],norm=g.get('preclip'),max_err=g.get('reconstruction_error'))
        need(len(set(prev.values()))==2,'arm separation')
        trace.append(dict(clock=m,call_delta=inc,arms=arms))
    need([x['slot'] for x in changes]==[16,20],'active change')
    return dict(trace=trace,post_update=changes,bypass_equal=19,active_init_equal=3,host_sha256=rpt['frozen_after'],calls_per_bridge=calls)

def control(test):
    setup=load(RUN/'config.json')
    need(test['status']=='PASS' and test['rank_parity'] and not test['cuda_initialized'],'CPU scope')
    need(test['reference']==sha('extra_cpu/single.json') and test['code']==sha(FINAL/'cpu_activation.py'),'control lineage')
    need(test['frozen_sha']==setup['frozen'] and test['off_sha']==setup['off'] and test['frozen_drift']==test['off_drift']==0,'frozen CPU')
    ref=load('extra_cpu/single.json')
    before=test['states_initial']
    need(all(v['live']==setup['off'] and v['w0_nonzero']==0 and v['adam_steps']==[] for v in before.values()),'W0 init')
    norms=[]
    need(len(test['steps'])==3 and test['steps'][0]['loss']==ref['loss'],'repeatability')
    for j,t in enumerate(test['steps']):
        u=[1,1,2][j]
        live=[1,0,1][j]
        need(t['clock']==dict(n=live,ranks=[live,0],step=j+1,update=u),'synthetic order')
        if live:
            need(t['loss']['off']==ref['loss']['off'] and len(set(t['loss'].values()))==(1 if j==0 else 3),'CPU activation')
        else:
            need(not t['loss'],'CPU bypass')
        state=t['states']
        need(state[BRIDGES[0]]['live']!=state[BRIDGES[1]]['live'],'same live SHA')
        for arm in BRIDGES:
            x,y=before[arm],state[arm]
            need(y['clock']==u and y['adam_steps']==[u] and y['w0_nonzero']>0 and math.isclose(y['group_lr'],4e-6*u),'AdamW')
            if live:
                need(t['preclip'][arm]>0 and math.isclose(t['applied_lr'][arm],4e-6*u),'active LR')
                need(all(x[key]!=y[key] for key in ['digest','live','optimizer','ema']),'active states')
            else:
                need(x==y and t['applied_lr'][arm] is None and t['preclip'][arm] is None,'CPU empty')
        norms.append({a:state[a]['w0_norm'] for a in BRIDGES})
        before=state
    return dict(w0_norms=norms,fixed_slot=test['slot'],initial_loss=ref['loss'],after_one_update=test['steps'][2]['loss'])

def negative_tests(data,plan,clock,log,diag):
    cases=[
        ('empty',1,['gradients','zero_geom','after_sha'],'0'*64),
        ('empty',1,['gradients','true_geom','lr'],4e-6),
        ('order',2,['clock','update'],3),
        ('call counter',2,['timing','ranks',1,'bridge_calls','true_geom'],7),
        ('weight',0,['slots',0,'arms','zero_geom','loss_multiplier'],1.),
        ('inner',0,['gradients','true_geom','per_assembly',0,'inner'],.25),
        ('CPU empty',None,['steps',1,'states','zero_geom','ema'],'0'*64),
        ('active states',None,['steps',2,'states','true_geom','optimizer'],diag['steps'][0]['states']['true_geom']['optimizer'])]
    denied=[]
    for reason,idx,path,value in cases:
        obj=deepcopy(diag if idx is None else data)
        dst=obj if idx is None else obj[idx]
        for key in path[:-1]:
            dst=dst[key]
        dst[path[-1]]=value
        try:
            if idx is None:
                control(obj)
            else:
                gpu(obj,plan,clock,log)
        except ValueError as exc:
            need(str(exc)==reason,('unexpected rejection',str(exc),reason))
            denied.append(dict(step=None if idx is None else idx+1,mutated=path,rejected=reason))
        else:
            raise RuntimeError('accepted altered evidence')
    return denied

if __name__=='__main__':
    need(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')=='','environment')
    totals,plan,clock=check_plan()
    steps=[load(RUN/f'step_{j:03d}.json') for j in range(1,4)]
    diag=load(FINAL/'cpu_activation.json')
    log=log_slots()
    output=dict(status='PASS',identities=check_pool_and_inputs(),full_plan=totals,gpu=gpu(steps,plan,clock,log),cpu=control(diag),
                negative=negative_tests(steps,plan,clock,log,diag),manifest_list=sha(FINAL/'MANIFESTS.sha256'))
    print(json.dumps(output,sort_keys=True,indent=2,allow_nan=False))
