"""Read only training/development metadata and the assigned panel. No evaluation manifest dereferencing."""
from pathlib import Path
from datetime import date
from collections import Counter
import csv,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
B3=D.parent/'b03_panel_audit'
LW=ROOT/'work_rfm_lw_ssadapter_20261221'
P=ROOT/'RFMcoFold_ProtenixSS_20261207/adapter/data'
LIVE=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh')
S={}
def pin(p):
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    S[str(p)]=h
    return h
def read(p):
    pin(p)
    return json.loads(p.read_text())
def rows(p):
    pin(p)
    return [json.loads(r) for r in p.read_text().splitlines() if r]
def equal(p):
    other=LIVE/p.relative_to(ROOT)
    return other.is_file() and pin(other)==pin(p)
def screen(seq,targets):
    return {k for k,q in targets.items() if any(q in s for s in seq)}
def when(r):
    d=r['release_date']
    date.fromisoformat(d)
    return 'Pre21' if d<='2021-09-30' else 'Post21' if d<='2025-06-30' else 'Post2506'
def populate():
    c=LW/'corpus/crystal_3672_pure_rna.jsonl'
    v=LW/'corpus/v4_multichain_fr3d.jsonl'
    a=rows(c);m={r['state_id']:r for r in rows(v)}
    same={p.name:equal(p) for p in (c,v,LW/'train_ssadapter_lw.py')}
    groups={}
    for split in ('train','dev'):
        p=P/(split+'_index.jsonl')
        same[p.name]=equal(p)
        b=rows(p)
        for r in b:
            s=m[r['state_id']]
            assert s['split']==split and s['n_tokens']==r['n_tokens'] and r['state_id'].split(':')[0].lower()==s['pdb'].lower()
            r.update(pdb=s['pdb'],sequences=s['sequences'])
        groups[split]=[dict(r,state_id=r['id']) for r in a if r['split']==split],b
    return groups,same
def check(rows,targets):
    out={}
    for k,q in targets.items():
        words={q[i:i+18] for i in range(len(q)-17)}
        same=[];exact=[];sub=[];shared=[]
        for r in rows:
            seq=[s.upper().replace('T','U') for s in r['sequences']]
            key=r['state_id']
            if k[:4].lower()==r['pdb'].lower():same.append(key)
            if q in seq:exact.append(key)
            if any(q in s and q!=s for s in seq):sub.append(key)
            if any(s[i:i+18] in words for s in seq for i in range(len(s)-17)):shared.append(key)
        out[k]=dict(pdb=same,exact=exact,proper_subseq=sub,shared18=shared)
    return dict(n=len(rows),when=dict(Counter(when(r) for r in rows)),max_index_date=max(r['release_date'] for r in rows),
                matched_targets={n:[k for k,v in out.items() if v[n]] for n in ('pdb','exact','proper_subseq','shared18')},hits=out)
def main():
    q=B3/'runlist_Post21.tsv'
    pin(q)
    with q.open() as f:targets={r['id']:r['sequence'] for r in csv.DictReader(f,delimiter='\t')}
    assert len(targets)==12
    groups,same=populate()
    pools={p:check(c+v,targets) for p,(c,v) in groups.items()}
    c,v=groups['train']
    assert len(c)==576 and len(v)==397
    models={}
    for label in ['strict','local','local_2k']:
        m=LW/('ssadapter_lw_'+label)
        meta=read(m/'meta.json')
        args=meta['args']
        ck=m/('ckpt_step800.pt' if label=='local' else 'ckpt_final.pt')
        identity=equal(ck)
        assert meta['n_c3672_train']==len(c) and meta['n_v4_train']==len(v) and meta['base_model']=='protenix_base_default_v0.5.0'
        mix=read(m/'mixture_counts.json');bad=mix.get('bad_loss',0)
        assert not any(k.startswith('skip_') for k in mix)
        assert sum(n for k,n in mix.items() if k!='bad_loss')==args['steps']+bad
        wc=np.array([2.5 if r['n_nc_any']>0 else 1.0 for r in c])
        wv=np.array([args['post_weight'] if r['post_cutoff'] else 1.0 for r in v])
        picks=[]
        for i in range(args['steps']+bad):
            rng=np.random.default_rng([args['seed'],i])
            rr,w=(c,wc) if rng.random()<args['p_c3672'] else (v,wv)
            picks.append(rr[int(rng.choice(len(rr),p=w/w.sum()))])
        log=rows(m/'train_log.jsonl')
        states={r['state_id']:r for r in c+v}
        actual=[states[r['state']] for r in log]
        # With rejected losses the true raw offset is not in log. Check a monotone feasible subsequence.
        offset=0
        match=[]
        for r in log:
            while offset<=bad and picks[r['step']-1+offset]['state_id']!=r['state']:offset+=1
            match.append(offset<=bad)
        obs=Counter(when(r) for r in actual)
        got=Counter(when(r) for r in picks)
        pred_c=sum('id' in r and r['id'].startswith('c3672_') for r in picks)
        assert sum(n for k,n in mix.items() if k.startswith('c3672_'))==pred_c
        cnt=Counter(r['pdb'].upper() for r in picks)
        direct={k:cnt[k] for k in ('9HRD','9HRF','9HRG','6PQ7')}
        seen=[dict(step=r['step'],state=r['state'],source=r['kind'],loss=r['loss']) for r in log if r['state'].split(':')[0].upper() in ('9HRD','9HRF','9HRG') and r['lr']>0]
        out=dict(assigned_draws=direct,direct_9hr=seen,args_seed=args['seed'],step=args['steps'],init=args['init_ckpt'],sha=pin(ck),same_as_original=identity,
                 attempts=len(picks),bad=bad,log_samples=len(log),log_reproduced=sum(match),logged_by_date=dict(obs),
                 logged_post2506=[dict(step=r['step'],state=r['state'],date=s['release_date']) for r,s in zip(log,actual) if when(s)=='Post2506'],
                 attempted_by_date=dict(got),success_post2506_lower_bound=max(0,got['Post2506']-bad),
                 successful_after_20210930_lower_bound=max(0,got['Post21']+got['Post2506']-bad))
        models[label]=out
        print(label,{k:v for k,v in out.items() if k!='logged_post2506'},out['logged_post2506'][:2])
    assert models['local_2k']['init'].endswith('/ssadapter_lw_local/ckpt_step800.pt')
    print(same)
    for k,r in pools.items():print(k,{n:v for n,v in r.items() if n!='hits'}, {n:v for n,v in r['hits'].items() if any(v.values())})
    res=dict(data_sources_match=same,pools=pools,models=models,sha256=S)
    (D/'adapter_audit.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
