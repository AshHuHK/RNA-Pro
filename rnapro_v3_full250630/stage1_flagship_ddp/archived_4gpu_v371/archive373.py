#!/usr/bin/env python3
"""Read-only supplement to prefix351 + verify363 + guard357/367, not a training entry.
Run after Phase 1 and after Phase 2/3. No pickle loading. Pin the snapshot digest outside its directory."""
import argparse, hashlib, json, re
from pathlib import Path

MF='ckpt_manifest_4gpu.jsonl'
LOG='train_log.jsonl'
REC='slot_receipts.jsonl'
CFG='run_config.json'
SUMMARY='train_summary.json'
ANCHOR='ckpt_step_2500_sums.sha256'
SNAMES=[CFG,SUMMARY,LOG,REC,MF,'argv_seg1_2500.json',ANCHOR]
CNAMES=['state.pt','metadata.json','ema_eval.pt']
def need(ok,why):
    if not ok:
        raise ValueError(why)
def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def eq(x,y,why):
    need(canonical(x)==canonical(y),why)
def unique(pairs):
    d=dict(pairs)
    need(len(pairs)==len(d),'duplicate JSON key')
    return d
def parse(b):
    v=json.loads(b,object_pairs_hook=unique)
    canonical(v)
    return v
def file(p):
    need(p.is_file() and not p.is_symlink() and p.stat().st_size>0,str(p))
    return p
def read(p):
    return parse(file(p).read_bytes())
def rows(p):
    with file(p).open('rb') as f:
        for line in f:
            need(line.endswith(b'\n'),str(p)+' partial row')
            yield parse(line)
def sha(p):
    with file(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def hexd(x):
    need(isinstance(x,str) and re.fullmatch('[a-f0-9]{64}',x),'SHA-256 format')
    return x
def bundle(p,names,anchor):
    need(p.is_dir() and not p.is_symlink(),str(p))
    need({f.name for f in p.iterdir()}==set(names)|{'SHA256SUMS'},str(p)+' files')
    sums=file(p/'SHA256SUMS')
    eq(sha(sums),hexd(anchor),str(p)+' sums vs committed')
    hashes={n:sha(p/n) for n in names}
    need(sums.read_bytes()==''.join(f'{h}  {n}\n' for n,h in hashes.items()).encode('ascii'),str(p)+' contents')
    return hashes
def totals(t,end):
    v={'slots':0,'rfm_on':0,'rnet2_on':0,'tbm_on':0}
    counts={}
    n=0
    for n,r in enumerate(rows(t/LOG),1):
        eq(r['step'],n,'log order')
        ms=r['micros']
        eq(r['n_slots_in_step'],len(ms),'slots')
        v['slots']+=len(ms)
        for k in ['rfm','rnet2','tbm']:
            flags=[m[k+'_used'] for m in ms]
            need(all(type(b) is bool for b in flags),k)
            eq(r[k+'_on_in_step'],sum(flags),k+' count')
            v[k+'_on']+=sum(flags)
        for m in ms:
            hexd(m['full_input_sha256'])
        if n==2 or n%250==0:
            counts[n]=v.copy()
    eq(n,end,'length')
    eq(v['slots'],{3:26,2500:21874,3500:30624}[end],'slot total')
    eq(v['tbm_on'],0,'dormant')
    return counts
def check(t,end,rid,snap=None,pin=None):
    need(t.is_dir() and not t.is_symlink() and rid.strip()==rid and rid,'run')
    cfg=read(t/CFG)
    c=cfg['config_contract']
    m=cfg['manifest_contract']
    start=2500 if end==3500 else 0
    eq([cfg['start_step'],cfg['target_end_step'],c['run_id'],c['world_size'],c['mapping_version'],c['rng_wrapper_version']],
       [start,end,rid,4,'B371_STEP_PARITY_AUX_V1','worker_cpu_v1'],'identity')
    if end==3:
        report=read(t/'parity_smoke_report.json')
        eq([report['status'],report['saved_step'],report['replay_step']],['PASS',2,3],'smoke report')
        ds=[2]
        prefix='smoke_ckpt_step_'
        commits=[report['saved_ckpt_sums_sha256']]
    else:
        ds=list(range(250,end+1,250))
        prefix='ckpt_step_'
        index=list(rows(t/MF))
        eq([a['step'] for a in index],ds,'checkpoint list')
        commits=[a['sha256sums_sha256'] for a in index]
        for i,a in zip(ds,index):
            p=t/f'{prefix}{i:04d}'
            eq([a['run_id'],a['world_size'],a['ckpt_dir'],a['ckpt_name']],[rid,4,str(p.resolve()),p.name],'manifest identity')
        if end==3500 or snap is not None:
            need(snap is not None and pin is not None,'externally held snapshot SHA required')
            bundle(snap,SNAMES,pin)
            eq((snap/ANCHOR).read_text(),commits[9]+'\n','resume anchor')
            first=read(snap/CFG)
            eq([first['start_step'],first['target_end_step'],first['config_contract'],first['manifest_contract']],[0,2500,c,m],'snapshot contract')
            eq([r['step'] for r in rows(snap/MF)],ds[:10],'snapshot checkpoints')
            for name in [LOG,REC,MF]:
                prefix_bytes=(snap/name).read_bytes()
                with file(t/name).open('rb') as stream:
                    need(prefix_bytes==stream.read(len(prefix_bytes)),name+' changed')
            if end==2500:
                for name in (LOG,REC,MF,CFG,SUMMARY):
                    eq(sha(t/name),sha(snap/name),name+' first snapshot')
    expected={f'{prefix}{i:04d}' for i in ds}
    eq(sorted(p.name for p in t.glob(prefix+'*')),sorted(expected),'checkpoint directories')
    counts=totals(t,end)
    if end!=3:
        s=read(t/SUMMARY)
        eq([s['status'],s['arm'],s['start_step'],s['end_step'],s['total_steps'],s['cum_stats'],s['config_contract'],s['manifest_contract']],
           ['COMPLETED',c['arm'],start,end,3500,counts[end],c,m],'summary')
    frozen=(cfg.get('diagnostics') or {}).get('frozen_sha256')
    for i,digest in zip(ds,commits):
        p=t/f'{prefix}{i:04d}'
        hashes=bundle(p,CNAMES,digest)
        a=read(p/'metadata.json')
        eq(a['step'],i,str(p)+' metadata step')
        hexd(a['shared_sha256'])
        ct=a['contract']
        if frozen is None:
            frozen=hexd(ct['frozen_sha256'])
        eq(ct,dict(format='rnapro_v3.ddp.1',world_size=4,frozen_sha256=hexd(frozen),manifest=m,config=c),str(p)+' contract')
        eq([r['rank'] for r in a['ranks']],list(range(4)),str(p)+' ranks')
        for rank in a['ranks']:
            eq(rank['cursor'],dict(next_step=i+1,cum_stats=counts[i]),str(p)+' cursor')
    return dict(steps=ds,sha256sums_sha256=commits[-1],ema_sha256=hashes['ema_eval.pt'],snapshot_sha256=pin)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('end',type=int,choices=[3,2500,3500])
    p.add_argument('run_id')
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--pin')
    a=p.parse_args()
    print(canonical(check(a.run,a.end,a.run_id,a.snapshot,a.pin)))

