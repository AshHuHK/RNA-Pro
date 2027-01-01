"""CPU-only offline frozen-score adapter. The active pose archive remains read only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[2]
W = HERE.parent
A = TEAM/'audits/lig_w0_triage'
RUNTIME = HERE/'runtime'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path(os.environ['TMPDIR']) == RUNTIME
assert not (W/'SHA256SUMS').exists()
sys.path.insert(0,str(A))
import numpy as np
import lig_eval_core as C
import evaluate as E

TARGETS = {'7E9I','7EOI','7TD7','8Q6N','8U5J','9BZC','8D28','8KHH'}
TYPE_A = {'8D28','8KHH','7EOI'}
SEEDS = {20270101,20270102,20270103}
MODELS = {'v1def','v2'}
STATES = ('raw','fixed_budget','with_rollback')
assert Path(E.__file__).resolve()==A/'evaluate.py' and Path(C.__file__).resolve()==A/'lig_eval_core.py'
assert set(C.Q)==set(C.Y)==TARGETS
assert C.sha(A/'SHA256SUMS')=='b2a7813ab12ee88686365d7ebbb0d7d34ae54b02df90f9256cac0d981e0231a4'
RUN = hashlib.sha256(''.join(C.sha(p) for p in [Path(__file__),HERE/'annotate.py',HERE/'run.sh',A/'SHA256SUMS']).encode()).hexdigest()
RANK = {(r['base'],r['target'],r['seed']):r for r in C.load(A/'ranking.json') if r['arm']=='L0'}
assert set(RANK)=={(m,t,s) for m in MODELS for t in TARGETS for s in SEEDS}
LOCKED = {z['id']:z for z in C.load(A/'seeds.json') if z['arm']=='L0'}
assert len(LOCKED)==48
REF_ANN={}
for line in (A/'annotations.jsonl').read_text().splitlines():
    r=json.loads(line)
    if r['id'] in TARGETS:
        REF_ANN[r['id']]=r
assert set(REF_ANN)==TARGETS
CACHE = HERE/'cache'/RUN

def guard():
    if any((TEAM/name).exists() for name in ('STOP','PAUSE')) or (W/'SHA256SUMS').exists():
        raise SystemExit(3)

def write(p,content):
    guard()
    assert p.resolve().is_relative_to(HERE)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(content)
    os.replace(tmp,p)

def write_json(p,x):
    write(p,C.dump(x)+'\n')

def tsv(p,rows):
    text=io.StringIO()
    writer=csv.DictWriter(text,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows({k:C.dump(x) if isinstance(x,(tuple,list,dict)) else x for k,x in r.items()} for r in rows)
    write(p,text.getvalue())

def canonical(r):
    return TEAM/'exp'/('lig_w0_'+r['base'])/'results'/r['target']/str(r['seed'])/'L0/raw.npz'

def validate_pose(p,r,exact):
    native=canonical(r)
    assert C.sha(native)==r['raw_sha']
    assert p.resolve()==native.resolve() or p.resolve().is_relative_to(W/'poses')
    with np.load(p,allow_pickle=False) as z,np.load(native,allow_pickle=False) as ref:
        assert set(z)==set(ref), (p,list(z),list(ref))
        for k in z:
            x,y=z[k],ref[k]
            assert x.shape==y.shape and x.dtype==y.dtype,(p,k)
            if k!='xyz' or exact:
                assert x.tobytes()==y.tobytes(),(p,k)
        x=z['xyz']
        assert x.dtype==np.float32 and x.shape==(1,r['atoms'],3) and np.isfinite(x).all()
        return hashlib.sha256(x.tobytes()).hexdigest()

def rows_for(arm,model,k,seed,path,smoke):
    r=RANK[model,k,seed]
    if not smoke:
        assert path.resolve().is_relative_to(W/'poses')
    decoded=[]
    for state in STATES if not smoke else ('raw',):
        p=path/(state+'.npz')
        digest=validate_pose(p,r,arm=='NoForce' and state=='raw')
        ident='_'.join([model,k,str(seed),arm,state])
        key=k+'_'+r['atom_order_sha']+'_'+digest
        decoded.append(dict(id=ident,base=model,target=k,seed=seed,arm=arm,state=state,
            w0_rank=r['rank'],w0_ranking_score=r['ranking_score'],native_top1=r['rank']==1,
            diagnostic=arm!='NoForce',expected_tape_sha=r['tape_sha'],atom_order_sha=r['atom_order_sha'],
            coordinate_sha=digest,pose_sha=C.sha(p),source=str(p.relative_to(TEAM)),cache_key=key))
    return decoded

def discover(args):
    if args.scope=='smoke':
        r=RANK['v2','7EOI',20270101]
        return rows_for('NoForce','v2','7EOI',20270101,canonical(r).parent,True)
    tasks=[]
    diagnostics=0
    for model,k,seed in sorted(RANK):
        folder=W/'poses'/model/k/str(seed)
        nf=folder/'NoForce'
        poses=[nf]
        if args.scope=='all':
            poses+=sorted(folder.glob('Diag_*'))
        for path in poses:
            arm=path.name
            if arm!='NoForce':
                assert re.fullmatch('Diag_[A-Za-z0-9_.-]+',arm) and k in TYPE_A and model=='v2'
            ready=all((path/(state+'.npz')).exists() for state in STATES)
            if not ready and args.partial:continue
            assert ready, f'Incomplete arm {path}'
            tasks+=rows_for(arm,model,k,seed,path,False)
            diagnostics+=int(arm!='NoForce')
    if args.expect_diag is not None:
        assert diagnostics==args.expect_diag,(diagnostics,args.expect_diag)
    if not args.partial:
        assert len(tasks)==3*(48+diagnostics)
    assert tasks and len({r['id'] for r in tasks})==len(tasks)
    return tasks

def read_pose(r):
    guard()
    p=TEAM/r['source']
    assert r['target'] in TARGETS and C.sha(p)==r['pose_sha']
    return C.pred(p,r['target'],0)

def measure(r):
    # Only swap out the W0 path lookup. No change to E.measure or scoring functions.
    dest=CACHE/(r['cache_key']+'.json')
    if dest.exists():
        assert C.load(dest)['cache_key']==r['cache_key']
        return
    E.sample=read_pose
    out=E.measure(r)
    result=dict(cache_key=r['cache_key'],metrics=out['metrics'],details=out['details'])
    write_json(dest,result)

def annotate(rows):
    jobs=[r for r in rows if not (CACHE/(r['cache_key']+'.lw.json')).exists()]
    if not jobs:return
    py=TEAM.parent/'RFMcoFold_data_recovery_20261202/environment/conda/bin/python'
    with subprocess.Popen([str(py),'-B','-u',str(HERE/'annotate.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          cwd=RUNTIME,text=True) as proc:
        try:
            for r in jobs:
                x=read_pose(r)[0]
                obj=dict(id=r['cache_key'],seq=C.Q[r['target']]['seq'],xyz=[[i,n,v.tolist()] for (i,n),v in sorted(x.items())])
                proc.stdin.write(C.dump(obj)+'\n')
                proc.stdin.flush()
                a=json.loads(proc.stdout.readline())
                assert a['id']==r['cache_key'] and set(map(tuple,a['joint']))==set(map(tuple,a['fr']))&set(map(tuple,a['rna']))
                write_json(CACHE/(r['cache_key']+'.lw.json'),a)
        finally:
            proc.stdin.close()
    assert proc.returncode==0

def combine(r):
    key=r['cache_key']
    scores=C.load(CACHE/(key+'.json'))
    pred=C.load(CACHE/(key+'.lw.json'))
    assert scores['cache_key']==pred['id']==key
    ann={**REF_ANN,key:pred}
    m=dict(**scores['metrics'],**E.lw(ann,r['target'],key))
    for q in ('cww','nc17'):
        m['low_'+q]=m[q+'_true']>=3 and m[q+'_f1']<.5
    m['A_2D']=m['low_cww'] or m['low_nc17']
    m['A']=m['A_geom'] or m['A_2D']
    if r['arm']=='NoForce' and r['state']=='raw':
        lock=RANK[r['base'],r['target'],r['seed']]
        old=LOCKED[lock['id']]
        diff={k:[old.get(k),v] for k,v in m.items() if v!=old.get(k) or k not in old}
        assert not diff, (r['id'],diff)
        assert set(old)==set(lock)|set(m)
    return {**r,**m,'details_file':str((CACHE/(key+'.json')).relative_to(HERE)),
            'annotation_file':str((CACHE/(key+'.lw.json')).relative_to(HERE))}

def emit(tasks,folder):
    data=[combine(r) for r in tasks]
    tsv(folder/'poses.tsv',data)
    write_json(folder/'poses.json',data)
    top=[r for r in data if r['native_top1'] and not r['diagnostic']]
    if top:tsv(folder/'native_top1.tsv',top)
    groups=[]
    for model,arm,state in sorted({(r['base'],r['arm'],r['state']) for r in data}):
        group=[r for r in data if (r['base'],r['arm'],r['state'])==(model,arm,state)]
        for suffix in ('all','native_top1'):
            if suffix=='native_top1' and arm!='NoForce':continue
            a=[r for r in group if suffix=='all' or r['native_top1']]
            if not a:continue
            report=dict(base=model,arm=arm,state=state,subset=suffix,n=len(a),targets=len({r['target'] for r in a}))
            for k in ('geo2','geo4','valid','valid4','pb_complete','pb_pass','stereo_ok','geometry_full','safe','probe_ok',
                      'full15','full20','outside_narrow','tetra_fail','bond_bad','short_link','break_link'):
                report[k]=sum(r[k] for r in a)
            for k in ('lrms','pli','pocket_c1','c1','lddt30','ligand_contact_f1','cww_f1','nc17_f1','clashscore'):
                values=[r[k] for r in a if r.get(k) is not None]
                report[k+'_mean']=sum(values)/len(values) if values else None
                report[k+'_n']=len(values)
            groups.append(report)
    tsv(folder/'summary.tsv',groups)
    stats=dict(rows=len(data),trajectories=len({(r['base'],r['target'],r['seed'],r['arm']) for r in data}),
               distinct_scores=len({r['cache_key'] for r in data}),
               native_raw_exact=sum(r['arm']=='NoForce' and r['state']=='raw' for r in data),
               pb_complete=sum(r['pb_complete'] for r in data),probe_ok=sum(r['probe_ok'] for r in data),method=RUN)
    print(C.dump(stats))
    write_json(folder/'coverage.json',stats)
    assert stats['probe_ok']==stats['rows'] and stats['pb_complete']==stats['rows'],stats
    return stats

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('scope',choices=('smoke','native','all'))
    cli.add_argument('--workers',type=int,choices=range(1,9),default=4)
    cli.add_argument('--partial',action='store_true')
    cli.add_argument('--expect-diag',type=int)
    args=cli.parse_args()
    guard()
    with (RUNTIME/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder=HERE/(args.scope+('_partial' if args.partial else ''))
        tasks=discover(args)
        unique=list({r['cache_key']:r for r in tasks}.values())
        print('identified',len(tasks),'states',len(unique),'unique predictions')
        CACHE.mkdir(parents=True,exist_ok=True)
        todo=[r for r in unique if not (CACHE/(r['cache_key']+'.json')).exists()]
        print('missing scores',len(todo))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(measure,r) for r in todo]
            annotate(unique)
            for i,future in enumerate(futures,1):
                future.result()
                if i%10==0:print('scored',i,'of',len(futures))
        emit(tasks,folder)

if __name__=='__main__':main()
