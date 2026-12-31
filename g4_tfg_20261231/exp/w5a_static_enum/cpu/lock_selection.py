"""One-shot, label-free selector. Consume only sealed polished predictions, score inputs and paired K2 metadata."""
import csv,hashlib,json,io,math,os,sys
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and sys.dont_write_bytecode
from checks import evaluate,TOOLS
from rules import RULES,choose
from self_geom import self_cmd,unmasked
HERE=Path(__file__).resolve().parent
W=HERE.parent
D=W.parents[1]
ROOT=D.parent
ROSTER=D/'audits/b03_panel_audit/runlist_Post21.tsv'
S_SHA='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
PRE='301496be9874b3c903e6a0d9953e122175114183c454e83f46978cc09444ff18'
SEED=20261239
JOB=W/'static1'
SELECTION=W/'selection'
TEMP=W/('.selection_'+str(os.getpid()))
RESULTS=W/'results'
READ={}
SEEN=set()
allow={ROSTER,W/'prelaunch.sha256',W/'inputs.sha256',W/'src/SHA256SUMS',
       W/'cpu/pre_gpu.sha256',JOB/'SHA256SUMS',JOB/'verified.json'}
allow.update(W/name for name in ['candidates_P6.json','candidates_P6plus2.json','rfm2d_only_prelocked.json','cwh_scores.json'])
allow.update(TOOLS/n for n in ['reduce','probe','reduce_wwPDB_het_dict.txt'])
allow.update(HERE/name for name in ['checks.py','self_geom.py','rules.py','lock_selection.py'])
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(TEMP):return
        if p in allow:
            assert not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT),p
            SEEN.add(p)
            return
        if p.is_relative_to(ROOT) or p.is_relative_to(TOOLS):raise PermissionError(p)
    if event=='subprocess.Popen':
        assert args[0] in [str(TOOLS/k) for k in ('reduce','probe')]
sys.addaudithook(audit)
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p,expected=None):
    assert p in allow and p.resolve()==p
    b=p.read_bytes()
    h=digest(b)
    if expected is not None:assert h==expected,(p,h,expected)
    assert READ.setdefault(p,h)==h
    return b
def obj(p,h=None):return json.loads(read(p,h))
def manifest(p,h=None):
    rows=[s.split('  ',1) for s in read(p,h).decode().splitlines()]
    m={k:v for v,k in rows}
    assert len(rows)==len(m)>0 and all(len(v)==64 for v in m.values())
    return m

def panel():
    pre=manifest(W/'prelaunch.sha256',PRE)
    rules=manifest(HERE/'pre_gpu.sha256',pre['cpu/pre_gpu.sha256'])
    for s in ['checks.py','self_geom.py','rules.py']:read(HERE/s,rules[s])
    read(HERE/'lock_selection.py')
    src=digest(read(W/'src/SHA256SUMS',pre['src/SHA256SUMS']))
    data=manifest(W/'inputs.sha256',pre['inputs.sha256'])
    p6,p8,scores,picks=[obj(W/s,data[s])['targets'] for s in
        ('candidates_P6.json','candidates_P6plus2.json','cwh_scores.json','rfm2d_only_prelocked.json')]
    roster=list(csv.DictReader(io.StringIO(read(ROSTER,S_SHA).decode()),delimiter='\t'))
    assert len(roster)==12 and {r['id'] for r in roster}==p6.keys()==p8.keys()==picks.keys()==scores.keys()
    assert sum(len(r['slots']) for r in p8.values())==88
    for r in roster:
        n=r['id']
        assert r['sha256']==digest(r['sequence'].encode())
        slots=p8[n]['slots']
        assert p6[n]==dict(m=p8[n]['m'],slots=slots[:6])
        assert [s['slot'] for s in slots]==([] if n=='8FYH' else list(range(1,9)))
        for key,limit in [('P6',6),('P6plus2',8)]:
            options=[s['slot'] for s in slots[:limit]]
            assert picks[n][key]==(min(options,key=lambda i:(-scores[n][str(i)],i)) if options else 0)
    return roster,p8,scores,picks,src,data['candidates_P6plus2.json']

def endpoint(row,seq,n,m,s,Q,score,src,pin):
    d=RESULTS/n/str(SEED)/f'slot{s}'
    assert d==W/row['path']
    allow.update(d/name for name in ('SHA256SUMS','meta.json','polished_conf.json','polished.npz','polished_ions.npz'))
    files=manifest(d/'SHA256SUMS',row['sha'])
    meta=obj(d/'meta.json',files['meta.json'])
    assert (meta['name'],meta['entity'],meta['slot'],meta['seed'])==(n,'K2',s,SEED)
    assert meta['arm']==('CoordTwoStage' if s else 'NoForceV2')
    assert meta['rings']==Q and meta['tape_sha']==row['tape_sha']
    assert meta['src_sha']==src and meta['pool_sha']==pin
    rank=obj(d/'polished_conf.json',files['polished_conf.json'])['ranking_score']
    assert math.isfinite(rank)
    for name in ('polished.npz','polished_ions.npz'):read(d/name,files[name])
    x,ions,safety,probe=evaluate(d,'polished',seq)
    assert math.isfinite(probe['clashscore'])
    disagreement={k:[safety[k],meta['polished'][k]] for k in safety if k not in ('ccd_max','ccd_min')
                  and safety[k]!=meta['polished'][k]}
    un=unmasked(x,seq,m)
    cmd=self_cmd(x,ions,Q) if s else {}
    for name in ('polished.npz','polished_ions.npz','SHA256SUMS'):read(d/name)
    return dict(slot=s,path=row['path'],manifest_sha256=row['sha'],tape_sha=row['tape_sha'],
                safe=safety['all_safety_ok'],gates=safety,gpu_count_disagreements=disagreement,
                probe=probe,clashscore=probe['clashscore'],ranking_score=rank,sum_log_p=score,**cmd,**un)
def write(p,b):
    with p.open('xb') as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    return digest(b)
def dump(v):
    return (json.dumps(v,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()
def main():
    roster,p8,scores,picks,src,pin=panel()
    if sys.argv[1:]==['--inputs-only']:
        print('PASS',len(roster),sum(len(r['slots']) for r in p8.values()),src,pin)
        return
    assert not sys.argv[1:] and not SELECTION.exists() and not TEMP.exists()
    state=obj(JOB/'verified.json',manifest(JOB/'SHA256SUMS')['verified.json'])
    assert state['verified_after']==4092 and state['pool_sha']==pin and state['src_sha']==src
    inv=state['inventory']
    assert len(inv)==100
    for name in ('reduce','probe','reduce_wwPDB_het_dict.txt'):read(TOOLS/name)
    result={}
    count=0
    for entry in roster:
        if (D/'STOP').exists() or (D/'PAUSE').exists():raise SystemExit(3)
        n=entry['id'];seq=entry['sequence'];m=p8[n]['m']
        features={}
        for cmd in [dict(slot=0,rings=[]),*p8[n]['slots']]:
            s=cmd['slot']
            row=inv[f'{n}/{s}']
            features[s]=endpoint(row,seq,n,m,s,cmd['rings'],scores[n].get(str(s)),src,pin)
            count+=1
        assert len({z['tape_sha'] for z in features.values()})==1
        pools={}
        for key,k in [('P6',6),('P6plus2',8)]:
            opts={i:v for i,v in features.items() if i<=k}
            decisions=choose(opts,picks[n][key])
            assert list(decisions)==list(RULES)
            selected={name:z['slot'] for name,z in decisions.items()}
            assert all(i is None or opts[i]['safe'] for i in selected.values())
            pools[key]=dict(selected=selected,decisions=decisions)
        result[n]=dict(m=m,slots=features,pools=pools)
        print(n,'processed',count,flush=True)
    assert count==100 and SEEN==READ.keys()
    assert panel()[4:]==(src,pin)
    assert SEEN==READ.keys()
    access={str(p.relative_to(D)) if p.is_relative_to(D) else str(p):h for p,h in READ.items()}
    saved=dict(seed=SEED,prelaunch_sha=PRE,primary=['P6','R_SelfCmd'],rules=RULES,targets=result,
               endpoint='polished',raw_policy='same slot',F=0,null_is_failure=True)
    TEMP.mkdir()
    manifest_rows=[]
    for name,value in [('selections_locked.json',saved),('access.json',access)]:
        h=write(TEMP/name,dump(value))
        manifest_rows.append(h+'  '+name)
    h=write(TEMP/'SHA256SUMS',('\n'.join(manifest_rows)+'\n').encode())
    assert not SELECTION.exists()
    TEMP.rename(SELECTION)
    print('LOCKED',h,*manifest_rows,sep='\n')
if __name__=='__main__':main()
