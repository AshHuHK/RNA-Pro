"""Recompute label-free FP32 inputs to selection, then precommit choices for the wrong pools."""
import sys,os,json,hashlib,csv,math
from pathlib import Path
from selection import RULES,rank
D=Path(__file__).resolve().parent;T=D.parents[1];A=T/'exp/w5a_static_enum';E=T/'exp/w5a_controls'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (D/'SHA256SUMS').exists()
sys.path.insert(0,str(A/'cpu'))
import checks, self_geom, rules
checks.D=D/'runtime'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
mode=sys.argv[1]
assert mode in ['original','wrong']
post=T/'audits/b03_panel_audit/runlist_Post21.tsv'
plan=E/'jobs.json';inputs=D/'prechecked.json'
sel=A/'selection/selections_locked.json'
allow={post,plan,inputs,sel,A/'cwh_scores.json',A/'rfm2d_only_prelocked.json',A/'candidates_P6plus2.json'}
seen=set()
def observe(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(T):return
        if p.is_relative_to(D/'runtime'):return
        if p in allow:
            assert not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT)
            seen.add(p)
            return
        if p in (D/(mode+'_locked.json'),D/(mode+'_locked.part')) and args[2]&os.O_CREAT:return
        raise PermissionError(p)
    if event=='subprocess.Popen':assert args[0] in [str(checks.TOOLS/k) for k in ('reduce','probe')]
sys.addaudithook(observe)
seq={r['id']:r['sequence'] for r in csv.DictReader(post.read_text().splitlines(),delimiter='\t')}
z=read(inputs);jobs=read(plan);old=read(sel)['targets']
assert sha(sel)==z['selection'] and sha(plan)==z['inputs']
graph=read(A/'candidates_P6plus2.json')['targets']
score=read(A/'cwh_scores.json')['targets'];pick=read(A/'rfm2d_only_prelocked.json')['targets']
def one(k,i,m,folder,cmd,prob):
    names=['SHA256SUMS','meta.json','polished.npz','polished_ions.npz','polished_conf.json']
    allow.update(folder/f for f in names)
    hashes={f:h for h,f in (t.split('  ',1) for t in (folder/'SHA256SUMS').read_text().splitlines())}
    assert all(sha(folder/f)==hashes[f] for f in names[1:])
    meta=read(folder/'meta.json')
    assert meta['rings']==cmd and meta['seed']==20261239
    conf=read(folder/'polished_conf.json')['ranking_score']
    x,ions,gates,probe=checks.evaluate(folder,'polished',seq[k])
    un=self_geom.unmasked(x,seq[k],m)
    feat=self_geom.self_cmd(x,ions,cmd) if cmd else {}
    assert math.isfinite(conf) and math.isfinite(probe['clashscore'])
    mismatch={f:[v,meta['polished'][f]] for f,v in gates.items() if f not in ('ccd_min','ccd_max') and meta['polished'][f]!=v}
    obj=dict(slot=i,path=str(folder.relative_to(A if folder.is_relative_to(A) else E)),
             manifest_sha256=sha(folder/'SHA256SUMS'),tape_sha=meta['tape_sha'],safe=gates['all_safety_ok'],
             gates=gates,gpu_count_disagreements=mismatch,probe=probe,clashscore=probe['clashscore'],
             ranking_score=conf,sum_log_p=prob,**feat,**un)
    if folder.is_relative_to(A):
        src=old[k]['slots'][str(i)]
        assert src==obj,(k,i,{f:(src.get(f),v) for f,v in obj.items() if src.get(f)!=v})
    return obj
targets={}
for k in (sorted(seq) if mode=='original' else sorted(z['wrong'])):
    m=graph[k]['m']
    F=A/'results'/k/'20261239'
    rows={0:one(k,0,m,F/'slot0',[],None)}
    if mode=='original':
        for s in graph[k]['slots']:
            i=s['slot']
            rows[i]=one(k,i,m,F/f'slot{i}',s['rings'],score[k][str(i)])
        pools=pick[k]
    else:
        rec=z['wrong'][k]
        for i in range(1,7):
            t='W'+str(i)
            rows[i]=one(k,i,m,E/'results'/k/'20261239'/t,jobs[k][t],rec['scores'][str(i)])
        pools={'P6_Jmax':rec['pre']}
    decisions={}
    for pool,prior in pools.items():
        subset={i:r for i,r in rows.items() if i<=(8 if pool=='P6plus2' else 6)}
        actual=rules.choose(subset,prior)
        independent=rank(subset,prior)
        assert independent=={rule:actual[rule]['slot'] for rule in RULES}
        if mode=='original':
            assert independent==z['selected'][k][pool] and actual==old[k]['pools'][pool]['decisions']
        decisions[pool]=dict(selected=independent,decisions=actual)
    targets[k]=dict(slots=rows,pools=decisions)
    print('FP32',k,len(rows),'slots',len(decisions)*6,'choices')
assert seen==allow
dst=D/(mode+'_locked.json');part=dst.with_suffix('.part')
assert not dst.exists()
with part.open('x') as f:
    json.dump(dict(targets=targets,reads={str(p.relative_to(T)):sha(p) for p in sorted(seen)}),f,allow_nan=False,sort_keys=True)
    f.flush();os.fsync(f.fileno())
os.replace(part,dst)
print(mode,'completed',len(targets),'targets',len(seen),'input files')
