"""Campaign 3, W0 L0 only. Frozen native rank, content-addressed CPU scoring."""
from pathlib import Path
import os, argparse, csv, io, json, sys, hashlib, re, tempfile, multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np

D=Path(__file__).resolve().parent
T=D.parents[2]
A=T/'audits/lig_w0_triage'
R=D.parent/'poses'
B=('v2','v1def')
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.dont_write_bytecode
assert Path(os.environ['TMPDIR'])==D/'runtime'
def guard():
    if any((T/q).exists() for q in ('PAUSE','STOP')):raise SystemExit(3)
def digest(data):
    return hashlib.sha256(data).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def dump(o):
    return json.dumps(o,allow_nan=False,sort_keys=True,ensure_ascii=False,default=lambda a:a.item() if isinstance(a,np.generic) else list(a))
def atomic(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:
        f.write(data)
    os.replace(f.name,p)
def put(p,v):atomic(p,dump(v)+'\n')
def tsv(p,rows):
    fp=io.StringIO()
    w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:dump(v) if isinstance(v,(dict,tuple,list)) else v for k,v in r.items()})
    atomic(p,fp.getvalue())
guard()
assert sha(A/'SHA256SUMS')=='b2a7813ab12ee88686365d7ebbb0d7d34ae54b02df90f9256cac0d981e0231a4'
FROZEN={s[66:]:s[:64] for s in (A/'SHA256SUMS').read_text().splitlines()}
def verified(name):
    p=A/name
    assert sha(p)==FROZEN[name],name
    return p
for filename in ('lig_eval_core.py','allatom.py','graphs.json','deps_eval.sha256'):verified(filename)
sys.path.insert(0,str(A))
import allatom as aa
deps={s[66:]:s[:64] for s in (A/'deps_eval.sha256').read_text().splitlines()}
for f in ('reduce','probe','reduce_wwPDB_het_dict.txt'):
    p=aa.TOOLS/f
    assert sha(p)==deps[str(p)]
w0=A.parent/'lig_b43_review/w0_inputs.tsv'
assert sha(w0)==deps[str(w0)]
Q={q['id']:q for q in csv.DictReader(w0.open(),delimiter='\t')}
def roster():
    rows=[r for r in load(verified('ranking.json')) if r['arm']=='L0']
    assert len(rows)==48 and len(Q)==8
    for base in B:
        for target in Q:
            group=sorted((r for r in rows if r['base']==base and r['target']==target),key=lambda r:(-r['ranking_score'],r['seed']))
            assert [r['rank'] for r in group]==[1,2,3]
            assert sorted(r['seed'] for r in group)==[20270101,20270102,20270103]
            for r in group:assert r['id']==f"{base}_{target}_{r['seed']}_L0"
    return sorted(rows,key=lambda r:(r['rank'],B.index(r['base']),r['target']))
def source(r,version):
    path=Path(r['target'])/str(r['seed'])
    if version=='raw':p=T/('exp/lig_w0_'+r['base'])/'results'/path/'L0/raw.npz'
    else:p=R/version/r['base']/path/'with_rollback.npz'
    assert p.resolve()==p,p
    return p
def arrays(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        return {k:z[k] for k in ('xyz','token','res_name','atom_name','element')}
def probe(x,seq,refresh):
    pdb=aa.pdb_string(x,seq)
    key=digest(pdb.encode())
    cp=D/'cache/probe'/f'{key}.json'
    if refresh or not cp.exists():
        with tempfile.TemporaryDirectory(dir=D/'runtime') as q:
            aa.D=Path(q)
            m=aa.assess_probe(x,seq)
        if cp.exists():assert load(cp)==m
        else:put(cp,m)
    return load(cp),key
def task(job):
    guard()
    r,version,fast,refresh=job
    path=source(r,version)
    data=path.read_bytes()
    h=digest(data)
    orig=data if version=='raw' else source(r,'raw').read_bytes()
    assert digest(orig)==r['raw_sha']
    a=arrays(data)
    if version!='raw':
        raw=arrays(orig)
        for key in ('token','res_name','atom_name','element'):assert np.array_equal(a[key],raw[key]),(path,key)
    xyz=a['xyz']
    assert xyz.dtype==np.float32 and xyz.shape==(1,r['atoms'],3) and np.isfinite(xyz).all(),path
    target=r['target']
    seq=Q[target]['seq']
    idx=[(int(i),str(n)) for i,n in zip(a['token'],a['atom_name'],strict=True)]
    x={key:v for key,v in zip(idx,xyz[0],strict=True) if key[0]<len(seq)}
    assert len(x)==sum(k[0]<len(seq) for k in idx)
    pm,probe_key=probe(x,seq,refresh)
    row=dict(version=version,base=r['base'],target=target,seed=r['seed'],w0_rank=r['rank'],native_top1=r['rank']==1,id=r['id'],
             ranking_score=r['ranking_score'],input_sha=h,raw_sha=r['raw_sha'],pdb_sha=probe_key,probe_ok=True,**pm)
    if not fast:row.update(full(data,r,refresh))
    if version=='raw':
        w=load(verified('per_pose/'+r['id']+'.json'))
        assert w['locked']==r
        diff={k:(v,w['metrics'][k]) for k,v in row.items() if k in w['metrics'] and w['metrics'][k]!=v}
        assert not diff,(r['id'],diff)
    return row
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--versions',nargs='+',default=['raw'])
    parser.add_argument('--top1',action='store_true')
    parser.add_argument('--probe-only',action='store_true')
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--jobs',type=int,default=6,choices=range(1,17))
    parser.add_argument('--out',default='latest')
    parser.add_argument('--manifest-only',action='store_true')
    a=parser.parse_args()
    vs=list(dict.fromkeys(['raw',*a.versions]))
    assert all(re.fullmatch(r'raw|v31|v4[a-zA-Z0-9_-]*',v) for v in vs),vs
    assert re.fullmatch('[a-zA-Z0-9_-]+',a.out)
    rows=roster()
    if a.manifest_only:
        items=[]
        for r in rows:
            p=source(r,'raw')
            assert sha(p)==r['raw_sha']
            items.append(dict(base=r['base'],target=r['target'],seed=r['seed'],w0_rank=r['rank'],native_top1=r['rank']==1,
                              ranking_score=r['ranking_score'],id=r['id'],raw=str(p.relative_to(T)),raw_sha=r['raw_sha']))
        tsv(D/'w0.tsv',items)
        print('w0.tsv',len(items),sha(D/'w0.tsv'))
        return
    if a.top1:rows=[r for r in rows if r['rank']==1]
    if not a.probe_only:
        import lig_eval_core
    jobs=[(r,v,a.probe_only,a.refresh) for r in rows for v in vs]
    for r,v,*_ in jobs:
        p=source(r,v)
        if not p.is_file():raise FileNotFoundError(str(p))
    print('W0 L0',len(jobs),'inputs',vs,'probe_only',a.probe_only,'top1',a.top1,'jobs',a.jobs)
    with ProcessPoolExecutor(a.jobs,mp_context=multiprocessing.get_context('fork')) as pool:
        result=list(pool.map(task,jobs))
    for m in result:
        assert sha(source(m,m['version']))==m['input_sha']
    report(a,vs,result)
def mean(rows,k):
    return sum(r[k] for r in rows)/len(rows)
def summarize(rows,fast):
    out=dict(n=len(rows),probe_clashes=sum(r['probe_clashes'] for r in rows),delta_probe=sum(r['delta_probe_clashes'] for r in rows),
             clashscore=mean(rows,'clashscore'),delta_clashscore=mean(rows,'delta_clashscore'),
             probe_better=sum(r['delta_probe_clashes']<0 for r in rows),probe_worse=sum(r['delta_probe_clashes']>0 for r in rows))
    if not fast:
        for k in ('safe','valid','geo2','valid4','pb_pass','pb_complete','stereo_ok','geometry_full','full15','full20','rr20','rl20','ll20',
                  'missing_link','short_link','break_link','outside_narrow','bond_bad','tetra_fail','sugar1','sugar2','sugar3','sugar4',
                  'safe_gained','safe_lost','valid_gained','valid_lost','pb_lost'):
            out[k]=sum(r[k] for r in rows)
        for k in ('pli','lrms','c1','pocket_c1','lddt30','lrms_chain'):
            out[k]=mean(rows,k)
            out['delta_'+k]=mean(rows,'delta_'+k)
        out['min_delta_pli']=min(r['delta_pli'] for r in rows)
        out['max_delta_lrms']=max(r['delta_lrms'] for r in rows)
    return out
def report(args,vs,rows):
    fast=args.probe_only
    out=D/'reports'/args.out
    raw={r['id']:r for r in rows if r['version']=='raw'}
    fields=['probe_clashes','clashscore']
    if not fast:fields+=['pli','lrms','c1','pocket_c1','lddt30','lrms_chain','safe','valid','pb_pass']
    for r in rows:
        b=raw[r['id']]
        for k in fields:r['delta_'+k]=r[k]-b[k]
        if not fast:
            for k in ('safe','valid','pb_pass'):
                label=k.split('_')[0]
                r[label+'_gained']=r[k] and not b[k]
                r[label+'_lost']=b[k] and not r[k]
    summary=[];strata=[]
    for scope in (['top1'] if args.top1 else ['top1','all']):
        for version in vs:
            for base in (*B,'pooled'):
                part=[r for r in rows if r['version']==version and (base=='pooled' or r['base']==base) and (scope=='all' or r['native_top1'])]
                meta=dict(scope=scope,version=version,base=base)
                assert len(part)==(16 if base=='pooled' else 8)*(1 if scope=='top1' else 3)
                line=dict(**meta,**summarize(part,fast))
                summary.append(line)
                print(scope,version,base,'n',line['n'],'probe',line['probe_clashes'],'d_probe',line['delta_probe'],
                    *(('safe',line['safe'],'valid',line['valid'],'d_pli',format(line['delta_pli'],'.6f'),'d_lrms',format(line['delta_lrms'],'.6f')) if not fast else ()))
                for k in ('target','seed','w0_rank'):
                    for v in sorted({r[k] for r in part}):
                        strata.append(dict(**meta,stratum=k,value=v,**summarize([r for r in part if r[k]==v],fast)))
    gates={}
    for version in vs:
        top={r['base']:r for r in summary if r['version']==version and r['scope']=='top1'}
        assert version!='raw' or [top[b]['probe_clashes'] for b in (*B,'pooled')]==[151,172,323]
        checks={'probe_v2_le151':top['v2']['probe_clashes']<=151,'probe_v1def_le172':top['v1def']['probe_clashes']<=172,
                'probe_total_lt323':top['pooled']['probe_clashes']<323}
        if not fast:
            for b in B:
                checks['safe_'+b]=top[b]['safe']>=(8 if b=='v2' else 7)
                checks['valid_'+b]=top[b]['valid']>=3
            for r in summary:
                if r['version']==version:checks[f"pli_{r['scope']}_{r['base']}"]=r['delta_pli']>=-.01
        gates[version]=dict(checks=checks,all_reported=all(checks.values()),complete_48=not(fast or args.top1))
    guard()
    for n,z in [('poses',rows),('summary',summary),('strata',strata)]:tsv(out/(n+'.tsv'),z)
    put(out/'gates.json',gates)
    put(out/'poses.json',rows)
    put(out/'run.json',dict(versions=vs,probe_only=fast,top1=args.top1,inputs=len(rows),frozen_rank=FROZEN['ranking.json'],
                          frozen_eval=FROZEN['lig_eval_core.py'],frozen_probe=FROZEN['allatom.py'],score_sha=sha(D/'score.py'),shell_sha=sha(D/'run.sh')))
    atomic(out/'inputs.sha256',''.join(r['input_sha']+'  '+os.path.relpath(source(r,r['version']),out)+'\n' for r in rows))
    names=['poses.tsv','summary.tsv','strata.tsv','poses.json','gates.json','run.json','inputs.sha256']
    atomic(out/'outputs.sha256',''.join(sha(out/n)+'  '+n+'\n' for n in names))
    print(out.relative_to(D.parent),sha(out/'outputs.sha256'))
def full(data,r,refresh):
    """Frozen reference comparisons and exact W0 physical/PB calls on L0 only."""
    import lig_eval_core as e
    k=r['target'];ccd=Q[k]['ccd'];seq=Q[k]['seq']
    x,u,ions=e.pred(io.BytesIO(data),k,0)
    h=hashlib.sha256(k.encode()+b'\x00')
    for i,a in sorted(x):
        h.update(f"{i}.{a}\n".encode())
        h.update(x[i,a].tobytes())
    h.update(u.tobytes())
    cp=D/'cache/full'/(h.hexdigest()+'.json')
    if refresh or not cp.exists():
        y,v=e.reference(k)
        m=e.score_frame(x,u,y,v,ccd)
        m['horn_delta']=e.crossfit(x,u,y,v,ccd,m)
        m.update(family=e.Y[k]['family'],n_nt=len(seq),release=e.Y[k]['ordinal1'],ccd=ccd)
        geom,details=e.physical(x,u,ions,seq,ccd)
        pb,details['pb_full']=e.pose(ccd,u,x,ions,seq)
        m.update(geom)
        m.update(pb)
        m['chemistry']=m['pb_pass'] and m['stereo_ok']
        m['safe']=m['geometry_full'] and m['chemistry']
        m['geo2']=m['lrms']<2.
        m['geo4']=m['lrms']<4.
        m['valid']=m['safe'] and m['geo2']
        m['valid4']=m['safe'] and m['geo4']
        z=dict(metrics=m,details=details)
        if cp.exists():assert dump(load(cp))==dump(z)
        else:put(cp,z)
    return dict(**load(cp)['metrics'],full_key=h.hexdigest())
if __name__=="__main__":main()
