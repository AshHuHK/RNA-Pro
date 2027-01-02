"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD. Native query-only Stage 3B inference and CPU validation."""
import argparse, hashlib, importlib.util, io, json, os, re, sys, tempfile, time, types, zipfile
from pathlib import Path

TAG='NON_PRODUCTION_RESEARCH · Stage 2 HOLD'
K=Path('/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeE_pkg1_boost_p1_p2')
E=K/'codex_E1'
J=K/'src/stage3b_direct'
CPU=E/'stage3b_direct_cpu'
PUB=E/'stage3b_smoke_v1'
RUNS=K/'runs'
REP=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
PIN='52c0d5706c831567b4ccb01a9f27b02d56589d1736d26a55b2d8e2c1f3f6162e'
FILES={'stage3b_native.py':'07836b791b6f6aa25af346f459e1f9518a7b296054b95e4495c3b0c1897e7140',
       'stage3b_tape.py':'0eb3948f0818bda6d653cabff0fd6712649eda3fbd9e37d3763b781d69d92631',
       'stage3b_io.py':'72bf90e8faca5a45a1eaffaaae1a200b0101dff9fc6b563feddedd79c220cf34'}
def require(ok,why):
    if not ok:raise RuntimeError(TAG+' | '+why)
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(r):return (json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
def checked(p):
    require(p.resolve(strict=True)==p and p.is_file() and p.stat().st_nlink==1,'regular file')
    return p.read_bytes()
def scoped(p,parent):
    require(p is not None and not any(s in ('confirmation.jsonl','codex_E2','bioassembly_pkl') or
            re.search(r'(?<![0-9])432[0-9]{4}(?![0-9])',s) for s in p.parts),'forbidden path')
    require(p.is_absolute() and parent in p.parents and '..' not in p.parts and
            re.fullmatch(r'[A-Za-z0-9_./-]+',str(p.relative_to(parent))) and p.resolve()==p,'path scope')
    return p

class Sources:
    def __init__(self,sources):
        self.paths={}
        self.used=[]
        for p,h in sources.items():
            rel=p.relative_to(REP if REP in p.parents else J)
            parts=rel.with_suffix('').parts
            pkg=parts[-1]=='__init__'
            self.paths['.'.join(parts[:-1] if pkg else parts)]=(p,h,pkg)
    def find_spec(self,fullname,path=None,target=None):
        if fullname in self.paths:
            p,_,pkg=self.paths[fullname]
            return importlib.util.spec_from_file_location(fullname,p,loader=self,submodule_search_locations=[] if pkg else None)
        if fullname.split('.')[0] in ('configs','protenix') or fullname.startswith('stage3b_'):
            raise ImportError('outside approved source closure '+fullname)
        return None
    def create_module(self,spec):return None
    def exec_module(self,module):
        p,h,_=self.paths[module.__name__]
        source=p.read_bytes()
        require(sha(source)==h,'source changed')
        self.used.append(module.__name__)
        exec(compile(source,str(p),'exec',dont_inherit=True,optimize=1),module.__dict__)

def read_sources():
    payload=(J/'host.sha256').read_bytes()
    require(sha(payload)==PIN,'source manifest')
    sources={}
    for row in payload.decode('ascii').splitlines():
        h,rel=row.split('  ')
        p=REP/rel
        require(p.resolve()==p and REP in p.parents and p.suffix=='.py' and sha(p.read_bytes())==h,'host source')
        sources[p]=h
    return sources


def setup():
    global torch,np,native,streams,wire
    require(sys.flags.optimize==1 and sys.dont_write_bytecode and os.environ.get('PYTHONHASHSEED')=='0','-O -B seed 0')
    require(Path(__file__).resolve()==K/'src/stage3b_direct_gpu.py','fixed root')
    for k in ('HOME','TMPDIR','XDG_CACHE_HOME','TORCH_HOME','HF_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH',
              'TORCHINDUCTOR_CACHE_DIR','MPLCONFIGDIR','NUMBA_CACHE_DIR'):
        os.environ[k]=str(CPU if k in ('HOME','TMPDIR') else CPU/k)
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',LAYERNORM_TYPE='torch',FUSED_DROPOUT_RESIDUAL='False',
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    env=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix')
    require(Path(sys.executable).resolve()==env/'bin/python3.12' and not os.getenv('PYTHONPATH'),'Python')
    if sys.flags.no_site:sys.path.append(str(env/'lib/python3.12/site-packages'))
    sources=read_sources()
    require(len(sources)==44 and 'protenix' not in sys.modules,'host closure')
    sources.update({J/k:h for k,h in FILES.items()})
    sys.meta_path.insert(0,Sources(sources))
    def disabled(*a,**kw):raise RuntimeError('No TFG')
    stub=types.ModuleType('protenix.tfg')
    stub.TFGEngine=stub.parse_tfg_config=disabled
    sys.modules[stub.__name__]=stub
    import numpy as np, torch, stage3b_io as wire, stage3b_tape as streams, stage3b_native as native
    require(torch.__version__=='2.7.1+cu126' and torch.version.cuda=='12.6' and np.__version__=='2.4.3','runtime')
    return dict(tag=TAG,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,sources=FILES,host_index=PIN,
        script=sha(checked(Path(__file__).resolve())),checkpoint=native.WEIGHTS,template=native.check_template_source())

def smoke_row():
    seeds=streams.smoke_seeds()
    return dict(ordinal=0,slot=0,input_dir='',inputs=wire.TRIO,axis_sha256=wire.AXIS,seeds=seeds,
                seeds_sha256='e06a5a441ed370bce84f4786f577e0b1881bc5cbabd644ddf0c0093fbbe45e59',
                tape_sha256=streams.SMOKE_TAPE,query_sha256=streams.SMOKE_QUERY)

def load_input(root,row,smoke):
    index,slot=row['ordinal'],row['slot']
    wire.check_slot('smoke' if smoke else 'formal',index,slot)
    streams.validate_seeds(row['seeds'])
    require(wire.hashed(np.array(row['seeds'],dtype='<u8'))==row['seeds_sha256'] and
            row['query_sha256']==streams.SMOKE_QUERY and wire.valid(row['tape_sha256']),'streams')
    if smoke:
        require(row==smoke_row(),'public pin')
        # Use the signed three-file schema, with no directory enumeration of the public source.
        with tempfile.TemporaryDirectory(dir=CPU) as tmp:
            for name,h in wire.TRIO.items():
                blob=checked(PUB/name)
                require(sha(blob)==h,'input hash')
                (Path(tmp)/name).write_bytes(blob)
            raw,g,m=wire.read_bundle(Path(tmp),wire.TRIO)
    else:
        require(re.fullmatch('[0-9_]+',row['input_dir']) is not None,'opaque directory')
        raw,g,m=wire.read_bundle(scoped(root/row['input_dir'],root),row['inputs'])
    require(m['axis_sha256']==row['axis_sha256'] and m['slot']==slot and m['mode'] in ('rna','rnp')
            and len(g)==15 and len(raw)==37,'axis, topology, slot')
    if not smoke:
        require(all(m[k]==row[k] for k in ('mode','n_atoms','n_tokens')),'schedule metadata')
    f=wire.model_features(raw)
    require(len(f)==23,'features')
    return f,{k:m[k] for k in ('n_atoms','n_tokens','slot','mode','axis_sha256','release_date','cutoff')}

def model(device):
    host=native.load_host(REP/'checkpoint'/(native.NAME+'.pt'),native.WEIGHTS,device)
    require(len(host.state_dict())==4174 and sum(x.numel() for x in host.parameters())==368484735,'host inventory')
    return host

def cpu_check():
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    audit=setup()
    row=smoke_row()
    f,m=load_input(None,row,True)
    seeds=row['seeds']
    tape=streams.make_tape(seeds,m['n_atoms'])
    streams.verify_tape(tape,m['n_atoms'],row['tape_sha256'])
    q,_=streams.make_query(seeds)
    streams.verify_query(q,row['query_sha256'])
    cpu=torch.device('cpu')
    host=model(cpu)
    with native.guarded(host,q) as calls:
        tensors=native.trunk(host,f,cpu)
        values=tensors[1:]+native.caches(host,tensors)
        require(all(torch.isfinite(x).all().item() for x in values),'finite trunk')
    require(calls==dict(template=0,msa=10,recycles=10,denoise=0,confidence=0,distogram=0),'CPU calls')
    audit.update(m,calls=calls,inputs=row['inputs'],tape=row['tape_sha256'],query=row['query_sha256'],
                 scope='CPU trunk and caches only, no prediction',columns=len(f),status='PASS')
    print(encode(audit).decode(),flush=True)
PUBLIC=E/'stage3b_119_inputs'
SCHEDULE='22fa7d4764d6e380c21623c4eefdaa1d33c534c84d2c4268d29c201c713d8101'
BUNDLE='f65d7e4e674780f6b91ce0503df1392a3ca525269b3ab32eac9259eb7d9b92af'
def records(root,path):
    require(root==PUBLIC and path==root/'schedule_public.json','fixed inputs')
    data=checked(scoped(path,E))
    require(len(data)==112046 and sha(data)==SCHEDULE,'public schedule')
    spec=wire.parse(data)
    require(type(spec) is dict and set(spec)=={'tag','records'} and spec['tag']==TAG,'schedule')
    raw=spec['records']
    require(type(raw) is list and len(raw)==119,'panel size')
    rows=[]
    seen=set()
    fields=set('ordinal slot lane mode n_atoms n_tokens meta_sha256 infer_sha256 topo_sha256 axis_sha256 seeds seeds_sha256 tape_sha256 query_sha256'.split())
    for n,src in enumerate(raw):
        require(type(src) is dict and set(src)==fields and src['ordinal']==n and src['lane']==n%2 and
                all(type(src[k]) is int for k in ('ordinal','slot','lane','n_atoms','n_tokens')),'schedule schema/order')
        wire.check_slot('formal',n,src['slot'])
        r=src.copy()
        r['inputs']={k:r.pop(k.split('.')[0]+'_sha256') for k in wire.TRIO}
        r['input_dir']=f'{n:03d}'
        require(r['mode'] in ('rna','rnp') and all(wire.valid(h) for h in
            (*r['inputs'].values(),r['axis_sha256'],r['tape_sha256'])) and r['query_sha256']==streams.SMOKE_QUERY,'formal pins')
        seeds=streams.validate_seeds(r['seeds'])
        require(wire.hashed(np.asarray(seeds,dtype='<u8'))==r['seeds_sha256'],'seed pin')
        for seed in seeds:
            require(seed&0xffffffff not in seen,'seed collision')
            seen.add(seed&0xffffffff)
        rows.append(r)
    require(len({r['tape_sha256'] for r in rows})==119 and
            [[sum(r['mode']==m for r in rows[i::2]) for m in ('rna','rnp')] for i in (0,1)]==[[49,11],[49,10]],'panel balance')
    return rows

def audit_inputs(a):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    audit=setup()
    rows=records(a.inputs_dir,a.schedule)
    inventory={'schedule_public.json':SCHEDULE}
    for row in rows:
        f,m=load_input(PUBLIC,row,False)
        for name,h in row['inputs'].items():
            inventory[row['input_dir']+'/'+name]=h
        streams.verify_tape(streams.make_tape(row['seeds'],m['n_atoms']),m['n_atoms'],row['tape_sha256'])
        q,_=streams.make_query(row['seeds'])
        streams.verify_query(q,row['query_sha256'])
        del f
    require(len(inventory)==358,'file count')
    for name in inventory:
        require((PUBLIC/name).stat().st_mode & 0o777 == 0o444,'read-only')
    require(sha((json.dumps(inventory,sort_keys=True,separators=(',',':'))+'\n').encode())==BUNDLE,'bundle digest')
    audit.update(schedule=SCHEDULE,bundle=BUNDLE,files=len(inventory),pools=len(rows),seeds=14*len(rows),
                 tape=len(rows),query=len(rows),status='PASS',scope='CPU only, no predictions')
    commit(CPU/'formal_inputs.json',encode(audit))
    print(TAG,audit,flush=True)

def jobs(a):
    if a.mode=='smoke':
        require(a.schedule is None and a.inputs_dir is None and a.device=='cuda:0' and a.shard_idx==0,'one public smoke')
        return [smoke_row()],None
    require(a.num_shards==2 and a.shard_idx in (0,1) and a.device=='cuda:'+str(a.shard_idx),'even/odd split')
    return records(a.inputs_dir,a.schedule)[a.shard_idx::2],SCHEDULE

def commit(path,body):
    # Link a fully written file into place. Never overwrite a previous target.
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    try:os.link(tmp,path)
    finally:tmp.unlink()
    require(checked(path)==body,'persistence')
    return sha(body)

def validate_arrays(arr,n):
    require(set(arr)==set(native.COLUMNS)|{'pred_coords','top1_idx'},'output columns')
    for k,v in arr.items():
        shape,dtype={'pred_coords':((10,n,3),'<f4'),'top1_idx':((),'<i8')}.get(k,((10,),'<f8'))
        require(v.dtype.str==dtype and v.shape==shape and v.flags.c_contiguous and np.isfinite(v).all(),'output '+k)
    require(int(arr['top1_idx'])==native.rank(arr['ranking_scores']),'first maximum')
    return {k:wire.hashed(v) for k,v in arr.items()}

def verify(out,name,identity):
    meta=wire.parse(checked(out/(name+'.meta.json')))
    require(all(meta[k]==v for k,v in identity.items()),'target or runtime mismatch')
    raw=checked(out/(name+'.npz'))
    require(sha(raw)==meta['data_sha256'],'prediction digest')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        require(len(z.files)==7,'NPZ inventory')
        arr={k:z[k] for k in z.files}
    require(validate_arrays(arr,meta['n_atoms'])==meta['array_sha256'] and
            meta['top1_idx']==meta['top1']==int(arr['top1_idx']) and
            meta['calls']==dict(template=0,msa=10,recycles=10,denoise=200,distogram=1,
                               confidence=2 if meta['n_tokens']>220 else 1) and
            [r['slot'] for r in meta['draws']]==list(range(10)),'readback')
    for i,draw in enumerate(meta['draws']):
        require(draw['raw_sha256']==wire.hashed(arr['pred_coords'][i]) and
                all(draw[k]==arr[k][i] for k in native.COLUMNS),'per-slot readback')
    return arr,meta

def write_pool(out,name,identity,arr,trace):
    arr=dict(arr,top1_idx=np.asarray(trace['top1'],dtype='<i8'))
    digests=validate_arrays(arr,identity['n_atoms'])
    require(all(trace['array_sha256'][k]==digests[k] for k in digests if k!='top1_idx'),'native arrays')
    require(all(trace[k]==identity[k] for k in trace.keys() & identity.keys()),'metadata mismatch')
    buf=io.BytesIO()
    np.savez(buf,**arr)
    with zipfile.ZipFile(buf,'a') as z:z.comment=TAG.encode()
    h=commit(out/(name+'.npz'),buf.getvalue())
    meta={**identity,**trace,'array_sha256':digests,'top1_idx':trace['top1'],'data_sha256':h}
    commit(out/(name+'.meta.json'),encode(meta))
    return verify(out,name,identity)

def compare(first,second):
    a,x=first
    b,y=second
    same={k:a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes() for k in a}
    require(all(same.values()) and all(x[k]==y[k] for k in ('draws','top1_idx','array_sha256','calls','parts',
               'seeds_sha256','tape_sha256','query_sha256','axis_sha256')),'non-repeatable smoke')
    return same

def run(a):
    started=time.perf_counter()
    audit=setup()
    rows,plan_sha=jobs(a)
    smoke=a.mode=='smoke'
    out=a.out_dir or RUNS/'stage3b_direct_smoke'
    require(out.parent==RUNS and scoped(out,RUNS)==out,'output root')
    require(out==RUNS/('stage3b_direct_smoke' if smoke else 'stage3b_119_raw_gpu'),'fixed run')
    receipt=wire.parse(checked(CPU/'formal_inputs.json'))
    require(all(receipt[k]==v for k,v in audit.items()) and receipt['bundle']==BUNDLE and
            receipt['schedule']==SCHEDULE and receipt['status']=='PASS','preflight')
    if not smoke:
        prior=wire.parse(checked(RUNS/'stage3b_direct_smoke/smoke.json'))
        require(prior['status']=='PASS' and prior['script']==audit['script'] and len(prior['array_equal'])==7 and
                all(prior['array_equal'].values()) and len(prior['results'])==2,'smoke prerequisite')
        polish=wire.parse(checked(RUNS/'stage3b_direct_smoke_polish/manifest.json'))
        require(polish['status']=='COMPLETE' and polish['n']==50 and polish['errors']==0 and
                polish['meta_sha256']['smoke_0']==prior['results'][0]['meta_sha256'],'polish prerequisite')
    out.mkdir(mode=0o700,exist_ok=not smoke)
    commit(out/('start_'+str(a.shard_idx)+'.json'),encode(dict(audit,device=a.device,plan=plan_sha,time_ns=time.time_ns())))
    device=torch.device(a.device)
    torch.cuda.set_device(device)
    require(torch.cuda.get_device_name(device)=='NVIDIA H800','expected H800')
    def peak():
        torch.cuda.synchronize(device)
        return dict(max_memory_allocated=torch.cuda.max_memory_allocated(device),
                    max_memory_reserved=torch.cuda.max_memory_reserved(device))
    host=model(device)
    timing=dict(load_including_startup_s=time.perf_counter()-started)
    results=[]
    first=None
    matched=None
    for row in rows:
        n=row['ordinal']
        f,m=load_input(a.inputs_dir,row,smoke)
        for rep in range(2 if smoke else 1):
            name=f'smoke_{rep}' if smoke else f"{n:03d}"
            identity=dict(m,**{k:v for k,v in row.items() if k!='seeds'})
            identity.update(tag=TAG,host=audit,device=a.device,schedule_sha256=plan_sha,repetition=rep,phase=a.mode)
            require(not os.path.lexists(out/(name+'.failed.json')),'preserve failed pool, no retry')
            files=[out/(name+ext) for ext in ('.npz','.meta.json')]
            resumed=any(os.path.lexists(p) for p in files)
            if resumed:
                raise RuntimeError('already started, no retries')
            else:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                begin=time.perf_counter()
                try:
                    arr,trace=native.pool(host,f,row['seeds'],row['tape_sha256'],device)
                    trace.update(peak(),template_calls=trace['calls']['template'],seconds=time.perf_counter()-begin)
                    pool=write_pool(out,name,identity,arr,trace)
                except Exception as exc:
                    failure=dict(identity,name=name,error=type(exc).__name__,reason=str(exc)[:400],slots_failed=10,
                                 seconds=time.perf_counter()-begin,max_memory_allocated=torch.cuda.max_memory_allocated(device),
                                 max_memory_reserved=torch.cuda.max_memory_reserved(device))
                    digest=commit(out/(name+'.failed.json'),encode(failure))
                    if smoke or not isinstance(exc,torch.cuda.OutOfMemoryError):raise
                    results.append(dict(name=name,failed_sha256=digest,slots_failed=10,error=failure['error']))
                    print(TAG,results[-1],flush=True)
                    continue
            if smoke:
                if rep==0:first=pool
                else:matched=compare(first,pool)
            meta=pool[1]
            results.append(dict(name=name,meta_sha256=sha(checked(files[1])),data_sha256=meta['data_sha256'],
                          top1_idx=meta['top1_idx'],calls=meta['calls'],seconds=meta['seconds'],resumed=resumed,
                          max_memory_allocated=meta['max_memory_allocated'],max_memory_reserved=meta['max_memory_reserved']))
            print(TAG,results[-1],flush=True)
    require(len(results)==(2 if smoke else [60,59][a.shard_idx]),'pool count')
    timing['overall_s']=time.perf_counter()-started
    if smoke:
        require(all(matched.values()) and len(matched)==7,'full replay')
    record=dict(audit,mode=a.mode,shard=a.shard_idx,plan=plan_sha,settings=dict(dtype='fp32',tf32=False,
              sdpa='math',deterministic=True,templates=0,tfg=False,msa_rows=1,warmup=0),timing=timing,
              status='PARTIAL' if any('slots_failed' in x for x in results) else 'PASS',array_equal=matched,results=results)
    filename='smoke.json' if smoke else 'shard_'+str(a.shard_idx)+'.json'
    if not os.path.lexists(out/filename):commit(out/filename,encode(record))
    else:
        prior=wire.parse(checked(out/filename))
        require(prior['plan']==plan_sha and [v['meta_sha256'] for v in prior['results']]==
                [v['meta_sha256'] for v in results],'completed shard mismatch')
    print(TAG,filename,record['status'],matched,timing,flush=True)

def main():
    p=argparse.ArgumentParser(description=TAG,allow_abbrev=False)
    p.add_argument('--mode',choices=['check','audit','smoke','formal'],required=True)
    for k in ('schedule','inputs_dir','out_dir'):p.add_argument('--'+k,type=Path)
    p.add_argument('--device',choices=['cuda:0','cuda:1'],default='cuda:0')
    p.add_argument('--shard_idx',type=int,default=0)
    p.add_argument('--num_shards',type=int,default=2)
    a=p.parse_args()
    if a.mode=='audit':
        audit_inputs(a)
        return
    if a.mode=='check':
        cpu_check()
        return
    require(a.mode=='smoke' or a.out_dir is not None,'formal output directory')
    run(a)
if __name__=='__main__':main()
