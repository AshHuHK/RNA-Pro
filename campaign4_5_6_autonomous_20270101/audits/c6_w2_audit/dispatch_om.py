"""Blind concurrent CPU workers. A single thread per job. No reference paths."""
from base82 import *
import subprocess,traceback
from concurrent.futures import ThreadPoolExecutor
def guard(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if any(p.is_relative_to(x) for x in [D/'runtime',INPUT,PRED,C/'runtime/pb',D/'method',PKG]):return
    if p in [D/'dispatch.py',D/'dispatch_om.py',D/'base82.py']:return
    if p.is_relative_to(T) or p.suffix.lower() in ('.cif','.pdb','.mmcif','.parquet','.pt','.npz'):raise PermissionError(p)
def omm(k):
    stop();o=dst(k,'openmm');rec=o/'receipt.json';out=o/'final.cif';p=pinned(k);o.mkdir(exist_ok=True,parents=True)
    if not (o/'entry.json').exists():
        assert not rec.exists() and not out.exists()
        t=time.perf_counter()
        with (o/'worker.log').open('xb') as f:
            child=subprocess.run(['bash',str(D/'method/openmm_cpu.sh'),str(p),str(out),str(rec)],
                cwd=D,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OPENMM_RUNTIME=str(D/'runtime/mm')))
        wall=time.perf_counter()-t
        if not rec.exists():put(rec,dict(status='crash',stage='no_receipt',exitcode=child.returncode,input_sha=sha(p),elapsed_s=wall,method_sha=sha(D/'method/minimize.py')))
        r=load(rec);assert r['method_sha']==sha(D/'method/minimize.py') and r['input_sha']==sha(p)
        ok=r['status']=='success'
        if ok:
            assert child.returncode==0 and r['platform']=='CPU' and r['context_properties']=={'Threads':'1','DeterministicForces':'true'}
            check(out,r['output_sha']);assert math.isfinite(r['energy_after_kj_mol']-r['energy_before_kj_mol'])
        else:assert not out.exists()
        put(o/'entry.json',dict(key=k,mode='openmm',input=sha(p),output=sha(out) if ok else None,receipt=sha(rec),ok=ok,status=r['status'],stage=r['stage'],wall=wall,
            body=r['elapsed_s']-r.get('startup_s',0),solver=r.get('minimize_s'),returncode=child.returncode))
    v=load(o/'entry.json');assert v['input']==sha(p);return v
def setup():
    global polish_bytes,encode_json
    sys.path[:0]=[str(PKG),str(C/'runtime/pb')]
    from hpolish_rna.polish import polish_bytes,encode_json
    import torch,posebusters,hpolish_rna
    assert Path(hpolish_rna.__file__).resolve()==PKG/'hpolish_rna/__init__.py'
    assert posebusters.__version__=='0.7.1'
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def polish(k):
    stop();o=dst(k,mode);o.mkdir(exist_ok=True,parents=True)
    p=pinned(k);rec=o/'receipt.json';out=o/'final.cif'
    if not (o/'entry.json').exists():
        buf=p.read_bytes();t=time.perf_counter()
        y,r=polish_bytes(buf,mode=mode,device='cpu',ccd_path=INPUT/'graphs.json',pb='on',probe='off')
        elapsed=time.perf_counter()-t
        assert r['input_sha256']==sha(p) and r['output_sha256']==hashlib.sha256(y).hexdigest()
        if r['status']!='accepted':assert y==buf
        save(out,y);save(rec,encode_json(r))
        put(o/'entry.json',dict(key=k,mode=mode,input=sha(p),output=sha(out),receipt=sha(rec),ok=not bool(r.get('error')),status=r['status'],reasons=r['reasons'],error=r.get('error'),body=elapsed,wall=None,pkg=pkg_sha))
    v=load(o/'entry.json');assert v['input']==sha(p) and v['pkg']==pkg_sha
    return v
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('openmm','v4_allh','v42_allh','v42_rnp')
    PKG=HP if mode=='v4_allh' else NEW
    if mode=='openmm':
        PKG=D/'method';verify(PKG)
    elif mode=='v4_allh':
        pkg_sha='b4ee718a02dc7bb677c6bbb5479a36952b4ba9304fe321cb803ec83c7926d82e'
        verify(PKG,pkg_sha)
    else:
        pkg_sha=load(D/'v42_pins.json')['source']
        for f,h in load(D/'v42_pins.json')['files'].items():check(PKG/f,h)
    sys.addaudithook(guard)
    todo=[k for k in load(INPUT/'tasks.json') if (mode!='v42_rnp' or k.startswith('n')) and (mode!='openmm' or k.startswith(('n','m')))]
    expected={'openmm':63,'v4_allh':203,'v42_allh':203,'v42_rnp':36}
    assert len(todo)==expected[mode]
    entries=[];print(stamp(),mode,len(todo))
    worker=omm if mode=='openmm' else polish
    with (ThreadPoolExecutor(4) if mode=='openmm' else ProcessPoolExecutor(4,initializer=setup)) as pool:
        while todo:
            stop();avail=[k for k in todo if ready(k)]
            if not avail:time.sleep(4);continue
            for k,r in zip(avail,pool.map(worker,avail),strict=True):
                todo.remove(k);entries.append(r)
                if len(entries)%5==0 or not r['ok']:print(stamp(),mode,k,r['status'],len(entries))
    assert len(entries)==expected[mode]
    put(PRED/mode/'entries.json',entries);lock(PRED/mode);print(stamp(),mode,len(entries),'locked')
