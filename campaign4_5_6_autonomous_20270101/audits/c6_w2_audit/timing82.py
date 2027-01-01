"""Diagnostic timings. Fixed first v2 seed for every case, one pinned CPU per matched triplet or quartet."""
from base82 import *
import subprocess
TD=D/'paired_cpu';threads=3
def child(w):
    cpuid=60+w;os.sched_setaffinity(0,{cpuid})
    assert os.sched_getaffinity(0)=={cpuid}
    import dispatch as hp
    hp.PKG=NEW;hp.setup()
    ks=['m'+str(i)+'1' for i in range(1,10)]+['n0'+str(i)+'1' for i in range(1,7)]
    pool=ks[w::threads]
    while pool:
        stop();k=next((k for k in pool if ready(k)),None)
        if k is None:time.sleep(4);continue
        f=pinned(k);buf=f.read_bytes();out=TD/k;out.mkdir(parents=True,exist_ok=True)
        modes=['v4_allh','v42_allh']+(['v42_rnp'] if k[0]=='n' else [])+['openmm']
        if int(k[-2])%2==0:modes=modes[::-1]
        for mode in modes:
            stop();o=out/mode;o.mkdir(exist_ok=True)
            dst_cif=o/'final.cif';rc=o/'receipt.json'
            if (o/'entry.json').exists():continue
            if mode=='openmm':
                with (o/'stdout.log').open('xb') as log:
                    t=time.perf_counter()
                    status=subprocess.run(['bash',str(D/'method/openmm_cpu.sh'),str(f),str(dst_cif),str(rc)],cwd=D,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OPENMM_RUNTIME=str(D/'runtime/mm'))).returncode
                    wall=time.perf_counter()-t
                r=load(rc);assert r['method_sha']==sha(D/'method/minimize.py') and r['input_sha']==sha(f)
                body=r['elapsed_s']-r['startup_s']
                if r['status']=='success':check(dst_cif,r['output_sha'])
            else:
                t=time.perf_counter()
                y,r=hp.polish_bytes(buf,mode=mode,device='cpu',ccd_path=INPUT/'graphs.json',pb='on',probe='off')
                body=time.perf_counter()-t;wall=None
                save(dst_cif,y);save(rc,hp.encode_json(r))
                assert r['mode']==mode and not r.get('error')
            entry=dict(cpu=cpuid,mode=mode,key=k,status=r['status'],wall=wall,body=body,input=sha(f),output=sha(dst_cif) if dst_cif.exists() else None,receipt=sha(rc))
            put(o/'entry.json',entry);print(stamp(),k,mode,round(body,3),flush=True)
        pool.remove(k)
if __name__=='__main__':
    verify(NEW,'e6508bea1a5e8a1851d4823047e2492902db94902848e281062afbeb2d49564e');verify(D/'method')
    with ProcessPoolExecutor(threads) as flat:list(flat.map(child,range(threads)))
    rows=[load(p) for p in sorted(TD.glob('*/*/entry.json'))]
    assert len(rows)==9*3+6*4
    tab(TD/'times.tsv',rows);lock(TD)
