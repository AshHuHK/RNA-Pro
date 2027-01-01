"""Read raw predictions only. Rank on unrounded confidence before any scoring."""
from common import *
assert len(sys.argv)==2 and sys.argv[1] in ('F','A')
mode=sys.argv[1];base=F if mode=='F' else D
jobs=MON if mode=='F' else ALL
def audit(ev,args):
    if ev!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.pdb','.mmcif','.parquet','.pt'):raise PermissionError(p)
    if p.suffix.lower()=='.cif' and not (p.is_relative_to(F/'results') or p.is_relative_to(F/'v4')):raise PermissionError(p)
    if not p.is_relative_to(T):return
    if any(p.is_relative_to(g) for g in [P/'pkg_hpolish_rna',C/'runtime/pb',D/'runtime',base/'v4',A/'raw' if mode=='A' else F/'results']):return
    if p in [P/'w0_integration.py',base/'native.json',D/'independent_v4.py',D/'common.py']:return
    raise PermissionError(p)
sys.addaudithook(audit)
verify(P/'pkg_hpolish_rna','b4ee718a02dc7bb677c6bbb5479a36952b4ba9304fe321cb803ec83c7926d82e')
check(P/'w0_integration.py','d8030cfeeaca9927440886d342ad40b64455622552562d1cf90d5b70a6c97d61')
sys.path.insert(0,str(P))
from w0_integration import cif,polish_bytes,parse_cif,encode_json
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
def run(job):
    stop();a,k,s=job;p=src(*job);o=dest(*job);sig=verify(p)
    m=load(p/'meta.json');assert m['name']==k and m['seed']==s and m.get('arm',a)==a
    rank=load(check(p/'raw_conf.json',m['conf_sha']))['ranking_score'];assert math.isfinite(rank)
    x=arr(check(p/'raw.npz',m['raw_sha']))
    if not (o/'SHA256SUMS').exists():
        buf=(p/'raw.cif').read_bytes() if a=='F' else cif(x)
        r=parse_cif(buf)
        if a!='F':assert eq(r.xyz,x['xyz'][0])
        for column in ('atom_name','res_name','chain_id','element','token'):assert np.array_equal(getattr(r,column),x[column]),column
        b,receipt=polish_bytes(buf,mode='v4_allh',device='cpu',pb='on',probe='off')
        assert not receipt.get('error') and receipt['status'] in ['accepted','unchanged','rollback']
        if receipt['status']!='accepted':assert buf==b
        y=parse_cif(b);assert r.render(y.xyz)==b and np.isfinite(y.xyz).all()
        if a=='F':save(o/'polished.cif',b)
        save(o/'receipt.json',encode_json(receipt))
        import io
        fd=io.BytesIO();np.savez(fd,**{**x,'xyz':y.xyz[None].copy()});save(o/'with_rollback.npz',fd.getvalue())
        put(o/'identity.json',dict(job=job,sig=sig,source=m['raw_sha'],conf=m['conf_sha'],rank=rank,status=receipt['status'],raw_cif=receipt['input_sha256'],polished=receipt['output_sha256']))
        seal(o)
    own=verify(o);w=load(o/'identity.json')
    assert w['sig']==sig and w['job']==list(job) and w['rank']==rank
    return dict(arm=a,id=k,seed=s,score=rank,status=w['status'],manifest=own['sha'],rawhash=w['source'],rawfolder=sig['sha'],v4hash=sha(o/'with_rollback.npz'))
if __name__=='__main__':
    todo=list(jobs);done=[]
    with ProcessPoolExecutor(3) as ex:
        while todo:
            stop();ready=[j for j in todo if (src(*j)/'SHA256SUMS').exists()]
            if not ready:time.sleep(5);continue
            for j,v in zip(ready,ex.map(run,ready),strict=True):
                todo.remove(j);done.append(v);print(stamp(),*j,v['status'],len(done),flush=True)
    done.sort(key=lambda q:(q['arm'],q['id'],-q['score'],q['seed']))
    counts=collections.Counter()
    for r in done:
        key=(r['arm'],r['id']);counts[key]+=1;r['rank']=counts[key]
    assert set(counts.values())==({3} if mode=='F' else {5})
    put(base/'native.json',done);print('LOCK_NATIVE',sha(base/'native.json'))
