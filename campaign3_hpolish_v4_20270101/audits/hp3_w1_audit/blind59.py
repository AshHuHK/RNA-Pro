"""Predict from anonymous CIFs only. No reference coordinates, scores, ranks, or target names are loaded here."""
from c3 import *
from source59 import metadata
INPUT=D/'inputs';OUT=D/'pred'
PB=B46/'runtime/pb'
TOOLS=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/v2_overnight/mc3d_phase0_data/validation_tools')
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    q=Path(os.path.abspath(os.fsdecode(args[0])))
    if q.is_relative_to(INPUT) or q.is_relative_to(OUT) or q.is_relative_to(D/'runtime') or q.is_relative_to(PB) or q.is_relative_to(M):return
    if q.is_relative_to(T) or q.suffix.lower() in ('.cif','.mmcif','.pdb','.ent','.parquet','.npz','.npy') and q.is_relative_to(BASE/'project'):
        raise PermissionError(q)
def setup():
    global polish_bytes,encode_json
    sys.path[:0]=[str(PK),str(PB)]
    sys.addaudithook(guard)
    from hpolish_rna.polish import polish_bytes,encode_json
    import torch,posebusters
    torch.set_num_threads(1);assert posebusters.__version__=='0.7.1'
def call(job):
    slug,mode,repeat=job;stop()
    buf=(INPUT/(slug+'.cif')).read_bytes()
    out,res=polish_bytes(buf,mode=mode,device='cpu',ccd_path=INPUT/'graphs.json',pb='on',probe='off')
    assert res['input_sha256']==hashb(buf) and res['output_sha256']==hashb(out)
    assert res['status'] in ('accepted','rollback','unchanged')
    if res['status']!='accepted':assert out==buf
    before,b=metadata(buf);after,z=metadata(out)
    assert before==after
    if 'entities' in res:
        assert len(b)==res['entities']['total']
    if res['status']=='accepted':
        assert res['after']['safe'] and not res['after']['narrow'] and not res['reasons']
    root=OUT/mode;pieces=[(root/(slug+'.cif'),out),(root/(slug+'.json'),encode_json(res))]
    for f,v in pieces:
        if repeat or f.exists():assert f.read_bytes()==v,(f,repeat)
        else:
            with f.open('xb') as h:h.write(v)
    return dict(slug=slug,mode=mode,status=res['status'],reasons=res['reasons'],error=res.get('error'),same=out==buf,meta=before,
                max_move=float(np.linalg.norm((b-z).astype(float),axis=1).max()),output=hashb(out),receipt=hashb(pieces[-1][1]))
def main(phase):
    assert phase in ('first','repeat')
    locked=load(D/'locked.json');verify(PK,locked['package']['sha']);verify(D,name='protocol.sha256')
    rows=read(INPUT/'batch.tsv');assert len(rows)==134
    order=[(r['id'],mode,phase=='repeat') for r in rows for mode in ('v31','v4_allh')]
    for m in ['v31','v4_allh']:(OUT/m).mkdir(parents=True,exist_ok=True)
    print(phase,stamp(),flush=True);all_results=[]
    with ProcessPoolExecutor(max_workers=6,initializer=setup) as pool:
        for k,r in enumerate(pool.map(call,order),1):
            all_results.append(r)
            if k%20==0 or r['error']:print(k,stamp(),r['error'],flush=True)
    if phase=='first':put(D/'blinded.json',all_results);table(D/'blinded.tsv',all_results)
    else:
        assert all_results==load(D/'blinded.json')
        put(D/'repeat.json',dict(time=stamp(),exact=len(all_results),sha=sha(D/'blinded.json')))
    print(collections.Counter((r['mode'],r['status']) for r in all_results),sum(r['error'] is not None for r in all_results),stamp())
if __name__=='__main__':main(sys.argv[1])
