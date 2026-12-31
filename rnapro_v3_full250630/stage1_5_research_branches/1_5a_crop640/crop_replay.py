from plan import *
import sys,gzip,pickle,random,time
sys.path.insert(0,os.environ['PT'])
sys.path.append(str(P))
import train_rnapro_v3_full250630_ddp
import numpy as np,torch,multiprocessing
from t001_dataset import crop_bioassembly_v2
from flagship_dataset import crop_onehop_nonrna_v1
from concurrent.futures import ProcessPoolExecutor
def job(rows):
    s=rows[0];raw=Path(s['bioassembly_pkl']).read_bytes()
    check(sha(raw)==s['pkl_sha256'],s['pdb_id'])
    b=pickle.loads(gzip.decompress(raw))
    check(b['pdb_id'].lower()==s['pdb_id'],'pdb_id')
    out=[]
    for s in rows:
        check(s['pkl_sha256']==rows[0]['pkl_sha256'],'duplicate identity')
        tag=s['slot_seed_tag'];sd=int(sha((tag+'|cpu_crop').encode())[:8],16)
        one=s['stream']=='onehop'
        for size in ([512] if one else [512,640]):
            random.seed(sd);np.random.seed(sd);torch.manual_seed(sd)
            kw=dict(crop_size=size,full_max_tokens=size,crop_seed_tag=tag+'|crop')
            if one:r=crop_onehop_nonrna_v1(b,target_entities=s['target_entities'],**kw)
            else:r=crop_bioassembly_v2(b,domain=s['domain'],training=True,rnp_interface_safe_crop=True,**kw)
            n=len(r['token_array'])
            ix=np.asarray(r['selected_token_indices'] if r['is_cropped'] else np.arange(n),dtype='<i4')
            ref=s['crop'+str(size)]
            got=(sha(ix.tobytes()),n,len(r['atom_array']),r['crop_method'])
            check(got==tuple(ref[k] for k in ['ix','n','atoms','method']),(s['slot_idx'],got,ref))
            out.append([s['slot_idx'],size,*got])
    return out
if __name__=='__main__':
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','no GPU in replay')
    torch.set_num_threads(1);groups=defaultdict(list);start=time.monotonic()
    data=(A/'data/steps.jsonl').read_bytes()
    check(sha(data)=='6133ca376743c737c163ee1ba44c98bc2645f6c27dd7af60f107e7fc669db4d0','tape')
    for r in map(json.loads,data.splitlines()):
        if r['step']<=500:
            for s in r['slots']: groups[s['pdb_id']].append(s)
    out=[]
    with ProcessPoolExecutor(max_workers=10,mp_context=multiprocessing.get_context('fork')) as pool:
        for i,z in enumerate(pool.map(job,sorted(groups.values(),key=lambda x:-x[0]['n_tokens']*len(x)))):
            out.extend(z)
            if i%200==0:print(i,len(groups),len(out),time.monotonic()-start,flush=True)
    check(len(out)==8376,'coverage')
    emit('replay.jsonl',b''.join(encoded(row)+b'\n' for row in sorted(out)))
    print('PASS',len(out),len(groups))
