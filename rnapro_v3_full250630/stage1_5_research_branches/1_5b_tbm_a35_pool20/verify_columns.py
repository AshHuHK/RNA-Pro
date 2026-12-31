"""Read all compact files, reconstruct 111 columns per slot, compare every old prefix pair."""
from common15b import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import multiprocessing as mp
import time

cpu_only()
bridge = load_v2()
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def full_chain(a, aid):
    n,L = a['template_index'].shape
    keep = a['atom_mask'][:,:,2] & (a['align_conf']>0)
    x = dict(aatype=np.asarray(bridge.LOCAL6)[a['template_aatype']],anchor=a['coords'][:,:,2],origin=a['frame_origin'],
             axes=a['frame_axes'],anchor_mask=keep,frame_mask=a['frame_mask'],align_conf=a['align_conf'],
             seq_id=np.broadcast_to(a['seq_id'][:,None],(n,L)),coverage=np.broadcast_to(a['coverage'][:,None],(n,L)),
             chain_slot=np.where(keep,0,-1))
    d = {'rna_tpl_'+k:torch.from_numpy(np.array(v,copy=True)) for k,v in x.items()}
    d.update(asym_id=torch.full((L,),aid,dtype=torch.long),rna_tpl_token_mask=torch.ones(L,dtype=torch.bool))
    return d,dict(cols=torch.arange(L),chain=0,aid=aid)

@torch.inference_mode()
def verify(k):
    m = index[k]
    o = old[k]
    q = bykey[k]
    require(m['K']==q['pool_k']==len(q['ordered']) and o['K']==min(4,m['K']),k)
    a = payload(POOL,m)
    b = payload(OLD/'accepted',o)
    require(len(a)==17 and a.keys()==b.keys() and all(np.array_equal(a[f][:4],b[f]) for f in a),k)
    d,block = full_chain(a,m['aid'])
    prior,oldblock = full_chain(b,o['aid'])
    counts = Counter(chains=1)
    for j,info in enumerate(q['ordered']):
        require(sha(a['template_index'][j].astype('<i4').tobytes())==info[4],k)
        feat,support,c,valid = bridge.features111_v2(d,j,block)
        require(feat.shape==(m['L'],m['L'],111) and feat.dtype==torch.float32 and torch.isfinite(feat).all(),(k,j))
        require(torch.equal(valid,d['rna_tpl_anchor_mask'][j]) and torch.equal(support,valid[:,None]&valid[None,:]),k)
        require(torch.equal(feat[...,39],support.float()) and not torch.count_nonzero(feat[~support]),k)
        require(torch.equal(feat[...,109],support.float()*float(a['seq_id'][j])) and
                torch.equal(feat[...,110],support.float()*float(a['coverage'][j])),k)
        xyz=c[valid].double()
        counts['qualified_full_length']+=int(len(xyz)>=3 and torch.linalg.matrix_rank(xyz-xyz.mean(0),tol=1e-8)>=2)
        if j<4:
            ref = bridge.features111_v2(prior,j,oldblock)
            require(all(torch.equal(t,u) for t,u in zip((feat,support,c,valid),ref,strict=True)),(k,j,'prefix'))
            counts['prefix']+=1
            counts['prefix_pairs']+=m['L']**2
            del ref
        else:
            counts['tail']+=1
        counts['pairs']+=m['L']**2
        counts['valid_pairs']+=int(support.sum())
        del feat
    return dict(key=k,**counts)

if __name__=='__main__':
    start=time.monotonic()
    check(POOL/'SHA256SUMS','b05ac03560c3e160a7913793e08f65f8aadf450866c6db38617b7a5dc6e74926')
    bykey={m['key']:m for m in rows(check(POOL/'metadata.jsonl','d9fbb07ab76f9a466796393664fc5d3e3a3f095bcd95d83bc7a210f3e0e1240a'))}
    old=read(check(OLD/'accepted/index.json','f83f95397acf801ddd5ca2ad8e862510066ab2c7d10850a98fc0e1c9720831ff'))
    index=read(POOL/'index.json')
    require(old.keys()==index.keys()==bykey.keys(),'complete query coverage')
    keys=sorted([k for k,m in index.items() if m['K']],key=lambda k:-index[k]['K']*index[k]['L']**2)
    require(len(keys)==2520 and all(m['relpath'] is m['payload_sha256'] is None and not bykey[k]['pool_k'] for k,m in index.items() if not m['K']),'K=0')
    totals=Counter()
    records=[]
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        for i,record in enumerate(pool.map(verify,keys,chunksize=1),1):
            records.append(record)
            totals.update({k:v for k,v in record.items() if k!='key'})
            if i==1 or i%200==0: print(i,round(time.monotonic()-start,2))
    require(totals['prefix']==7873 and totals['tail']==16808,'column coverage')
    dump(HERE/'verification/columns.jsonl',records)
    report=dict(status='PASS',**totals,empty=7052,scope='all full-length slots, original FP32 features111_v2, no training',
                width=111,code=digest(Path(__file__)),pool=digest(POOL/'SHA256SUMS'),operator=digest(V2/'v2_bridge.py'))
    emit(HERE/'verification/columns.json',report)
    print(report)
