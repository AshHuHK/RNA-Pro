from base import *
import inspect,functools
from concurrent.futures import ThreadPoolExecutor
inputs=rd(V/'inputs.json')
guard(V/'feature_paths.json',inputs['feature_paths_sha']);guard(V/'queries.jsonl',inputs['queries_sha'])
qq=rows(V/'queries.jsonl')
feat=rd(V/'feature_paths.json')
def initialize():
    pins={p:h for p,h in ret.PIN.items() if p in {ret.BACKEND,ret.POOL/'ri_pooled.npz',ret.POOL/'unique_seqs.json',ret.M2/'affine.so',ret.M2/'reranker_refit/LOCKED.json',ret.M2/'reranker_refit/pairridge.json',ret.METRICS/'tbm_metrics.py',ret.METRICS/'tbm_geometry_ext.py',ret.TIME.parent/'rules257.py'}}
    assert len(pins)==9
    for p,h in pins.items():guard(p,h)
    code=inspect.getsource(ret.backend)
    code=code[:code.index(' feat=json.loads(')]+' feat=approved_features\n'+code[code.index(" g=ns['_G']"):]
    code=code.replace("obs=np.load(POOL/'observed.npy',mmap_mode='r',allow_pickle=False)","obs=approved_obs")
    context=dict(vars(ret),approved_obs=obs,approved_features=feat)
    exec(code,context)
    ns=context['backend']([])
    g=ns['_G']
    old={s:i for i,s in enumerate(g['useqs'])}
    mn,mx,has=[g[k] for k in ('ri_means','ri_maxes','ri_has')]
    m=np.zeros((len(seqs),1280),'f4');x=np.zeros_like(m);available=np.zeros(len(seqs),bool)
    missing=[]
    for j,s in enumerate(seqs):
        if s in old and has[old[s]]:
            i=old[s];m[j]=mn[i];x[j]=mx[i];available[j]=True;continue
        missing.append(j)
        for fp in feat[sha(s)]:
            with np.load(fp,allow_pickle=False) as npz:
                if 'emb' not in npz:continue
                emb=npz['emb'].astype('f4')
            if emb.shape!=(len(s),1280) or not np.isfinite(emb).all():continue
            for out,v in [(m,emb.mean(0)),(x,emb.max(0))]:out[j]=(v/max(float(np.linalg.norm(v)),1e-10)).astype('f2')
            available[j]=True;break
    assert available.all()
    g.update(reg=lib,obs=obs,useqs=seqs,feat_idx=feat,ri_means=m,ri_maxes=x,ri_has=available,pool_sha=dg(T/'library.json'))
    for name,field in dict(pool_pdbs='pdb',pool_dates='release_date',pool_revs='last_local_revision',pool_lens='length',pool_uids='seq_uid',pool_shas='seq_sha256',pool_snap_shas='snapshot_sha256').items():
        g[name]=np.array([r[field] for r in lib])
    print('preload',len(qq),len(feat),'pool additions',len(missing),flush=True)
    load=ns['_load_emb_unit']
    def pull(pair):
        h,n=pair
        v=load(h,n)
        assert v is not None and np.isfinite(v).all(),pair
        v.flags.writeable=False
        return pair,v
    with ThreadPoolExecutor(6) as pool:
        store=dict(pool.map(pull,sorted({(q['sha'],q['L']) for q in qq})))
    ns['_load_emb_unit']=lambda h,n:store[h,n]
    print('loaded',len(store),flush=True)
    emit(V/'scorer.json',dict(inputs={str(p):h for p,h in pins.items()},preloaded=len(store),new_pooled=len(missing),old_pooled=len(seqs)-len(missing)))
    return ns
if __name__=='__main__':initialize()
