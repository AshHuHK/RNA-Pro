"""Precompute exactly the first 24 real input slots. No model outputs or labels used for selection."""
import ctypes
import os
# Per-process only. Avoid transparent huge-page compaction on the shared CPU workers.
ctypes.CDLL(None).prctl(41,1,0,0,0)
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
import cpu15b as cpu
from cpu15b import *

CACHE=HERE/'inputs24'

def store_input(slot):
    sample,cond,info=sample_cpu(slot)
    require(sample['input_feature_dict']['rna_tpl_has']==slot['active'],'activation mismatch')
    buf=io.BytesIO()
    cpu.torch.save((sample,cond,info),buf)
    name=f"slot{slot['slot_idx']:02d}.pt"
    data=buf.getvalue()
    write(CACHE/name,data)
    result=dict(info,filename=name,byte_sha=sha(data),byte_count=len(data))
    emit(CACHE/(name+'.json'),result)
    print(slot['slot_idx'],slot['pdb_id'],round(info['seconds'],3),len(data))
    return result

def main():
    cpu_only()
    require(not (CACHE/'SHA256SUMS').exists(),'cache already signed')
    if (TAPE/'SHA256SUMS').is_file():
        slots=list(rows(TAPE/'slots.jsonl'))[:24]
    else:
        import schedule15b as sch
        sch.pool=Pool()
        sch.tr=runtime()
        sch.old_crop={c['i']:c for c in rows(check(ORD/'h2crop363.jsonl',CROPS_PIN))}
        sch.by_pdb=defaultdict(list)
        for d in frozen_draws(sch.pool)[:24]:
            sch.by_pdb[d['p']].append(d)
        slots=sorted([s for p in sch.by_pdb for s in sch.one(p)],key=lambda x:x['slot_idx'])
    require(len(slots)==24,'slots')
    with ProcessPoolExecutor(2,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
        futures=[pool.submit(store_input,s) for s in slots]
        try:
            info=sorted([f.result() for f in as_completed(futures)],key=lambda x:x['slot'])
        except Exception:
            for f in futures:
                f.cancel()
            raise
    dump(CACHE/'receipts.jsonl',info)
    emit(CACHE/'provenance.json',dict(pool=POOL_SHA,reader=digest(HERE/'reader15b.py'),worker=digest(HERE/'cpu15b.py'),
        code=digest(Path(__file__)),dates=DATES_SHA,msa=MSA_SHA,oof=OOF_SHA,folds=FOLDS_SHA,slot_digests=[s['slot_sha256'] for s in slots]))
    print('24 cached real slots',seal(CACHE))

if __name__=='__main__':
    main()
