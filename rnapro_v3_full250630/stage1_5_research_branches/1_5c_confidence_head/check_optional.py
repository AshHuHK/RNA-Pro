"""CPU validation of optional parent loaders and deterministic A35 binding. Never load a fitted parent."""
from contract import *
def main():
    import bridge, cpu_worker as worker
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    pl=plan()
    r=bridge.reader()
    for k in range(21):
        for tag in ['alpha','beta','gamma']:
            mode,picks=r.picks({'pool_k':k},tag,training=False)
            check(picks==list(range(min(k,4))) and mode==('prefix' if k else 'empty'),'top-4')
    worker.boot(640,True)
    import torch,engine as e
    pool=worker._STATE['templates'].data
    slots=pl['training']
    eligible=[x for x in slots if x['domain']!=AUX and pool.graph[x['pdb_id']]['positive'] and x['n_tokens']>640]
    chosen=[slots[20],slots[0]]+eligible[:2]
    data=[]
    for w in [640,512]:
        worker._STATE['cfg'].update(crop_size=w,full_max_tokens=w)
        for s in chosen:
            inputs,gt,receipt,t=e.unpack(worker.fetch_slot(s),s,torch.device('cpu'))
            b=receipt['tbm']
            check(receipt['L']<=w and b['tbm_attempted']==(s['domain']!=AUX),'binding')
            if s['domain']==AUX:check(receipt['L']==s['crop512'] and not b['tbm_has'],'aux')
            if b['tbm_has']:
                f=inputs['ifd']
                check(f['rna_tpl_aatype'].shape==(4,receipt['L']) and not f['rna_tpl_zero_geom'],'fixed top-4')
            receipt.pop('cpu_seconds')
            print(w,receipt['pdb'],receipt['L'],b,flush=True)
            data.append(dict(window=w,**receipt))
            del inputs,gt
    for w in [512,640]:
        check(any(i['window']==w and i['tbm']['tbm_has'] and i['L']==w for i in data),'actual positive test')
    check(not torch.cuda.is_initialized(),'CPU only')
    emit(Z/'optional_cpu.json',dict(top4_prefix_cases=63,records=data,source=bridge.PINS_B,signed_pool=bridge.POOL_SHA,
         scope='feature-only CPU checks. No 640 or bridge parent accepted. No trained weights loaded.'))
if __name__=='__main__':main()
