"""Actual pinned CPU feature assembly. No GPU, optimizer or training."""
from contract import *
import io
def run():
    import faulthandler
    faulthandler.dump_traceback_later(60,repeat=True)
    import cpu_worker as w
    import make_worker
    check((Z/'cpu_worker.py').read_text()==make_worker.source(),'worker provenance')
    x=plan()
    check(x==json.loads((Z/'schedule_c1.json').read_bytes()),'schedule')
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    w.boot(512)
    import torch
    results=[]
    for sl in x['training'][:26]:
        b,templ,r,a,t,pid=w.fetch_slot(sl)
        sample=torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        g=sample['gt_atom_mask'].bool();ifd=sample['input_feature_dict']
        check(bool(g.any()) and bool(torch.isfinite(sample['gt_coords'][g]).all()),'experimental labels')
        check(not a['forbidden_rfm_reads'] and not a['verification_failures'],'OOF validation')
        v=sample['cond_2d']
        d=dict(pdb=sl['pdb_id'],domain=sl['domain'],slot=sl['slot_idx'],rank=sl['rank'],step=sl['step'],
               date=sl['release_date'],source_sha=sl['pkl_sha256'],crop=sample['crop_method'],n_tokens=sample['cropped_n_tokens'],
               resolved=int(g.sum()),atoms=len(g),templates=sum(x['n_selected']for x in templ),msa=len(ifd['msa']),
               rna_nonq=sample['rna_nonq_depth'],rfm=v['prior_source'],rfm_used=v['rfm_used'],rnet=a['rnet2_stats'],audit_ok=True)
        results.append(d)
        print(sl['slot_idx'],d['pdb'],d['n_tokens'],d['rfm'],d['templates'],flush=True)
        del sample,b,r
    check(not torch.cuda.is_initialized(),'CUDA touched')
    emit(Z/'cpu_inputs.json',dict(schedule=signature(x),worker=sha(Z/'cpu_worker.py'),n=len(results),records=results))
if __name__=='__main__':run()
