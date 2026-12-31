"""Check all retained internal evaluation inputs without generating predictions."""
from contract import *
from train_stage15c_confidence_c1 import feeding
def main():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU')
    import engine as e,scoring as sc
    import torch
    x=plan()
    slots=x['panel']
    records=[]
    with feeding(slots,1,512) as fetch:
        for s in slots:
            inputs,gt,r,topo=e.unpack(fetch(s),s,torch.device('cpu'))
            check(topo is not None and not r['is_cropped'],'complete context')
            check(topo['anchors']['n_tokens']==r['L'],'token mapping')
            g=gt['mask'].bool();f=inputs['ifd']
            check(bool(torch.isfinite(gt['x'][g]).all()),'labels')
            n=int((f['is_rna'].bool()&g).sum())
            check(n>1,'no resolved RNA')
            check(not torch.cuda.is_initialized(),'CUDA')
            r.pop('cpu_seconds',None)
            r.update(n_rna_atoms_resolved=n,component=s['comp_id'],input_detailed_sha=e.statehash(inputs),
                     topology_sha=e.statehash(topo),n_prot_anchors=len(topo['anchors']['prot_tok_indices']),
                     n_rna_anchors=len(topo['anchors']['rna_tok_indices']))
            print(r['pdb'],r['domain'],r['L'],n,flush=True)
            records.append(r)
    check(len(records)==len({t['component']for t in records})==24,'panel')
    emit(Z/'cpu_panel.json',dict(tape=signature(x),records=records))
if __name__=='__main__':main()
