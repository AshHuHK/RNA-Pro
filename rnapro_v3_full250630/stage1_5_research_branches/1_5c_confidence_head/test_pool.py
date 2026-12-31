"""CPU check of the same spawn and worker mechanism as the real dual-rank launch."""
from contract import *
from train_stage15c_confidence_c1 import feeding
def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    x=plan()
    slots=[x['training'][20],x['panel'][5],x['panel'][11]]
    import engine as e
    dev=e.torch.device('cpu')
    import scoring
    rows=[]
    with feeding(slots,2,512) as fetch:
        for s in slots:
            inputs,gt,r,t=e.unpack(fetch(s),s,dev)
            print(s['pdb_id'],len(inputs['ifd']),r['L'],flush=True)
            if t is not None:
                r['atoms']=int(t['anchors']['n_atoms'])
                r['topo_sha']=e.statehash(t)
                r['inputs_sha']=e.statehash(inputs)
                r['n_prot']=len(t['anchors']['prot_tok_indices'])
                r['n_rna']=len(t['anchors']['rna_tok_indices'])
            r.pop('cpu_seconds',None)
            rows.append(r)
    emit(Z/'pool.json',rows)
if __name__=='__main__':run()
