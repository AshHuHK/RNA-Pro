"""Prepare immutable, signed training diagnostics for like-for-like evaluation."""
from features import *

def offline():
    setup();g=Boundary();g.metadata()
    import torch
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized(),'CPU preparation only')
    if (E/'diagnostics.json').is_file():g.expected=strict((E/'diagnostics.json').read_bytes())['feature_pins']
    f,rn,panel=make(g,True)
    info=[];times=[]
    for row in panel:
        data,rec,t=build(g,f,rn,row)
        info.append(rec);times.append(t)
        print(row['pdb_id'],t,rec['msa_rows'],rec['conditions']['s_valid'],rec['template']['valid_atom_count'],flush=True)
        del data
    need(not g.denied and not torch.cuda.is_initialized(),'guard failure')
    approved=dict(scope=SCOPE,panel=panel,records=info,feature_pins=g.extra,
                  input_pins={str(p):v for p,v in PINS.items()},template_date_source='PUBLIC_RELEASE_CACHE',
                  stage1_reference='freeze02_3500',training_overlap=True,never_use_as_held_out=True)
    (E/'diagnostics.json').write_bytes(encode(approved))
    print('approved',sha(encode(approved)),flush=True)
if __name__=='__main__':offline()

