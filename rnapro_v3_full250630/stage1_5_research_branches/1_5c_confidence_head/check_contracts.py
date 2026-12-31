"""No GPU or fitted parent. Exercise metadata loaders, mandatory negatives and archived run lineage."""
from contract import *
import copy,types
def run():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU')
    import engine as e, bridge, make_worker, recovery
    import torch
    check((Z/'cpu_worker.py').read_text()==make_worker.source(),'worker provenance')
    for file in sorted(Z.glob('*.py')):compile(file.read_text(),str(file),'exec')
    pl=plan()
    check(signature(pl)=='e324ab7da3ea43ed76fb9fc616673a10c54e0258b85f56f5abc875d1c344bcc9','schedule')
    check(pl==json.loads((Z/'schedule_c1.json').read_bytes()),'schedule serialization')
    src={str(k):v for k,v in PINS.items()}
    mf=dict(tape_sha256=src[str(F/'schedule.json')],folds_sha256=src[str(F/'folds.jsonl')],rna_msa_index_sha256=src[str(RNA)],
            rfm_v4_bindings_sha256=src[str(OOF)],rnet2_delta_sha256=src[str(DELTA/'manifest.json')],
            rnet2_old_sha256=src[str(RNET/'rnet2_cache_manifest.json')],tbm_build_id='DORMANT')
    cfg=dict(enable_tbm=False,prebuild_tbm_bridge=True,crop_size=512,full_max_tokens=512,total_steps=3500,
        enable_rna_msa=True,use_rfm=True,use_rnet2=True)
    ver='rnapro_v3.ddp.1'
    c=dict(ema_only=True,version=ver,step=3500,frozen_sha256='dummy',contract=dict(config=cfg,world_size=2,format=ver,manifest=mf,frozen_sha256='dummy'))
    base=Path('ckpt_step_3500/ema_eval.pt')
    e.parent_contract(c,base,512,'dummy')
    rejected=[]
    def reject(label,f):
        try:f()
        except ValueError as exc:rejected.append([label,str(exc)])
        else:raise ValueError('did not reject '+label)
    for field,v in [('enable_tbm',True),('enable_rna_msa',False),('crop_size',640),('use_rnet2',False)]:
        bad=copy.deepcopy(c);bad['contract']['config'][field]=v
        reject(field,lambda:e.parent_contract(bad,base,512,'dummy'))
    bad=copy.deepcopy(c);bad['contract']['manifest']['rfm_v4_bindings_sha256']='0'*64
    reject('OOF change',lambda:e.parent_contract(bad,base,512,'dummy'))
    c.update(step=500)
    cfg.update(crop_size=640,full_max_tokens=640,steps=500,mode='paired',NON_PRODUCTION_DEBUG=False,ema=.99,onehop_size=512,
               origin='EMA3500',host=HOST_SHA,parent_ema_sha256='1'*64)
    mf.update(inputs=src,tape_sha256='6133ca376743c737c163ee1ba44c98bc2645f6c27dd7af60f107e7fc669db4d0')
    base=Path('checkpoint_0500/ema_eval.pt')
    e.parent_contract(c,base,640,'dummy')
    cfg['NON_PRODUCTION_DEBUG']=True
    reject('unaccepted 640 probe',lambda:e.parent_contract(c,base,640,'dummy'))
    reject('missing bridge parent',lambda:bridge.validate(types.SimpleNamespace(bridge_ema='placeholder',bridge_sha='f'*64,accepted_bridge=True,parent_ema=None)))
    from verify_run import checked
    old=Z/'cpu_v1/cpu_bank'
    assert_control=(checked(old),checked(old/'replay'))
    m=json.loads((old/'bank.json').read_bytes())
    for name,pin in m['sources'].items():check(sha(old.parent/'source'/name)==pin,'initial source pin')
    r=json.loads((old/'replay/per_target.json').read_bytes())
    check(len(r)==3 and all(z['native_replay_exact'] and z['arms']['C']==z['arms']['F'] and z['arms']['CP']==z['arms']['FP']for z in r),'old replay')
    compare=sha(old/'replay/comparison.json')
    check(compare=='8bbc585fb03080906cb5d12075ea512c2d929b39b42a1ddbbc7061a681cea1ac','old proof')
    model=json.loads((Z/'cpu_model.json').read_text())
    for folder in ('cpu_v1','cpu_v2'):
        z=json.loads((Z/folder/'cpu_model.json').read_text())
        for k in ['model','objective','rollout','grad_norm','gradient_tensors','gradient_elements','no_gradient']:
            check(z[k]==model[k],'native CPU backward control changed '+k)
    check(not torch.cuda.is_initialized(),'CUDA')
    emit(Z/'cpu_contracts.json',dict(scope='synthetic parent metadata without weights, signed source check and real CPU replay archive',
        negative=rejected,n_accepted_metadata=2,initial_seals=assert_control,initial_comparison=compare,
        same_backward_all_revisions=True,source=recovery.runtime_sources(),schedule=signature(pl)))
    print('contract checks PASS',len(rejected))
if __name__=='__main__':run()
