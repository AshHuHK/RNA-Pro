"""Numerical clock audit and in-memory tests of the paired parent loader. No model data."""
from plan import *
import ast,copy,io,types
def must_fail(fn):
    try:fn()
    except ValueError:return
    raise RuntimeError('bad input accepted')
def main():
    plan=json.loads((A/'data/steps.jsonl').read_bytes().splitlines()[0])
    x=plan['slots'][0]
    check(key({k:v for k,v in x.items() if k!='slot_sha256'})==x['slot_sha256'],'valid')
    diff=[]
    for k in ('draw','step','slot_seed_tag','pdb_id','slot_idx','rank_owner','local_mi','rfm_route','release_date','trunk_seed','diff_seed','crop512','crop640'):
        row=copy.deepcopy(x)
        val=row.pop('slot_sha256');row[k]=None
        check(key(row)!=val,k);diff.append(k)
    import torch
    check(not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    n=types.SimpleNamespace
    m=n(frozen_sha256='test-frozen')
    tensor=torch.zeros(2)
    m.trainable_state_dict=lambda:dict(test=tensor)
    m.load_trainable_state_dict=lambda sd:tensor.copy_(sd['test'])
    # Exercise the exact loader body, substituting a two-element model and an in-memory EMA archive.
    p=A/'train_stage15a_paired_500.py'
    code=p.read_bytes()
    node,=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='initialize_parent']
    scope=dict(globals(),torch=torch,dstate=n(state_sha256=lambda s:sha(s['test'].numpy().tobytes())))
    exec(compile(ast.Module([node],type_ignores=[]),str(p),'exec'),scope)
    cfg=dict(enable_tbm=False,prebuild_tbm_bridge=True,total_steps=3500,crop_size=512,full_max_tokens=512,use_rfm=True,use_rnet2=True,enable_rna_msa=True)
    mf={k:pins[t] for k,t in [('tape_sha256',F/'schedule.json'),('folds_sha256',F/'folds.jsonl'),('rna_msa_index_sha256',MSA),('rfm_v4_bindings_sha256',OOF),('rnet2_delta_sha256',DELTA/'manifest.json'),('rnet2_old_sha256',OLD/'rnet2_cache_manifest.json')]}
    parent=dict(step=3500,ema_only=True,frozen_sha256=m.frozen_sha256,contract=dict(config=cfg,manifest=mf,world_size=2,format='rnapro_v3.ddp.1',frozen_sha256=m.frozen_sha256),ema=dict(test=torch.ones(2)))
    def run(obj,wrong=False):
        b=io.BytesIO();torch.save(obj,b);digest=sha(b.getvalue())
        return scope['initialize_parent'](m,n(name='ema_eval.pt',parent=n(name='ckpt_step_3500'),read_bytes=b.getvalue),'0'*64 if wrong else digest)
    run(parent);check(torch.equal(tensor,torch.ones(2)),'test archive')
    bad=[]
    for k,v in [('step',2500),('ema_only',False),('frozen_sha256','wrong'),('contract.config.enable_tbm',True),('contract.config.full_max_tokens',640),
                ('contract.config.use_rfm',False),('contract.config.use_rnet2',False),('contract.config.enable_rna_msa',False),
                ('ema',{'other':torch.ones(2)}),('ema.test',torch.ones(3)),('ema.test',torch.ones(2,dtype=torch.float64)),('ema.test',torch.tensor([1.,float('nan')]))]+[('contract.manifest.'+z,'0'*64) for z in mf]:
        z=copy.deepcopy(parent);q=z
        for path in k.split('.')[:-1]:q=q[path]
        q[k.split('.')[-1]]=v
        must_fail(lambda:run(z));bad.append(k)
    must_fail(lambda:run(parent,True));bad.append('external_SHA')
    q=torch.nn.Parameter(torch.tensor([1.]));opt=torch.optim.AdamW([q],lr=5e-6)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lr);applied=[]
    for j in range(500):
        applied.append(opt.param_groups[0]['lr'])
        q.grad=torch.tensor([.1]);opt.step();sched.step()
    check(len(applied)==500 and applied[24]==5e-6 and abs(math.fsum(applied)-.001492)<1e-15 and abs(applied[0]-2e-7)<1e-17,'rates')
    report=dict(slot_binding_sensitivity=diff,parent_negative_cases=bad,n_parent_negative=len(bad),loader_code_sha=sha(code),
        initial=applied[0],final=applied[-1],lr_sum=math.fsum(applied),steps=len(applied),scope='Synthetic parent package, not verification of future EMA weights. CPU AdamW clock and metadata binding.')
    out=encoded(report)+b'\n'
    path=A/'logs/offline_loader.json'
    if path.exists():check(path.read_bytes()==out,'changed')
    else:path.write_bytes(out)
    print(report)
if __name__=='__main__':main()
