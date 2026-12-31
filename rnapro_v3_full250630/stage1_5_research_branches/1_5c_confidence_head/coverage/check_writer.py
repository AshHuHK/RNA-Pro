"""Inspect signed Stage 1 serialization and run its exact payload expression on dummy metadata only."""
from replay_coverage import *
import ast,types
def one(ns,key):
    out=[n for n in ast.walk(ns) if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id==key]
    check(len(out)==1,'ambiguous '+key)
    return out[0].value
def run():
    check(not torch.cuda.is_initialized() and not os.environ.get('CUDA_VISIBLE_DEVICES') and Path.cwd()==O,'CPU')
    p=H/'shared_code/ddp_resume_state.py'
    tr=P/'train_rnapro_v3_full250630_ddp.py'
    for path,v in SOURCE_HASH.items():check(sha(path)==v,str(path))
    check(sha(Z/'engine.py')==pinned(Z,INIT)['engine.py'],'reader')
    wr=ast.parse(p.read_text())
    src=ast.parse(tr.read_text())
    payload=one(wr,'ema_payload')
    config_node=one(src,'config_contract')
    manifest_node=one(src,'manifest_contract')
    fields={kw.arg:ast.unparse(kw.value)for kw in payload.keywords}
    check(fields['ema']=="sh['ema']" and fields['contract']=="ident['contract']",'writer')
    raw=ast.parse((Z/'engine.py').read_text())
    v,=[d for d in raw.body if isinstance(d,ast.FunctionDef) and d.name=='parent_contract']
    ns=globals().copy()
    exec(compile(ast.Module([v],type_ignores=[]),str(Z/'engine.py'),'exec'),ns)
    scope=dict(_VERSION=ast.literal_eval(one(wr,'_VERSION')),step=3500,world=2,
        model=types.SimpleNamespace(frozen_sha256='test_frozen'),
        config=dict(enable_tbm=False,prebuild_tbm_bridge=True,crop_size=512,full_max_tokens=512,total_steps=3500,
            enable_rna_msa=True,use_rfm=True,use_rnet2=True),
        manifest=dict(tape_sha256=PINS[F/'schedule.json'],folds_sha256=PINS[F/'folds.jsonl'],rna_msa_index_sha256=PINS[RNA],
            rfm_v4_bindings_sha256=PINS[OOF],rnet2_delta_sha256=PINS[DELTA/'manifest.json'],
            rnet2_old_sha256=PINS[RNET/'rnet2_cache_manifest.json'],tbm_build_id='DORMANT'),
        _json_object=lambda obj,key:json.loads(json.dumps(obj)),sh={'ema':{'dummy':torch.tensor([1.])}})
    for name,node in [('config',config_node),('manifest',manifest_node)]:
        check(set(scope[name]).issubset(ast.literal_eval(k)for k in node.keys),name+' fields')
    func,=[x for x in wr.body if isinstance(x,ast.FunctionDef) and x.name=='save_full_ddp_checkpoint']
    ct=one(func,'contract')
    scope['ident']=dict(contract=eval(compile(ast.Expression(ct),str(p),'eval'),scope))
    ck=eval(compile(ast.Expression(payload),str(p),'eval'),scope)
    path=H/'dummy/ckpt_step_3500/ema_eval.pt'
    ns['parent_contract'](ck,path,512,'test_frozen')
    emit(O/'writer_contract.json',dict(scope='AST and synthetic metadata only. Raw Stage 1 weights not opened.',
        version=ck['version'],raw_ema_expression=fields,
        writer=str(p),writer_sha256=sha(p),writer_lines=[payload.lineno,payload.end_lineno],
        config_trainer=str(tr),config_sha256=sha(tr),config_lines=[config_node.lineno,config_node.end_lineno],
        manifest_lines=[manifest_node.lineno,manifest_node.end_lineno],reader=str(Z/'engine.py'),
        reader_sha256=sha(Z/'engine.py'),reader_lines=[v.lineno,v.end_lineno],passed=True,
        notes='Weight SHA, key set, inactive TBM, shape, dtype and loaded-state digest remain file-time checks.'))
    print('PASS',fields)
if __name__=='__main__':run()
