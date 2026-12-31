"""W14c debug authority. One operator-pinned map, separate from all run artifacts.
No production credentials or Step-0 fallback. Legacy fixtures are read-only tests.
"""
from pathlib import Path
import hashlib,json,os,sys
import stage2_s2fix369_core as core

H=core.HUB
J=H/'nodeC_wave1/c_w1_6_w14c_stage2_closure'
X=J/'src'
V=H/'node4090/w14b_stage2_s2fix369_2/gpu_smoke_out'
PAR=H/'phase0_full250630/stage1_2gpu_official_20261230/smoke3_2gpu/smoke_ckpt_step_0002'
A=J/'authority/NON_PRODUCTION_DEBUG_authority.json'
PRE='NON_PRODUCTION_DEBUG_'
W15=H/'node4090/w15_tier1_legal_rna_msa/tier1_legal_msa_manifest.json'
HOST='e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611'
HEAD='ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd'
ARM='RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL'
EMA='b8cb28b11e939b7f955c05608a574bcd85231ddabea956848e0be61dc1741aa7'
SUM='996a315616f6e260b9335b2586bd1893415c1ea4d89908626fa307a2cf68c59a'
FROZEN='8e48623f3afc6580080ae05fff4f776acb45f8cf991887288d7d44389067c32e'
CONTRACT='b666b4a61d692fb6793e39932e76cfd4ec75af400b0873da64c1213829a7f9d1'
ON='af305ab8a27c41e3021192e8672adcf2fdf065c0b32ca5ed57bd9c39bfbefb6a'
OFF='4c214f703380259a2561df4df29600e99cf668ded05b93007d4762a5335847f2'
OLDROOT='f3564de586e49d4ca2c63e72ff43185290b89be9010fb304d67c4fa127506785'
LEGACY=dict(schedule='2df58c894970eb5c5bb905379612cf112cb15c1d384ce1895597048c5a842233',
            steps='e742e3bc091c6d18c676ff97d30671b2864fd1b3e01282cfafa2d98c199a60aa',
            source='b4ef2b4f11ef2047ce79801c3cbe3e6d4b124c99ad34ca68ac6eb756f0e87a31')
ROSTER={'rfam':['RF00167'],'tfg':['T1_RMDB_CLASSIC_033_RNAPZ11_STD_0002_dms','T1_RMDB_CLASSIC_002_ADD71_STD_0001_dms','T1_RMDB_CLASSIC_039_TRNAPH_DMS_0001_dms','T1_RMDB_CLASSIC_032_NEIL1_DMS_0002_dms']}
SEEDS={'rfam':'W14B_GPU_SMOKE_RFAM_ACC','tfg':'W14_S2FIX369_TFG'}
FORMAT='rnapro_v3.ddp.1'
CHECKPOINT=dict(step=2,arm=ARM,host=HOST,head=HEAD,sums=SUM,ema_sha256=EMA,contract_sha256=CONTRACT,
                directory=str(PAR),frozen=FROZEN,format=FORMAT,bridge='DORMANT',seed=20261230)

def require(ok,label):
    if not ok:raise ValueError('W14c: '+str(label))
def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def verified(p,pin):
    p=Path(p)
    require(p.is_absolute() and p.resolve()==p and p.is_file(),'noncanonical pinned file')
    raw=p.read_bytes()
    require(sha(raw)==pin,'digest '+p.name)
    return raw
def legacy():
    # Reference expectations are taken from the unmodified, independently signed fixtures,
    # never from the supplied candidate or from its transport manifest.
    tab=core.parse_sha256sums_bytes(verified(V.parent/'SHA256SUMS',OLDROOT))
    expected={};files={}
    for src,dir_ in [('rfam','rfam_v3_accept_probe'),('tfg','tfg_v3_smoke_accept')]:
        path=V/dir_/(PRE+src+'_teacher_summary_shard0.json')
        row=core.strict_json_loads(verified(path,tab[str(path.relative_to(V.parent))]))
        sig=row['teacher_signature']
        require(row['NON_PRODUCTION_DEBUG'] is True and sig['step']==0 and sig['head']==HEAD,'legacy identity')
        expected[src]=dict(sig,files={k:v['sha256'] for k,v in sig['files'].items()})
        files[src]={k:v['path'] for k,v in sig['files'].items()}
    return dict(profile='legacy',expected_teacher_signature=expected,signature_files=files,
            authority_sha256=OLDROOT,expected_head_sha256=HEAD,msa_off_sha256=OFF,msa_on_sha256=ON,
            legacy_schedule=dict(LEGACY),roster={'rfam':['RF00167'],'tfg':['T1_XSI_KTA_PMC4755865']},seed_prefix=dict(SEEDS))
def add_args(ap):
    ap.add_argument('--authority_json',type=Path,required=True)
    ap.add_argument('--expected_authority_sha256',required=True)
def step2():
    from w14c_anchor import AUTHORITY_SHA256
    doc=core.strict_json_loads(verified(A,AUTHORITY_SHA256))
    require(doc['profile']=='step2' and doc['production_authorized'] is False and doc['NON_PRODUCTION_DEBUG'] is True,'scope')
    require(doc['parent']==CHECKPOINT and doc['roster']==ROSTER and doc['expected_head_sha256']==HEAD,'authority origin')
    require(doc['msa_on_sha256']==ON and doc['msa_off_sha256']==OFF and doc['legacy_schedule']==LEGACY,'approval provenance')
    for name,pin in doc['code'].items():
        require(Path(name).name==name,'file name')
        verified(X/name,pin)
    for source in ('rfam','tfg'):
        e=doc['expected_teacher_signature'][source]
        require(e['head']==HEAD and e['step']==2 and e['state_key']=='ema' and e['pins']['parent_ema_sha256']==EMA,'parent signature')
        require(set(doc['signature_files'][source])==set(e['files']),'file set')
        for k,h in e['files'].items():verified(doc['signature_files'][source][k],h)
    doc['authority_sha256']=AUTHORITY_SHA256
    return doc
def expected_teacher_signature(source,profile):
    return {'legacy':legacy,'step2':step2}[profile]()['expected_teacher_signature'][source]
def pool_plan(source,profile):
    auth={'legacy':legacy,'step2':step2}[profile]()
    return dict(num_shards=1,shards={'0':auth['roster'][source]},seed_prefix=auth['seed_prefix'][source],
                signature_files=auth['signature_files'][source])
def output_dir(p):
    p=Path(p)
    require(p.is_absolute() and p.resolve()==p and p.is_relative_to(J) and any(c.startswith(PRE) for c in p.relative_to(J).parts),'isolated debug destination')
def _verify_cli(args):
    from w14c_anchor import AUTHORITY_SHA256
    require(Path(args.authority_json)==A and args.expected_authority_sha256==AUTHORITY_SHA256,'external authority required')
    require(args.unsafe_debug_only==1 and args.allow_step0_debug==0 and args.enable_tbm==0,'no production, no step0, no TBM')
    require(args.expected_confidence_head_sha256==HEAD,'confidence head not approved')
    if hasattr(args,'out_dir'):output_dir(args.out_dir)
    return step2()
def _bind_parent(args,path):
    require(str(path)==str(PAR/'ema_eval.pt') and args.expected_parent_ema_sha256==EMA,'unapproved parent')
    require(args.expected_parent_step==2 and args.expected_parent_arm==ARM,'unapproved step or arm')
def verify_student(args):
    auth=_verify_cli(args)
    _bind_parent(args,args.init_from_stage1_ema)
    require(str(args.expected_parent_dir)==str(PAR),'parent directory required')
    return auth
def verify_schedule(args):
    auth=_verify_cli(args)
    require(args.stage_tag=='STAGE2_DEBUG_SMOKE' and args.world_size==2 and args.main_per_rank==4 and args.total_steps==3 and args.seed==20261231,'schedule approval')
    require(args.verify_real_pkl_bytes==1 and args.force_onehop_on_last_step==1,'schedule input policy')
    return auth
def verify_teacher(args,source):
    auth=_verify_cli(args)
    _bind_parent(args,args.ckpt_path)
    require(args.shard_id==0 and args.num_shards==1 and args.n_cycle==4 and args.n_step==200,'unauthorized sampler or shard')
    require(args.seed_prefix==SEEDS[source],'seed prefix')
    files=auth['signature_files'][source]
    require(str(args.rfm_v4_bindings)==files['rfm_bindings'] and args.expected_rfm_bindings_sha256==core.EXPECTED_W12_BINDINGS_SHA256,'wrong RFM binding')
    if source=='rfam':
        require(args.rfam_acs==','.join(ROSTER[source]) and args.n_sample==4,'rfam plan')
        require(str(args.rfam_jsonl)==files['rfam_index'] and str(args.w4_sha256sums)==files['w4_sha256sums'] and Path(args.a3m_root)==core.W4_DIR,'rfam source')
    else:
        require(args.hint_ids==','.join(ROSTER[source]) and args.dance_replicas==4,'tfg plan')
        require(str(args.tier1_dir/'tier1_hints_index.jsonl')==files['tier1_index'],'tfg source')
        require(not args.explicit_msa_off_arm and str(args.tfg_msa_manifest)==str(W15) and args.expected_tfg_msa_manifest_sha256==ON,'unauthorized ON/OFF policy')
        require(not args.msa_off_approval_json and not args.expected_msa_off_approval_sha256,'ambiguous MSA approval')
    return auth
def check_signature(auth,source,actual):
    expected=auth['expected_teacher_signature'][source]
    paths=auth['signature_files'][source]
    require(set(actual['files'])==set(paths) and all(v['path']==paths[k] for k,v in actual['files'].items()),'file path mismatch')
    require(canonical({k:v for k,v in actual.items() if k!='files'})==canonical({k:v for k,v in expected.items() if k!='files'}),'expected_teacher_signature mismatch')
    core.require_teacher_signature(actual=actual,expected=expected)

def validate_archive(ck,expected_sd,*,expected_parent_step=None,expected_parent_arm=None,
                     expected_parent_host_sha256=HOST,expected_use_rfm=True,expected_use_rnet2=True,expected_prebuild_tbm=True):
    """In-memory schema check. Loading weights additionally requires open_parent()."""
    import torch
    require(isinstance(ck,dict) and set(ck)=={'version','ema_only','step','frozen_sha256','contract','ema'},'structured parent schema')
    require(ck['version']==FORMAT and ck['ema_only'] is True,'ema_only/version')
    require(type(ck['step']) is int and type(expected_parent_step) is int and ck['step']==expected_parent_step==2,'parent step')
    require(expected_parent_host_sha256==HOST and expected_parent_arm==ARM,'parent host or arm')
    contract=ck['contract']
    require(isinstance(contract,dict) and set(contract)=={'config','manifest','format','world_size','frozen_sha256'},'nested contract')
    require(contract['format']==FORMAT and type(contract['world_size']) is int and contract['world_size']==2,'contract version or world')
    require(contract['frozen_sha256']==ck['frozen_sha256']==FROZEN,'frozen host')
    cfg,m=contract['config'],contract['manifest']
    require(cfg['arm']==ARM and cfg['seed']==20261230 and cfg['total_steps']==3500 and cfg['crop_size']==cfg['full_max_tokens']==512,'approved stage1 config')
    require(cfg['enable_tbm'] is False and m['tbm_build_id']=='DORMANT','dormant bridge')
    for k,v in [('use_rfm',expected_use_rfm),('use_rnet2',expected_use_rnet2),('prebuild_tbm_bridge',expected_prebuild_tbm),('enable_rna_msa',True),('deterministic',True)]:
        require(cfg[k] is v is True,'switch '+k)
    require(sha(canonical(contract))==CONTRACT,'nested contract config/manifest digest')
    sd=ck['ema']
    require(isinstance(sd,dict) and len(sd)==3831 and set(sd)==set(expected_sd),'parent key set')
    for k,t in sd.items():
        e=expected_sd[k]
        require(isinstance(t,torch.Tensor) and t.shape==e.shape and t.dtype==e.dtype and t.layout==torch.strided and bool(torch.isfinite(t).all()),'tensor '+k)
        if k.startswith('tbm_bridge.'):
            require(torch.equal(t.detach().cpu(),e.detach().cpu()),'bridge changed '+k)
    return sd,ck['step'],contract

def metadata():
    import stat
    m=core.parse_sha256sums_bytes(verified(PAR/'SHA256SUMS',SUM))
    require(set(m)=={'metadata.json','state.pt','ema_eval.pt'} and m['ema_eval.pt']==EMA,'external manifest')
    require({p.name for p in PAR.iterdir()}==set(m)|{'SHA256SUMS'},'checkpoint directory membership')
    doc=core.strict_json_loads(verified(PAR/'metadata.json',m['metadata.json']))
    require(set(doc)=={'contract','ranks','shared_sha256','step'} and type(doc['step']) is int and doc['step']==2,'metadata/step')
    require(sha(canonical(doc['contract']))==CONTRACT and doc['shared_sha256']=='abda09c1abe9a1ab623271d5adb2693ca1e09b7aba9f8d49f9b177423b88237f','metadata binding')
    require([r['rank'] for r in doc['ranks']]==[0,1] and all(r['cursor']['next_step']==3 for r in doc['ranks']),'metadata ranks/cursor')
    state=PAR/'state.pt'
    require(state.resolve()==state and stat.S_ISREG(state.stat().st_mode) and core.sha256_file(state)==m['state.pt'],'full state archive digest')
    return m,doc

def open_parent(model,auth,*,host_sha=HOST):
    import io,torch
    require(auth==step2() and host_sha==HOST,'external approved parent required')
    require(str(model.frozen_sha256)==FROZEN and model.verify_frozen_intact(),'loaded model frozen parameters')
    require(model.use_rfm_branch and model.use_rnet2_s_only and model.prebuild_tbm_bridge,'loaded switches')
    require(model.checkpoint_diagnostics()['rnet2_z_params']==0,'S only')
    core.verify_confidence_head_sha256(model.host,HEAD,stage='before_parent')
    m,meta=metadata()
    raw=verified(PAR/'ema_eval.pt',m['ema_eval.pt'])
    ck=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
    del raw
    loaded,step,ct=validate_archive(ck,model.trainable_state_dict(),expected_parent_step=2,expected_parent_arm=ARM,expected_parent_host_sha256=host_sha)
    require(step==meta['step'] and canonical(ct)==canonical(meta['contract']),'EMA/metadata discrepancy')
    model.load_trainable_state_dict(loaded)
    after=model.trainable_state_dict()
    require(set(after)==set(loaded) and all(torch.equal(after[k].detach().cpu(),v) for k,v in loaded.items()),'post-load state')
    require(model.verify_frozen_intact(),'frozen drift')
    core.verify_confidence_head_sha256(model.host,HEAD,stage='after_parent')
    return step,EMA,ct

def load_student_parent(model,args,auth):
    require(verify_student(args)==auth,'authorization changed at load')
    return open_parent(model,auth)

EVAL_RNET='913568309241cff2061313d662c2d3d1188f1892c458ae1d41b23cd584af144e'
PANEL=J/'authority/NON_PRODUCTION_DEBUG_panel.jsonl'
def eval_cli(out_dir,device='cpu'):
    a=step2()
    return ['--panel',str(PANEL),'--approved_panel_sha256',a['eval']['panel_sha256'],'--tag',PRE+'w14c_6u79',
        '--out_dir',str(out_dir),'--device',device,'--expected_rnet2_manifest_sha256',EVAL_RNET,
        '--unsafe_debug_only','1','--ckpt',str(PAR/'ema_eval.pt'),'--expected_parent_step','2','--expected_parent_arm',ARM,
        '--expected_parent_ema_sha256',EMA,'--expected_confidence_head_sha256',HEAD,'--authority_json',str(A),
        '--expected_authority_sha256',a['authority_sha256'],'--seed_prefix','W14C_381_EVAL','--n_cycle','10','--n_sample','5','--n_step','200']
def verify_eval(args):
    auth=_verify_cli(args)
    _bind_parent(args,args.ckpt)
    require(not args.teacher_signature_json and not args.expected_teacher_signature_sha256,'no self-supplied actual/expected pairs')
    require(args.panel==PANEL and args.approved_panel_sha256==auth['eval']['panel_sha256'],'external eval panel')
    require(args.use_rfm==args.use_rnet2==args.enable_rna_msa==1 and not args.allow_custom_rna_msa_index,'eval inputs')
    require(args.rfm_v4_mode=='eval_full' and args.rfm_v4_bindings==core.FULL6107_BINDINGS_PATH and
            args.expected_rfm_bindings_sha256==core.EXPECTED_FULL6107_BINDINGS_SHA256,'approved Full6107 only')
    require(args.expected_rnet2_manifest_sha256==EVAL_RNET and
            args.rnet2_search_dirs==','.join(auth['eval']['rnet_dirs']),'RNet2 binding')
    require(args.rna_msa_index_json==core.PHASE0/'stage0_shards/rna_msa_sequence357.json','MSA357')
    require(not args.run_pure_repair and not args.trunk_only and (args.n_cycle,args.n_sample,args.n_step)==(10,5,200) and
            args.seed_prefix=='W14C_381_EVAL' and args.large_token_threshold==800,'eval procedure')
    require(not args.oof_approval_json and not args.rfm_v4_folds and not args.tbm_approval_json,'competing eval policy')
    return auth
