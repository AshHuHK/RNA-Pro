"""Optional signed true-geometry parent. No imports of other arms' training entrypoints."""
from contract import *
import ast, io, types
import numpy as np
from collections import defaultdict
from functools import lru_cache
TB=C/'c_w1_2_15b_a35_pool20'
PINS_B={'common15b.py':'3c006d7f3df6b214efe1b52ad36707bee184aa802fabefcfbf02ac901bcc7d1b',
        'reader15b.py':'4032df11e6411bc2d7bd9223f0c5bff00817fceefd444406ed9c54b0cd17bb08',
        'host15b.py':'70ce96dc517c23de02b2e9747bb8832b88216ee10aa2e5cd088b12441a291ee8'}
POOL_SHA='b05ac03560c3e160a7913793e08f65f8aadf450866c6db38617b7a5dc6e74926'
def args(p):
    p.add_argument('--bridge-ema',type=Path)
    p.add_argument('--bridge-sha')
    p.add_argument('--accepted-bridge',action='store_true')
def validate(a):
    check(bool(a.bridge_ema)==bool(a.bridge_sha)==a.accepted_bridge,'signed and accepted bridge only')
    check(not a.accepted_bridge or a.parent_ema,'no bridge without parent')
def reader():
    # Pinned I/O helpers, topology and A35 only. No foreign initialization, guards or output.
    ns=dict(np=np,Counter=Counter,defaultdict=defaultdict,hashlib=hashlib,lru_cache=lru_cache,io=io,
            Path=Path,json=json,sys=sys,FZ=F,V2=V2/'core',POOL=TB/'pool')
    def add(name,names,constants=()):
        p=TB/name
        check(sha(p)==PINS_B[name],'provider changed')
        raw=p.read_text()
        if name=='reader15b.py':
            # Same full-parent lookup, unique positions and geometry tests for the independent 640 gate.
            check(raw.count('0<len(ta)<=512')==1,'A35 token bound')
            raw=raw.replace('0<len(ta)<=512','0<len(ta)<=640')
        nodes=[x for x in ast.parse(raw).body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names
               or isinstance(x,ast.Assign) and len(x.targets)==1 and isinstance(x.targets[0],ast.Name) and x.targets[0].id in constants]
        check(len(nodes)==len(names)+len(constants),'definitions')
        exec(compile(ast.Module(nodes,type_ignores=[]),str(p),'exec'),ns)
    add('common15b.py',('require','sha','digest','check','read','rows','load_v2','payload'))
    add('reader15b.py',('rng','picks','qualified','bind_positions','Pool'),('POOL_SHA','CAT_SHA','META_SHA','GRAPH_SHA','IDX_SHA'))
    check(ns['POOL_SHA']==POOL_SHA and ns['CAT_SHA']==PINS[F/'catalog.jsonl'],'A35 source')
    return types.SimpleNamespace(**ns)
def apply(model,parent,path,expected,size):
    import torch,ddp_resume_state as st
    pt=Path(path).resolve()
    check(pt.is_relative_to(H) and pt.name=='true_geom_ema.pt' and parent and expected and sha(pt)==expected,'true-geometry SHA')
    ck=torch.load(pt,map_location='cpu',weights_only=True)
    c=ck['config']
    check(c['scope']=='STAGE15B_SIGNED_PARENT' and ck['arm']=='true_geom' and c['parent_sha']==parent,'B parent')
    check(c['crop']==size and c['data_steps']==500 and ck['updates']==c['updates_full']>0 and c['inputs']=='online','B endpoint')
    check(c['host']==HOST_SHA and c['pool']==POOL_SHA and c['rfm']==PINS[OOF] and c['msa']==PINS[RNA],'B sources')
    check(c['fixed_col107'] and not c['mutual_consistency'] and c['one_writeback'] and c['cap']==.015
          and c['ema']==.99 and not c['tf32'] and c['params_per_trainable_arm']==15301,'B configuration')
    for name,pin in PINS_B.items():check(c['code'][name]==sha(TB/name)==pin,'B code '+name)
    state={n:t for n,t in list(model.named_parameters())+list(model.named_buffers()) if not n.startswith('tbm_bridge.')}
    b=model.tbm_bridge
    check(c['frozen']==st.state_sha256(state) and c['off']==st.state_sha256(dict(b.state_dict())),'B frozen identity')
    check(b.max_rel_rms==.015 and b.scale_mode=='sqrt_m','B scaling')
    b.use_mutual_consistency=False
    check(set(ck['ema'])==set(dict(b.named_parameters())),'B keys')
    with torch.no_grad():
        for k,v in b.named_parameters():
            x=ck['ema'][k]
            check(v.shape==x.shape and v.dtype==x.dtype and bool(torch.isfinite(x).all()),'B tensor')
            v.copy_(x)
    check(st.state_sha256(dict(b.named_parameters()))==st.state_sha256(ck['ema']),'B load')
    return dict(sha256=expected,pool=POOL_SHA,updates=ck['updates'],mode='deterministic top-4 A35 true_geom')
class Provider:
    def __init__(self):
        self.lib=reader();self.data=self.lib.Pool()
    def attach(self,bio,slot,ifd,size):
        from t001_dataset import T001BioassemblyFeaturizer,crop_bioassembly_v2
        p=slot['pdb_id'];s=slot['slot_seed_tag'];db=self.data
        assembly=db.catalog[p]
        check(assembly['pkl_sha256']==slot['pkl_sha256'] and assembly['release_date']==slot['release_date'],'A35 source')
        crop=crop_bioassembly_v2(bio,domain=assembly['domain'],training=True,rnp_interface_safe_crop=True,
                crop_size=size,full_max_tokens=size,crop_seed_tag=s+'|crop')
        ta,aa=crop['token_array'],crop['atom_array']
        check(len(ta)<=size and len(ifd['token_index'])==len(ta),'bridge length')
        reps=self.lib.load_v2()._extract_c1p_center_mask(ta,aa)
        shas=T001BioassemblyFeaturizer._entity_rna_seq_shas(bio,ta,aa)
        axes,loc,rna,asym=self.lib.bind_positions(assembly,crop,shas,reps)
        pick=db.select(p,s,axes,training=False)
        cutoff=(dt.date.fromisoformat(assembly['release_date'])-dt.timedelta(days=60)).isoformat()
        for c in pick['chains']:
            q=db.metadata[p,c['aid']]
            check(c['mode']=='prefix' and c['draw']==list(range(min(q['pool_k'],4))),'A35 selection')
            for i in c['draw']:
                rec=q['ordered'][i]
                check(rec[1]!=p and rec[6]<=.95 and rec[7]<=rec[8]<=cutoff,'A35 source dates')
        out=db.attach(ifd,p,pick,loc,rna,asym)
        check(bool(out['rna_tpl_has'])==(pick['status']=='active') and not out['rna_tpl_zero_geom'],'A35 active')
        return out,dict(tbm_attempted=True,tbm_has=bool(out['rna_tpl_has']),status=pick['status'],selection=signature(pick),
                        n_templates=sum(len(c['keep'])for c in pick['chains']),rna_pool_signed_cutoff=cutoff)
