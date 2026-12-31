"""Native and full-conditioned features. No GPU or model import is required by the audit driver."""
from checks import *
import math,random,time
PANEL=('6u79','7kub','6las')
EXPECTED_TEMPLATES={'6u79':0,'7kub':0,'6las':4}
SCOPE='NON_PRODUCTION_DEBUG_INTERNAL_TRAINING_SENTINELS'
def h_tensor(x):
    arr=x.detach().contiguous().cpu().numpy()
    return sha(str(arr.dtype).encode()+str(arr.shape).encode()+arr.tobytes())
def tree_sha(feats):
    return sha(encode({k:h_tensor(v) for k,v in feats.items() if hasattr(v,'detach')}))
def verify_templates(g,row,audit,ifd):
    p=row['pdb_id'];q=date(row['release_date'])
    selected=[]
    for rec in audit:
        need(rec['pdb_id']==p and date(rec['query_release_date'])==q and date(rec['cutoff'])==min(q-dt.timedelta(days=60),CUTOFF),'cutoff')
        need(rec['n_selected']==len(rec['selected_templates'])<=4,'template count')
        for x in rec['selected_templates']:
            donor=x['pdb']
            need(eligible(g.dates,p,q,g.obsolete,donor) and g.dates[donor]==date(x['release_date']),'donor rejected')
            key='prot_template_cache/'+x['domain']+'.pkl'
            need(key in g.opened,'no verified donor bytes')
            selected.append(dict(**x,source=key,sha256=g.extra[key],q_minus_d=(q-g.dates[donor]).days))
    count=int(ifd['template_atom_mask'].sum().item())
    idxs=ifd['template_atom_mask'].flatten(1).any(dim=1).sum().item()
    need(len(selected)==EXPECTED_TEMPLATES[p]==idxs and (count>0)==bool(selected),'template tensor')
    return dict(selected=selected,global_cutoff=CUTOFF.isoformat(),query_minus60=(q-dt.timedelta(days=60)).isoformat(),
                valid_atom_count=count,violation_count=0,chains=[{k:r[k] for k in ('sequence_uid','drop_self','drop_obsolete','drop_after_cutoff','n_selected')} for r in audit],
                tensor_sha256=tree_sha({k:v for k,v in ifd.items() if k.startswith('template_')}))

def rnet_provider(g):
    import rnet2_s_only_branch as rs
    old=sums(pinned(RN0/'SHA256SUMS')); delta=sums(pinned(RN1/'SHA256SUMS'))
    need(old['rnet2_cache_manifest.json']==PINS[RN0/'rnet2_cache_manifest.json'] and delta['manifest.json']==PINS[RN1/'manifest.json'],'RNet2 pinned manifest')
    inv={k:(RN0,v) for k,v in old.items() if k.startswith('chains/')}
    need(len(inv)==3805,'old rnet inventory')
    for k,v in delta.items():
        if k.startswith('chains/'):
            need(k not in inv,'ambiguous RNet2 chain');inv[k]=(RN1,v)
    need(len(inv)==4549,'all RNet2 chains')
    class StrictCache(rs.RNet2CacheProvider):
        def _read(self,seq):
            key=rs.key(seq);n=len(seq)
            rel='chains/'+key+'.npz'
            need(1<=n<=1500 and rel in inv,'missing RNet2 chain')
            root,digest=inv[rel]
            f=root/rel
            g.allowed.add(f)
            b=exact(f,digest);g.allowed.remove(f)
            with np.load(io.BytesIO(b),allow_pickle=False) as z:
                a=z['s_rnet']
                need(int(z['seq_len'])==n and a.shape==(n,384) and a.dtype==np.float16 and np.isfinite(a).all(),'S-only tensor')
                if root==RN1:
                    meta=self.items[key]
                    need(meta['length']==n and meta['npz_sha256']==digest and meta['window_starts']==([0] if n<=1024 else [0,n-1024]),'RNet2 windows')
                    need(np.array_equal(z['s_mask'],np.frombuffer(seq.encode(),dtype='S1')!=b'N'),'s_mask')
            self.files.append(dict(seq_sha256=key,length=n,source=str(root),file_sha256=digest,s_raw_sha256=sha(a.tobytes())))
            a.setflags(write=False)
            return a
    obj=StrictCache(RN0,RN1,max_ram_items=16);obj.files=[]
    return obj

def make(g,conditional):
    guard_files=[T/'t001_dataset.py',P2/'p2_assembly_dataset.py']
    if conditional:guard_files += [P/'guard351.py',P/'rfm_v4_provider.py',RN/'rnet2_s_only_branch.py',RN0/'rnet2_cache_manifest.json',RN1/'manifest.json']
    for path in guard_files:pinned(path)
    panel=[g.catalog[p]for p in PANEL]
    for row in panel:g.preflight(row)
    full=rn=None
    if conditional:
        from rfm_v4_provider import RFMv4PriorProvider
        b=full_bindings(g)
        full=RFMv4PriorProvider(mode='eval_full',bindings_json=BIND)
        need(full.bindings_sha256==PINS[BIND] and full.bindings==b,'Full provider')
        for row in panel:g.allowed.add(Path(b[row['pdb_id']]['npz_path']))
        rn=rnet_provider(g)
    return feat(g,full),rn,panel

def build(g,f,rn,row):
    import torch
    from omniv21_modules import extract_rna_token_mask
    p=row['pdb_id']
    seed=int(sha(('NODE_C_W1_5|'+p).encode())[:8],16)
    random.seed(seed);np.random.seed(seed);torch.random.default_generator.manual_seed(seed)
    t0=time.monotonic()
    bio,s,audit=get_input(g,f,row)
    ifd=s['input_feature_dict'];ifd.pop('bond_mask',None)
    need(not s['is_cropped'] and 'gt_coords' not in s and 'gt_atom_mask' not in s and not ifd.get('rna_tpl_has',False),'no crop or labels or TBM')
    need(s['req_rna_msa'] and all(str(x.relative_to(RT)) in g.opened for x in g.rna_paths),'MSA request')
    raw=ifd['rna_unpair_num_alignments'].item()
    need(type(raw)==int and raw>=1,'raw RNA depth')
    n=raw-1;depth=min(1.,math.log1p(n)/math.log1p(16384)) if n else 0.
    need(n==s['rna_nonq_depth'] and depth.hex()==s['depth_feat'].hex(),'MSA depth')
    for k,x in ifd.items():
        if torch.is_tensor(x) and torch.is_floating_point(x):need(torch.isfinite(x).all().item(),'nonfinite input '+k)
    tmpl=verify_templates(g,row,audit,ifd)
    t=bio['token_array'];aa=bio['atom_array']
    ca=aa[t.get_annotation('centre_atom_index')]
    tok=extract_rna_token_mask(ifd,len(t))
    need(np.array_equal(tok.numpy(),ca.is_rna.astype(bool)),'RNA token identity')
    need(not ifd['template_atom_mask'][:,tok].any().item(),'protein template on RNA')
    c=s['cond_2d'];rc=None
    info=dict(scope=SCOPE,pdb_id=p,domain=row['domain'],release_date=row['release_date'],
          n_tokens=len(t),n_atoms=len(aa),pkl_sha256=row['pkl_sha256'],seed=seed,shared_input_sha256=tree_sha(ifd),
          msa_rows=int(ifd['msa'].shape[0]),rna_unpair_num_alignments=raw,rna_nonq=n,depth_hex=depth.hex(),
          msa_sha256=h_tensor(ifd['msa']),template=tmpl,feature_files=sorted(set(g.opened)),tbm=False,
          conditions=None)
    if rn is None:
        need(not c['rfm_used'] and c['rfm_pair'] is None and f.rfm_provider is None,'native must not consume prior')
    else:
        rn.files.clear();rn._load_chain.cache_clear()
        rc=rn.align(bio['sequences'],ca.is_rna.astype(bool),ca.asym_id_int,ca.label_entity_id,ca.label_seq_id,dropped=False)
        need(rc['has_rnet2'] and torch.equal(rc['s_mask'],tok) and rc['n_rna_tokens']==rc['n_valid_tokens'] and bool(rn.files),'RNet2 coverage')
        need(c['rfm_used'] and c['rna_2d_available'] and not c['corrupted'] and c['prior_source']=='rfmv4_nomsa_full_full','Full off or corrupt')
        expect=tok[:,None]&tok[None,:];expect.fill_diagonal_(False)
        need(torch.equal(c['rfm_valid'].bool(),expect) and torch.isfinite(c['rfm_pair']).all().item(),'Full mask alignment')
        info['conditions']=dict(mode=f.rfm_provider.mode,bindings_sha256=f.rfm_provider.bindings_sha256,teacher='full',T=1.0,
                   file_sha256=f.rfm_provider.bindings[p]['file_sha256'],rfm_sha256=tree_sha(c),
                   observed_pairs=int(expect.sum().item()),s_files=list(rn.files),s_valid=rc['n_valid_tokens'],s_sha256=tree_sha(rc))
    return (bio,s,tok,rc),info,time.monotonic()-t0

