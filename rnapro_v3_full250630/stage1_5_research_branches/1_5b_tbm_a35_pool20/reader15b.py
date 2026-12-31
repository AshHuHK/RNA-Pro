"""Physical-chain reader. Assembly-level drop is distinct from post-crop rejection."""
from collections import Counter, defaultdict
from functools import lru_cache
from common15b import *

POOL_SHA = 'b05ac03560c3e160a7913793e08f65f8aadf450866c6db38617b7a5dc6e74926'
CAT_SHA = '5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a'
META_SHA = 'd9fbb07ab76f9a466796393664fc5d3e3a3f095bcd95d83bc7a210f3e0e1240a'
GRAPH_SHA = '6fe6019de2483fbaa0aa082a53285d28257b0618ed05d5410c051284f58d30ee'
IDX_SHA = '212692527df82821928499b12acef39cd83604e1081459f7780be86e1e6fb27b'
ARMS = ('off','zero_geom','true_geom')

def rng(tag):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:16],'little'))

def picks(q, tag, training=True):
    n=q['pool_k']
    require(type(n) is int and 0<=n<=20, 'pool_k')
    if not n:
        return 'empty',[]
    if not training:
        return 'prefix',list(range(min(4,n)))
    seed=f"{tag}|rna_tpl|{q['pdb']}|{q['aid']}|{q['query_sha256']}"
    k=int(rng(seed+'|k').integers(1,min(4,n)+1))
    if rng(seed+'|mode').random() < .5:
        return 'prefix',list(range(k))
    return 'uniform',sorted(rng(seed+'|pool').choice(n,k,replace=False).tolist())

def qualified(xyz):
    if len(xyz)<3 or not np.isfinite(xyz).all():
        return False
    a=np.unique(xyz.astype('f8'),axis=0)
    return bool(len(a)>=3 and np.linalg.matrix_rank(a-a.mean(0),tol=1e-8)>=2)

def bind_positions(assembly, crop, seq_shas, representatives):
    ta,aa=crop['token_array'],crop['atom_array']
    idx=np.asarray(crop['selected_token_indices'] if crop['is_cropped'] else np.arange(len(ta)),dtype='<i4')
    require(0<len(ta)<=512 and len(idx)==len(ta)==len(set(idx)), 'crop token count')
    ca=aa[ta.get_annotation('centre_atom_index')]
    rna=ca.is_rna.astype(bool)
    asym=ca.asym_id_int.astype('int64')
    label=getattr(ca,'label_seq_id',None)
    chains={int(c['asym_id_int']):c for c in assembly['rna_chains']}
    by=defaultdict(list)
    for j in np.flatnonzero(rna):
        aid=int(asym[j])
        c=chains[aid]
        if not 10<=c['len']<=1024:
            continue
        require(str(ca.label_entity_id[j])==c['entity_id'] and c['seq_sha256']==seq_shas[j],('query chain',assembly['pdb_id'],aid))
        s=str(label[j]).strip() if label is not None else ''
        pos=(int(s) if s.isdigit() else int(ca.res_id[j]))-1
        by[aid].append((pos,int(j),bool(representatives[j])))
    summary=[]
    locations={}
    for aid,vals in sorted(by.items()):
        L=chains[aid]['len']
        reps=Counter(pos for pos,_,valid in vals if valid)
        loc={pos:t for pos,t,valid in vals if valid and reps[pos]==1 and 0<=pos<L}
        summary.append(dict(a=aid,pos=sorted(loc),ambiguous=sum(n>1 for n in reps.values()),
                            invalid=sum(not 0<=pos<L for pos,_,_ in vals)))
        locations[aid]=loc
    return dict(crop=sha(idx.tobytes()),chains=summary),locations,rna,asym

class Pool:
    def __init__(self):
        check(POOL/'SHA256SUMS',POOL_SHA)
        self.metadata={(m['pdb'],m['aid']):m for m in rows(check(POOL/'metadata.jsonl',META_SHA))}
        self.index=read(check(POOL/'index.json',IDX_SHA))
        self.graph={r['pdb']:r for r in rows(check(POOL/'components.jsonl',GRAPH_SHA))}
        self.catalog={r['pdb_id']:r for r in rows(check(FZ/'catalog.jsonl',CAT_SHA))}
        require(len(self.metadata)==len(self.index)==9572 and len(self.graph)==len(self.catalog)==8516, 'sizes')
        for (p,a),q in self.metadata.items():
            m=self.index[q['key']]
            r=self.catalog[p]
            c,=[c for c in r['rna_chains'] if c['asym_id_int']==a]
            require((m['pdb'],m['aid'],m['K'],m['seq_sha256'],m['L'])==(p,a,q['pool_k'],q['query_sha256'],q['L']),q['key'])
            require((c['seq_sha256'],c['len'],c['entity_id'])==(q['query_sha256'],q['L'],q['entity']),q['key'])
            require(r['pkl_sha256']==q['query_assembly_sha256'] and r['release_date']==q['release']<='2025-06-30' and
                    self.graph[p]['component']==q['root'],q['key'])

    @lru_cache(maxsize=48)
    def arrays(self,k):
        return payload(POOL,self.index[k])

    def select(self,p,tag,axes,training=True):
        positive=self.graph[p]['positive']
        drop=bool(training and positive and rng(tag+'|rna_tpl|rna_tpl_drop').random()<.5)
        plan=[]
        for c in axes['chains']:
            q=self.metadata[p,c['a']]
            if not q['pool_k'] or drop or c['invalid']:
                continue
            mode,draw=picks(q,tag,training)
            pos=np.asarray(c['pos'],dtype=np.int64)
            require(pos.tolist()==sorted(set(pos)) and np.all((pos>=0)&(pos<q['L'])),q['key'])
            a=self.arrays(q['key'])
            keep=[]
            for j in draw:
                valid=a['atom_mask'][j,pos,2] & (a['align_conf'][j,pos]>0) & np.isfinite(a['align_conf'][j,pos])
                used=pos[valid]
                if qualified(a['coords'][j,used,2]):
                    keep.append(dict(j=j,row=q['ordered'][j][0],n=len(used),positions=sha(used.astype('<i4').tobytes())))
            plan.append(dict(aid=q['aid'],key=q['key'],mode=mode,draw=draw,keep=keep))
        active=any(c['keep'] for c in plan)
        status='natural_k0' if not positive else 'drop' if drop else 'active' if active else 'invalid_crop'
        return dict(crop=axes['crop'],status=status,chains=plan)

    def attach(self,ifd,p,plan,locations,rna,asym):
        import torch
        require(not any(k.startswith('rna_tpl_') for k in ifd),'stale templates')
        require(np.array_equal(ifd['asym_id'].cpu().numpy(),asym),'asym binding')
        out=dict(ifd,rna_tpl_has=False,rna_tpl_blocks=[],rna_tpl_zero_geom=False,rna_tpl_token_mask=torch.from_numpy(rna))
        if plan['status']!='active':
            return out
        L=len(rna)
        shape=(4,L)
        data=dict(aatype=np.full(shape,31,'i8'),anchor=np.zeros((*shape,3),'f4'),origin=np.zeros((*shape,3),'f4'),
                  axes=np.zeros((*shape,3,3),'f4'),anchor_mask=np.zeros(shape,bool),frame_mask=np.zeros(shape,bool),
                  chain_slot=np.full(shape,-1,'i8'),align_conf=np.zeros(shape,'f4'),seq_id=np.zeros(shape,'f4'),
                  coverage=np.zeros(shape,'f4'),missing_rinalmo=np.zeros(shape,'f4'))
        used_cols=set()
        lut=np.asarray(load_v2().LOCAL6)
        for ci,c in enumerate(plan['chains']):
            if not c['keep']:
                continue
            aid=c['aid']
            q=self.metadata[p,aid]
            require(q['key']==c['key'] and 1<=len(c['draw'])<=4 and c['draw']==sorted(set(c['draw'])), 'draw binding')
            arr=self.arrays(c['key'])
            pos=np.asarray(sorted(locations[aid]),dtype='i8')
            cols=np.asarray([locations[aid][j] for j in pos],dtype='i8')
            require(len(set(cols))==len(cols) and used_cols.isdisjoint(cols) and np.all(asym[cols]==aid) and rna[cols].all(),'overlap')
            used_cols.update(cols)
            entities={}
            for rec in c['keep']:
                j=rec['j']
                k=c['draw'].index(j)
                valid=arr['atom_mask'][j,pos,2] & (arr['align_conf'][j,pos]>0)
                t,u=cols[valid],pos[valid]
                require(len(t)==rec['n'] and sha(u.astype('<i4').tobytes())==rec['positions'] and qualified(arr['coords'][j,u,2]),'invalid supports')
                require(q['ordered'][j][0]==rec['row'] and not arr['missing_rinalmo'][j], 'donor binding')
                data['aatype'][k,t]=lut[arr['template_aatype'][j,u]]
                data['anchor'][k,t]=arr['coords'][j,u,2]
                data['origin'][k,t]=arr['frame_origin'][j,u]
                data['axes'][k,t]=arr['frame_axes'][j,u]
                data['anchor_mask'][k,t]=True
                data['chain_slot'][k,t]=ci
                for name in ('frame_mask','align_conf'):
                    data[name][k,t]=arr[name][j,u]
                for name in ('seq_id','coverage'):
                    data[name][k,t]=arr[name][j]
                entities[k]=q['ordered'][j][3]
            out['rna_tpl_blocks'].append(dict(aid=aid,chain=ci,cols=torch.from_numpy(cols),orig_pos=torch.from_numpy(pos),
                                              slots=list(entities),slot_entities=entities))
        require(out['rna_tpl_blocks'],'empty active slot')
        out.update({'rna_tpl_'+k:torch.from_numpy(x) for k,x in data.items()})
        out['rna_tpl_has']=True
        return out
