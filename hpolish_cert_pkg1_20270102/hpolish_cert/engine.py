"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD. Standalone, prediction-only single-slot API."""
import numpy as np
from .common import need,TAG
from . import rnp,fold
SIDE={
    'ARG':'CG CD NE CZ NH1 NH2','ASN':'CG OD1 ND2','ASP':'CG OD1 OD2',
    'GLN':'CG CD OE1 NE2','GLU':'CG CD OE1 OE2','HIS':'CG ND1 CE1 NE2 CD2',
    'ILE':'CG1 CD1 CG2','LEU':'CG CD1 CD2','LYS':'CG CD CE NZ','MET':'CG SD CE',
    'PHE':'CG CD1 CE1 CZ CE2 CD2','SER':'OG','THR':'OG1 CG2',
    'TRP':'CG CD1 NE1 CE2 CD2 CE3 CZ3 CH2 CZ2','TYR':'CG CD1 CE1 CZ CE2 CD2 OH','VAL':'CG1 CG2'}
BACK=('N','CA','C','O','OXT','CB')


def validate(t,raw):
    """The caller must additionally enforce a provenance allowlist before reading data."""
    fields=set('atom_name res_name element chain_id mol_type res_index bonds backbone_cb rna protein heavy legal_sidechain is_rna res_id asym_id_int'.split())
    need(set(t)==fields,'only discrete fields required')
    n=len(raw)
    need(n>0 and raw.dtype==np.float32 and raw.shape==(n,3) and np.isfinite(raw).all(),'raw FP32')
    need(all(isinstance(x,np.ndarray) and not x.dtype.hasobject and (key=='bonds' or x.shape==(n,))
             for key,x in t.items()),'atom fields')
    need(all(t[k].dtype==np.bool_ for k in ('backbone_cb','rna','protein','heavy','legal_sidechain')),'boolean masks')
    need(all(t[k].dtype.kind in 'iu' for k in ('res_index','res_id','asym_id_int','bonds')),'integer topology fields')
    need(t['is_rna'].dtype.kind in 'biu' and np.isin(t['is_rna'],[0,1]).all(),'chain mask')
    need(all(t[k].dtype.kind=='U' for k in ('atom_name','res_name','chain_id','element','mol_type')),'discrete labels')
    need(np.array_equal(t['heavy'],~np.isin(np.char.upper(t['element']),['H','D','T'])),'heavy mask')
    need(t['heavy'].all(),'only complete heavy-atom axes supported')
    r=t['rna']
    p=t['protein']
    need(np.array_equal(r,t['mol_type']=='rna') and np.array_equal(p,t['mol_type']=='protein'),'molecule labels')
    need(not (p&t['is_rna'].astype(bool)).any() and np.all(t['is_rna'][r]),'chain type')
    for a,b in [('asym_id_int','chain_id'),('chain_id','asym_id_int')]:
        mapping={}
        for k,v in zip(t[a],t[b]):
            need(mapping.setdefault(k,v)==v,'chain label mismatch')
    e=t['bonds']
    need(e.ndim==2 and e.shape[1]==2 and len(e)>0 and int(e.min())>=0 and int(e.max())<n
         and (e[:,0]<e[:,1]).all() and len(np.unique(e,axis=0))==len(e),'direct bonds')
    names=t['atom_name']
    bb=p&np.isin(names,BACK)
    need(np.array_equal(bb,t['backbone_cb']),'backbone CB')
    legal=t['legal_sidechain']
    need(not (legal&(~p|bb)).any(),'illegal permissions')
    groups={}
    adjacency=[set() for _ in range(n)]
    for i,j in e:
        adjacency[i].add(j)
        adjacency[j].add(i)
    for i,a in enumerate(t['res_index']):
        groups.setdefault(a,[]).append(i)
    for ids in groups.values():
        j=ids[0]
        need(all(len(set(t[k][ids]))==1 for k in ['chain_id','mol_type','res_name','res_id']),'residue identity')
        need(len(set(names[ids]))==len(ids),'duplicate atom name')
        if not legal[ids].any():
            continue
        typ=str(t['res_name'][j])
        need(typ in SIDE,'modified or prohibited sidechain')
        m={names[i]:i for i in ids}
        required=set(SIDE[typ].split())|{'N','CA','C','O','CB'}
        need(set(m)-{'OXT'}==required and all(t['element'][m[k]]==k[0] for k in required),'template')
        sc={m[k] for k in SIDE[typ].split()}
        need(all(legal[i] and adjacency[i]<=sc|{m['CB']} for i in sc),'incomplete or crosslinked sidechain')
        reached={m['CB']}
        for _ in sc:
            reached.update(sc&set().union(*(adjacency[k] for k in reached)))
        need(sc<=reached,'sidechain disconnected')

def run_slot(t,raw,mode,arm):
    """Return final, proposal, effective authority, diagnostics and a necessary-condition certificate."""
    from .cert import certify
    validate(t,raw)
    data=dict(t,bonds=t['bonds'].astype(np.int64))
    if mode=='rnp':
        need(t['protein'].any() and t['rna'].any(),'RNP requires both types')
        g=rnp.prepare(data)
        final,proposal,caps,info=rnp.one(raw,g,arm)
    elif mode=='rna':
        mapping={'fixed_c1':'Fixed_C1','proj':'B','StrongTail':'StrongTail','RAW':'RAW','Unproj':'Unproj'}
        need(arm in mapping,'unknown RNA arm')
        g=fold.graph(data,t['is_rna'],t['res_id'],t['asym_id_int'])
        final,proposal,info=fold.one(raw,g,mapping[arm])
        info['raw']=info['before']
        caps=g['caps'].copy()
        if arm=='fixed_c1':
            caps[g['c1']]=0.
        if arm=='RAW':
            caps[:]=0.
    else:
        raise ValueError(TAG+' | unknown mode')
    proof=certify(g,raw,caps)
    need(not (proof['full_impossible'] and info['post']['G']),'certificate contradicted')
    need(final[caps==0].tobytes()==raw[caps==0].tobytes(),'frozen')
    need((np.linalg.norm(final.astype(float)-raw.astype(float),axis=1)<=caps).all(),'cap')
    need((info['eligible'] and not info['fallback']) or final.tobytes()==raw.tobytes(),'unchanged fallback')
    return final,proposal,caps,info,proof
