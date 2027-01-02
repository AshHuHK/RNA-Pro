# NON_PRODUCTION_RESEARCH · Stage 2 HOLD
"""Array-only local RNA polishing. No I/O, training or project dependencies.

graph(topology,is_rna,res_id,asym_id_int) returns an independent model of
the supplied discrete problem. one(raw, t, arm) -> final, proposal, receipt.
The raw input is never modified. Geometry guards use every long pair.
"""
from hashlib import sha256
import math
import time
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import fmin_l_bfgs_b
from . import common as m
from . import strong

TAG='NON_PRODUCTION_RESEARCH · Stage 2 HOLD'
ARMS=('RAW','StrongTail','B','Fixed_C1','Unproj')
BUDGET=120
time_now=time.perf_counter


def need(ok,msg):
    if not ok:
        raise ValueError(TAG+' | '+msg)


def graph(t,chainrna,rid,chain):
    """Build a detached graph from discrete topology and per-atom polymer fields."""
    a={k:np.array(v,copy=True) for k,v in t.items()}
    n=len(a['rna'])
    chainrna,rid,chain=(np.array(k,copy=True) for k in (chainrna,rid,chain))
    need(all(k.shape==(n,) and k.dtype.kind in 'biu' for k in (chainrna,rid,chain)),
         'discrete shape')
    a['chain_id']=chain
    a['rna']=a['rna']&a['heavy']
    a['protein']=a['protein']&a['heavy']
    need(not a['protein'].any(),'RNA domain, no protein permitted')
    t=m.graph(a)
    i,j=t['bonds'].T
    names=t['atom_name']
    chainrna=chainrna.astype(bool)&t['heavy']
    link=chainrna[i]&chainrna[j]&(chain[i]==chain[j])&(
        ((names[i]=="O3'")&(names[j]=='P'))|((names[j]=="O3'")&(names[i]=='P')))
    need(not np.any(t['link']&~link),'canonical RNA links')
    # A chemically nonstandard polymer endpoint may be frozen. Its O3-P link
    # must satisfy both the polymer interval and cross-entity drift protection.
    # Original strong kernel only accepts RR links. Preserve those masks for
    # the optimizer. The outer check and certificates enforce every polymer link.
    t['kernel_link']=t['link']
    t['kernel_lo']=t['lo']
    t['kernel_hi']=t['hi']
    t['all_link']=link
    t['extra_link']=link&~t['link']
    t['all_lo']=np.where(link,1.52,t['lo'])
    t['all_hi']=np.where(link,1.70,t['hi'])
    t['link'],t['lo'],t['hi']=link,t['all_lo'],t['all_hi']
    t['cross']=(t['bc']==3)&(t['rna'][i]|t['rna'][j])
    last={}
    bychain=defaultdict(list)
    subset={}
    for a0 in np.flatnonzero(t['rna']):
        subset.setdefault(int(t['res_index'][a0]),{})[names[a0]]=int(a0)
    missing=0
    links=set(map(tuple,t['bonds'][link].tolist()))
    for block in subset.values():
        first=next(iter(block.values()))
        key=int(chain[first])
        if key in last and int(rid[first])==last[key][0]+1:
            prev=last[key][1]
            if "O3'" not in prev or 'P' not in block or tuple(sorted((prev["O3'"],block['P']))) not in links:
                missing+=1
        last[key]=(int(rid[first]),block)
        if "C1'" in block:
            bychain[key].append(block["C1'"])
    need(len(t['quads'])<=4*len(subset),'sugar count')
    t['incomplete']=missing+4*len(subset)-len(t['quads'])
    t['single']=len(bychain)==1
    t['ordinal']=np.full(n,-1,dtype=int)
    for series in bychain.values():
        t['ordinal'][series]=np.arange(len(series))
    c1=np.array([k for series in bychain.values() for k in series],dtype=int)
    t['c1']=c1
    i,j=c1[np.triu_indices(len(c1),1)[0]],c1[np.triu_indices(len(c1),1)[1]]
    far=(chain[i]!=chain[j])|(abs(t['ordinal'][i]-t['ordinal'][j])>=12)
    t['far']=np.column_stack((i[far],j[far]))
    need(len(c1)>0 and len(subset)==len(c1),'RNA C1 inventory')
    t['caps']=np.where(t['rna'],1.48,0.)
    return t


def norm(x):
    return np.linalg.norm(x,axis=-1)


def base(t,raw):
    x=raw.astype(np.float64)
    return dict(raw=raw,x=x,b=m.dist(x,t['bonds']),v=m.volume(x,t['quads']),
                far=m.dist(x,t['far']))


def inspect(t,ref,y,old=None):
    need(y.dtype==np.float32 and y.shape==ref['raw'].shape and np.isfinite(y).all(),'finite FP32')
    x=y.astype(float)
    fixed=~t['rna']
    need(y[fixed].tobytes()==ref['raw'][fixed].tobytes(),'immutable non-RNA')
    shift=norm(x-ref['x'])
    pairs,d,typ=m.conflicts(t,x)
    key=pairs[:,0]*t['n']+pairs[:,1]
    v=m.volume(x,t['quads'])
    flipped=ref['v']*v<=0.
    weak=(v*t['sign']<.35)
    b=m.dist(x,t['bonds'])
    bad=(b<t['all_lo'])|(b>t['all_hi'])
    link=t['all_link']
    drift=abs(ref['far']-m.dist(x,t['far']))
    rms=float(np.sqrt(np.mean(drift**2))) if len(drift) else 0.
    maximum=float(drift.max(initial=0.))
    cross=float(abs(ref['b']-b)[t['cross']].max(initial=0.))
    events=dict(clash=key,hard=key[d<1.5],bond=np.flatnonzero(bad),
                weak=np.flatnonzero(weak),wide=np.flatnonzero(link&((b<1.30)|(b>2.))),
                gt25=np.flatnonzero(link&(b>2.50)),gt30=np.flatnonzero(link&(b>3.00)))
    old=events if old is None else old
    new={k:np.setdiff1d(z,old[k],assume_unique=True) for k,z in events.items()}
    cleared={k:np.setdiff1d(old[k],z,assume_unique=True) for k,z in events.items()}
    ri=not (t['rna'][pairs].any() or bad.any() or weak.any() or t['incomplete'])
    permitted=(rms<=.10 and maximum<=.50 and cross<=.045 and shift.max()<=1.48
               and not flipped.any())
    safe=bool(permitted and not any(len(z) for z in new.values()))
    report=dict(G=bool(ri and not len(pairs) and permitted),RI=bool(ri),safe=safe,
                clashes=len(pairs),severe=int((d<1.5).sum()),rr=int((typ==0).sum()),
                other=int((typ==3).sum()),rna_any=int(t['rna'][pairs].any(axis=1).sum()),
                link_bad=int((bad&link).sum()),other_bond_bad=int((bad&~link).sum()),
                n_link=int(link.sum()),n_extra_link=int(t['extra_link'].sum()),
                chirality_bad=int(weak.sum()),sign_flip=int(flipped.sum()),
                min_signed=float((t['sign']*v).min(initial=1.e6)),incomplete=t['incomplete'],
                max_move=float(shift.max()),cross_delta=cross,long_rms=rms,long_max=maximum,
                fixed_bytes=True,events=events,new=new,cleared=cleared)
    return report


def active_set(t,old):
    """Seed from observed violations; include the entire affected RNA residues and 2-hop halo."""
    bad=old['events']
    mask=np.zeros(t['n'],bool)
    i,j=np.divmod(bad['clash'],t['n'])
    mask[i]=mask[j]=True
    mask[t['bonds'][bad['bond']]]=True
    mask[t['quads'][bad['weak']]]=True
    mask&=t['rna']
    mask=t['rna']&np.isin(t['res_index'],t['res_index'][mask])
    for _ in range(2):
        E=t['bonds']
        mask[E[mask[E].any(axis=1)]]=True
        mask&=t['rna']
    return mask


def contact_list(t,x,cap):
    """Spatially indexed, conservative neighbor superset at the full allowed displacement."""
    moving=np.flatnonzero(cap>0)
    heavy=np.flatnonzero(t['heavy'])
    coo=cKDTree(x[moving]).sparse_distance_matrix(
        cKDTree(x[heavy]),2.06+2*cap.max(),output_type='coo_matrix')
    i=moving[coo.row]
    j=heavy[coo.col]
    keep=(i!=j)&((i<j)|(cap[j]==0))&(coo.data<=2.06+cap[i]+cap[j])
    e=np.sort(np.column_stack((i[keep],j[keep])),axis=1)
    return e[~strong._contains(t['ex'],e[:,0]*t['n']+e[:,1])]


def tangent(t,x,ids):
    """Orthogonal null projection of the linearized *long* distances on free C1 rows."""
    at=np.full(len(x),-1,dtype=int)
    at[ids]=np.arange(len(ids))
    mobile=t['c1'][at[t['c1']]>=0]
    idx=at[mobile]
    if not len(mobile):
        return idx,np.zeros((0,0)),dict(c1=0,rank=0,rows=0,JP=0.,nullity=0)
    col=np.full(len(x),-1,dtype=int)
    col[mobile]=np.arange(len(mobile))
    edge=t.get('_diagnostic_constraints',t['far'])
    i,j=edge[(col[edge]>=0).any(1)].T
    v=x[i]-x[j]
    u=v/np.maximum(norm(v)[:,None],1.e-12)
    J=np.zeros((len(i),3*len(mobile)))
    for k,direction in ((i,u),(j,-u)):
        row=np.flatnonzero(col[k]>=0)
        J[row[:,None],3*col[k[row],None]+np.arange(3)]=direction[row]
    values,Q=np.linalg.eigh(J.T@J)
    small=values<=max(1.,float(values.max(initial=0.)))*1.e-13
    P=Q[:,small]@Q[:,small].T
    residual=float(abs(J@P).max(initial=0.))
    need(residual<1.e-5 and np.max(abs(P@P-P),initial=0.)<1.e-9,'tangent projection')
    return idx,P,dict(c1=len(idx),rank=int((~small).sum()),rows=len(i),JP=residual,nullity=int(small.sum()))


def project(v,idx,P):
    if not len(idx):
        return v
    x=v.copy().reshape(-1,3)
    x[idx]=(P@x[idx].reshape(-1)).reshape(-1,3)
    return x.reshape(-1)


class Stop(Exception):
    pass


class Timeout(TimeoutError):
    pass


def timed_out(*_):
    raise Timeout()


def sparse(raw,t,ref,old,arm):
    """Same heavy-atom energies, but solve only the violation support and covalent halo."""
    x=ref['x']
    cap=np.where(active_set(t,old),t['caps'],0.)
    if not cap.any():
        return raw.copy(),dict(nfe=0,status='only_static_constraints',active=0)
    edges=contact_list(t,x,cap)
    inner=dict(t,link=t['kernel_link'],lo=t['kernel_lo'],hi=t['kernel_hi'])
    p=strong._Problem(x,cap,t['bonds'],inner['link'],edges,t['quads'],inner)
    certificate=None
    if arm=='B':
        idx,P,certificate=tangent(t,x,p.ids)
        def constrain(v):
            return project(v,idx,P)
    elif arm=='Fixed_C1':
        # Keep the original variable vector, including C1 rows. Never construct J.
        idx=np.flatnonzero(np.isin(p.ids,t['c1']))
        def constrain(v):
            out=v.copy()
            out.reshape(-1,3)[idx,:]=0.
            return out
    else:
        def constrain(v):
            return v
    best=raw.copy()
    key=p.quality(x)[0]
    initial=key
    nfe=0
    opt_x=np.zeros(3*len(p.ids))
    rounds=[]
    for stage,limit in zip(((85.,.055,.045),(900.,.018,.065),(18000.,.004,.078)),(43,86,120)):
        opt_value=math.inf
        n0=nfe
        def fn(u):
            nonlocal nfe,opt_x,opt_value,best,key
            if nfe>=limit:
                raise Stop()
            nfe+=1
            v=constrain(u)
            value,grad,proposal=p.objective(v,stage)
            need(math.isfinite(value) and np.isfinite(grad).all(),'sparse objective')
            if value<opt_value:
                opt_x,opt_value=u.copy(),value
                y=strong._emit(raw,x,proposal,p.ids,cap)
                quality=p.quality(y.astype(float))[0]
                if quality<key:
                    best,key=y,quality
                if key[:4]==(0,0,0,0) and nfe-n0>=6:
                    raise Stop()
            return value,constrain(grad)
        try:
            fmin_l_bfgs_b(fn,opt_x,m=7,factr=1.e6,pgtol=1.e-7,
                          maxiter=limit-n0,maxfun=limit-n0,maxls=18)
        except Stop:
            pass
        rounds.append(nfe-n0)
        if key[:4]==(0,0,0,0):
            break
    need(nfe<=BUDGET and key<=initial,'sparse cap and quality')
    return best,dict(active_sha256=sha256(np.ascontiguousarray(p.ids,dtype='<i8').tobytes()).hexdigest(),
                     contacts_sha256=sha256(np.ascontiguousarray(edges,dtype='<i8').tobytes()).hexdigest(),
                     caps_sha256=sha256(np.ascontiguousarray(cap,dtype='<f8').tobytes()).hexdigest(),
                     status='feasible_support' if not any(key[:4]) else 'partial',
                     active=len(p.ids),nfe=nfe,contacts=len(edges),stages=rounds,
                     tangent=certificate)


def one(raw,t,arm):
    need(arm in ARMS,'unknown RNA arm')
    need(raw.shape==(t['n'],3) and raw.dtype==np.float32,'FP32 raw shape')
    ref=base(t,raw)
    before=inspect(t,ref,raw)
    need(before['safe'],'invalid control input')
    proposal=raw
    tic=time_now()
    err=None
    try:
        if arm=='RAW' or before['G']:
            info=dict(status='control' if arm=='RAW' else 'certified_clean',nfe=0)
        elif arm=='StrongTail':
            inner=dict(t,link=t['kernel_link'],lo=t['kernel_lo'],hi=t['kernel_hi'])
            proposal,logs=strong.relax(raw,t['bonds'],t['ex'],inner,t['caps'],budget=BUDGET)
            info=dict(nfe=logs['nfe'],status=logs['status'],active=logs['movable'],
                      contacts=logs['contact_candidates'],stages=[s['nfe'] for s in logs['stages']])
        else:
            proposal,info=sparse(raw,t,ref,before,arm)
        need(info['nfe']<=BUDGET,'solver budget')
    except (Timeout,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        proposal=raw
        err=type(exc).__name__
        info=dict(status='engineering_failure',nfe=0)
    kernel_s=time_now()-tic
    changed=proposal.tobytes()!=raw.tobytes()
    initial=inspect(t,ref,proposal,before['events']) if changed else before
    cand,after=proposal,initial
    scale=1.
    for alpha in (.5,.25,.125,.0625,0.):
        if after['safe']:
            break
        scale=alpha
        cand=raw.copy()
        k=t['rna']
        if alpha:
            cand[k]=ref['x'][k]+alpha*(proposal[k].astype(float)-ref['x'][k])
        after=inspect(t,ref,cand,before['events'])
    need(after['safe'] and (not before['G'] or after['G']) and
         (not before['RI'] or after['RI']),'regression-free delivery')
    same=cand.tobytes()==raw.tobytes()
    fallback=bool(arm!='RAW' and not before['G'] and same)
    return cand,proposal,dict(tag=TAG,eligible=True,arm=arm,before=before,proposal=initial,post=after,solver=info,
              scale=scale,identical=same,fallback=fallback,kernel_s=kernel_s,exception=err)



