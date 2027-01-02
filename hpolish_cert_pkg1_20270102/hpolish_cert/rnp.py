"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD. CPU RNP physical repair and mask controls."""
import time
import numpy as np
from collections import Counter,defaultdict
from scipy.spatial import cKDTree
from .common import (TAG,need,graph,dist,length,volume,permissions,conflicts,evaluate as _evaluate)
from .relax import relax

BUDGET=120
SCALES=(.875,.75,.625,.5,.375,.25,.125,.0625,0.)
ARMS=('A','A42','B','C','D')
MASKS=('v1_mask','v2_mask')
FIXES=('no_fix','planar_plus_block_rollback')

def choose_caps(t,x,conf):
    caps,ctrl=permissions(t,x,conf)
    # Only side chains with a legally movable endpoint in a real conflict.
    b=t['bonds']
    d0=dist(x,b)
    pp_bad=(t['bc']==2)&((d0<t['lo'])|(d0>t['hi']))
    endpoints=np.vstack((conf[0],b[pp_bad])).ravel()
    legal=t['legal_sidechain']
    u=t['res_index']
    sig=t['legal_res']
    incidental=set(u[endpoints].tolist())
    selected=sorted(set(u[endpoints[legal[endpoints]]].tolist()))
    # Prefer conflict-free controls. Backbone-only incidents cannot be repaired by these distal sites.
    remainder=sorted(set(sig)-set(selected),key=lambda k:(k in incidental,k))
    pairs=[]
    missing=[]
    for source in selected:
        candidates=[k for k in remainder if sig[k]==sig[source]]
        if not candidates:
            missing.append(source)
        else:
            chosen=candidates[0]
            remainder.remove(chosen)
            pairs.append((source,chosen))
    controls=[j for _,j in pairs]
    B=legal&np.isin(u,selected)
    C=legal&np.isin(u,controls)
    need(not (B&C).any() and not C[endpoints].any() and (missing or C.sum()==B.sum()),'wrong-site matching')
    caps.update(B=caps['A']+.35*B,C=caps['A']+.35*C)
    ctrl.update(active=selected,matched_pairs=pairs,deficit=missing,B_atoms=int(B.sum()),C_atoms=int(C.sum()),
                controls_with_backbone_only_incident=sorted(set(controls)&incidental))
    return caps,ctrl

class BlockGuard:
    """Projection on individual protein components. Never modify a proposed RNA atom."""
    def __init__(self,t,raw,caps):
        self.raw=raw
        self.x=raw.astype(float)
        self.best_input=raw
        self.best_actions=[]
        self.calls=0
        self.actions=0
        self.rna=t['rna']
        self.sc=t['protein']&(caps>0)
        self.groups=[]
        self.caps=caps
        if not self.sc.any():
            return
        # A protein residue is indivisible. Merge two mobile residues if even one
        # nonbonded heavy pair can collide under the sum of their motion radii.
        u=t['res_index']
        sc=self.sc
        parent={k:k for k in set(u[sc].tolist())}
        def root(k):
            while k!=parent[k]:
                parent[k]=parent[parent[k]]
                k=parent[k]
            return k
        mobile=np.flatnonzero(sc)
        pairs=mobile[cKDTree(self.x[sc]).query_pairs(2.+2.*float(caps[sc].max()),output_type='ndarray')]
        for a,b in u[pairs].tolist():
            ra,rb=root(a),root(b)
            if ra!=rb:
                parent[max(ra,rb)]=min(ra,rb)
        comps=defaultdict(list)
        for a in sorted(parent):
            comps[root(a)].append(a)
        self.groups=list(comps.values())
        self.block=np.full(len(raw),-1,dtype=np.int64)
        self.ids=[]
        for k,group in enumerate(self.groups):
            ids=np.flatnonzero(sc&np.isin(u,group))
            self.ids.append(ids)
            self.block[ids]=k
        def mask(key):
            q=t[key]
            q=q[sc[q].any(axis=1)]
            return q,self.block[q].max(axis=1)
        self.planes,self.p_owner=mask('planes')
        self.h0,invalid=volume(self.x,self.planes,True)
        need(not invalid.any(),'degenerate input planes')
        self.chiral,self.c_owner=mask('protein_quads')
        self.v0=volume(self.x,self.chiral)
        q=t['bonds']
        used=sc[q].any(axis=1)
        self.bonds=q[used]
        self.b_owner=self.block[self.bonds].max(axis=1)
        self.d0=dist(self.x,self.bonds)
        self.lo,self.hi=t['lo'][used],t['hi'][used]
        self.wasbad=(self.d0<self.lo)|(self.d0>self.hi)
        self.raw_issues=Counter()

    def violations(self,y):
        dist1=dist(y,self.bonds)
        drift=abs(dist1-self.d0)>.045
        new=((dist1<self.lo)|(dist1>self.hi))&~self.wasbad
        h,invalid=volume(y,self.planes,True)
        plane=invalid|(abs(h-self.h0)>.045)
        v=volume(y,self.chiral)
        sign=(self.v0*v<=0)|((abs(v)<.35)&(abs(self.v0)>=.35))
        return dict(bond=self.b_owner[drift|new],plane=self.p_owner[plane],chirality=self.c_owner[sign])

    def adjust(self,proposal):
        self.calls+=1
        if not self.groups:
            return proposal,[]
        bad=self.violations(proposal.astype(float))
        issue=sorted({int(k) for ids in bad.values() for k in ids})
        if not issue:
            return proposal,[]
        self.actions+=len(issue)
        out=proposal.copy()
        actions=[]
        for k in issue:
            ids=self.ids[k]
            reason=sorted(name for name,v in bad.items() if k in v)
            self.raw_issues.update(reason)
            for scale in SCALES:
                if scale:
                    out[ids]=self.x[ids]+scale*(proposal[ids].astype(float)-self.x[ids])
                else:
                    out[ids]=self.raw[ids]
                if not any(k in v for v in self.violations(out.astype(float)).values()):
                    actions.append(dict(block=k,residues=self.groups[k],scale=scale,reasons=reason))
                    break
            else:
                raise ValueError('no safe local restoration')
        need(out[~self.sc].tobytes()==proposal[~self.sc].tobytes(),'nonprotein changed by projection')
        need((length(out.astype(float)-self.x)<=self.caps).all(),'block cap')
        # The solver rechecks every interacting contact and RNA constraint on the
        # recombined snapshot. It never accepts new pair violations after this map.
        return out,actions

def synth_guard():
    raw=np.array([[0,0,0],[1.4,0,0],[0,1.4,0],[1.4,1.4,0],[10,0,0],[11.4,0,0],[20,0,0],
                  [30,0,0],[31.4,0,0]],dtype=np.float32)
    p=np.array([1,1,1,1,1,1,0,1,1],bool)
    t=dict(rna=~p,protein=p,res_index=np.array([0,0,0,0,1,1,2,3,3]),
           planes=np.array([[0,1,2,3]]),protein_quads=np.empty((0,4),np.int64),
           bonds=np.array([[4,5],[7,8]]),lo=np.full(2,1.1),hi=np.full(2,2.))
    caps=np.array([0.,0.,0.,.35,0.,.35,1.48,0.,.35])
    guard=BlockGuard(t,raw,caps)
    y=raw.copy()
    y[3,2]+=.18
    y[5,0]+=.12
    y[6,1]+=1.1
    y[8,0]+=.01
    result,actions=guard.adjust(y)
    need(len(actions)==2 and result[[6,8]].tobytes()==y[[6,8]].tobytes(),'independent corrections')
    need(result[3,2]>0 and result[5,0]>raw[5,0] and not any(map(len,guard.violations(result.astype(float)).values())),'local pass')
    return dict(actions=actions,preserved_rna=True,preserved_other_protein=True)


def prepare(topology):
    d=dict(topology)
    d['chain_id']=chain=d['asym_id_int']
    t=graph(d)
    q=t['bonds']
    i,j=q.T
    n=t['atom_name']
    chainrna=t['is_rna'].astype(bool)&t['heavy']
    link=chainrna[i]&chainrna[j]&(chain[i]==chain[j])&(((n[i]=="O3'")&(n[j]=='P'))|
                                                         ((n[j]=="O3'")&(n[i]=='P')))
    need(not (t['link']&~link).any(),'RNA chain disagreement')
    # Absolute linkage interval and relative bond drift are both mandatory.
    t['link']=link
    t['links']=q[link]
    t['lo'][link],t['hi'][link]=1.52,1.70
    t['mixed']=link&(t['bc']!=0)
    t['noncanonical_links']=q[t['mixed']]
    need(not (link&(t['bc']==2)).any(),'protein linkage')
    return t

def assess(t,raw,y,caps,src=None,contacts=None):
    z=y.astype(float)
    if contacts is None:
        contacts=conflicts(t,z)
    report,events=_evaluate(t,raw,y,caps,contacts,src)
    link=t['noncanonical_links']
    observed=dist(z,link)
    change=abs(observed-dist(raw.astype(float),link))
    report['cross_link_lengths']=observed
    report['cross_link_drift']=change
    report['cross_link_bad']=int(np.count_nonzero((observed<1.52)|(observed>1.70)|(change>.045)))
    if report['cross_link_bad'] or report['link_bad']:
        report['G']=report['RI']=False
    return report,events

def plan(t,raw,mask):
    need(mask in MASKS,'mask')
    x=raw.astype(float)
    conf=conflicts(t,x)
    masks,ctrl=(permissions if mask==MASKS[0] else choose_caps)(t,x,conf)
    pairs=ctrl['matched_pairs']
    sig=t['legal_res']
    need(all(sig[a]==sig[b] for a,b in pairs),'control signature')
    need(not np.any((masks['B']>0)&(masks['C']>0)&t['protein']),'control overlap')
    ctrl.update(match_complete=not ctrl['deficit'],requested=len(ctrl['active']),matched=len(pairs),
                signature=[[a,b,sig[a][0],list(sig[a][1]),3*len(sig[a][1])] for a,b in pairs])
    base,source=assess(t,raw,raw,np.zeros(len(raw)),contacts=conf)
    return masks,ctrl,base,source

def one(raw,t,arm,mask='v2_mask',fix='planar_plus_block_rollback'):
    need(arm in ARMS and fix in FIXES,'arm or fix')
    start=time.perf_counter()
    masks,ctrl,base,source=plan(t,raw,mask)
    caps=masks[arm]
    eligible=not t['issues'] and (arm!='C' or ctrl['match_complete'])
    guarded=fix==FIXES[1]
    guard=BlockGuard(t,raw,caps)
    if eligible:
        # Same numerical core in all four cells. The off cell disables only
        # the explicit planar group term/check and uses whole-coordinate backoff.
        meta=dict(t,block_guard=guard) if guarded else dict(t,planes=np.empty((0,4),np.int64))
        solved,info=relax(raw,t['bonds'],t['ex'],meta,caps,budget=BUDGET)
    else:
        solved=raw.copy()
        info=dict(tag=TAG,nfe=0,status='incomplete_control' if ctrl['deficit'] else 'missing_topology',
                  clashes_before=base['total'],clashes_after=base['total'])
    need(info['nfe']<=BUDGET and info['clashes_before']==base['total'],'evaluation budget')
    proposal=guard.best_input if guarded else solved
    pre=assess(t,raw,proposal,caps,source)[0]
    final=solved
    post=assess(t,raw,solved,caps,source)[0] if guarded else pre
    need(info['clashes_after']==post['total'],'solver pair accounting')
    actions=guard.best_actions
    if guarded:
        need(proposal[~guard.sc].tobytes()==final[~guard.sc].tobytes(),'block touched nonprotein')
    else:
        for scale in (.5,.25,.125,.0625,0.):
            if post['safe']:
                break
            actions.append(dict(global_scale=scale))
            final=raw.copy()
            if scale:
                m=caps>0.
                final[m]=raw[m].astype(float)+scale*(proposal[m].astype(float)-raw[m].astype(float))
            post=assess(t,raw,final,caps,source)[0]
    need(post['safe'] and all(not base[key] or post[key] for key in ['RI','PP','G']),'geometry regression')
    fallback=final.tobytes()==raw.tobytes()
    need(eligible or fallback,'inactive changed')
    return final,proposal,caps,dict(tag=TAG,arm=arm,mask=mask,fix=fix,raw=base,proposal=pre,post=post,
                    eligible=eligible,fallback=fallback,control=ctrl,match_complete=ctrl['match_complete'],
                    groups=guard.groups,info=info,backoff=actions,block_trials=guard.actions,seconds=time.perf_counter()-start)
