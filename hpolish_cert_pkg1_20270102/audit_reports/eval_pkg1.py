#!/usr/bin/env python3
"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD
Independent CPU scorer. Run with -B -O. No model, no generation code, no directories searched.
"""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
W=Path(__file__).resolve().parent
K=W.parent
H=K.parent
def require(c,reason='contract'):
    if not c: raise ValueError(reason)
require(str(H)=='/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229' and K.name=='nodeE_pkg1_boost_p1_p2' and W.name=='codex_E2','fixed workspace')
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',HOME=str(W),TMPDIR=str(W),XDG_CACHE_HOME=str(W),
                  OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import ast,math,csv,hashlib,gzip,json,pickle,re,io,argparse,statistics,collections,itertools,zipfile
from collections import defaultdict,Counter
import numpy as np
from scipy.spatial import cKDTree
TAG='NON_PRODUCTION_RESEARCH · Stage 2 HOLD'
CONTRACT='a6d39a6c416a3479768640663b51a793bd423bb135350e11d58f836845d84144'
PANEL='483e412cdebc9c214f799eedb78bb3d4e1cf24e8501306fbb8b7ac12cf1cfff1'
D=H/'node4090'
S=D/'phase1b_real_inner30_bench'
Y=D/'phase1b_hybrid_s10_bench'
PUBLIC=Path('/inspire/ssd/project/sais-bio/public')
CACHES=(PUBLIC/'Protein/data/AI_Models/protenix_v1_dataset/mmcif_bioassembly',PUBLIC/'xiangwenkai_zh/work_protenix_v1_0630_20261226/bioassembly_cache')
BASE='RAW_S10'
FROZEN={
 BASE:(S,'58a991548135569acdd6b0068056db9aa3a508fa10076a077c9778da56f49fa8'),
 'TFG_MULTICONF_S10':(S,'b1a8bfd2cd93cc3f098dc1c3a6c7514f8f465ac53e91eb30c8ce0ca5515de965'),
 'TFG_PHYSICS_S10':(Y,'5fe4561f8fc028e7dacb75c1d30fdcc3abedfa45b19315b316fa8b62875dcf57'),
 'Hybrid_Split_S10':(Y,'cb39269f11c61fdcaece9efb71805a3f2762bf108a091f9a8805ebefb573ce3c')}
def sha(b):return hashlib.sha256(b).hexdigest()
def named(p):
    p=Path(p)
    require(p.is_absolute() and '..' not in p.parts and not re.search(r'confirmation|banned|sealed|lockbox|blindtest|(?:^|[._/\-])(?:f[012]|d_?2025h2|e_?2026)(?:[._/\-]|$)|(?<![0-9])432[0-9]{4}(?![0-9])',str(p),re.I),'forbidden input')
    q=Path('/')
    for part in p.parts[1:]:
        q=q/part
        require(not q.is_symlink(),'symlink refused')
    return p
def read(p,digest=None):
    b=named(p).read_bytes()
    if digest is not None: require(sha(b)==digest,'source digest '+Path(p).name)
    return b
def converted(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,(set,tuple)):return sorted(v)
    if isinstance(v,Path):return str(v)
    raise TypeError(str(type(v)))
def dump(fn,d,allow_same=True):
    require(re.fullmatch(r'[A-Za-z0-9_-]+\.json',fn) and d.get('tag')==TAG,'output')
    p=named(W/fn)
    b=(json.dumps(d,allow_nan=False,ensure_ascii=False,default=converted,sort_keys=True,indent=1)+'\n').encode()
    if p.exists():
        require(allow_same and read(p)==b,'refuse overwrite '+fn)
    else:
        with p.open('xb') as f:
            os.fchmod(f.fileno(),0o600)
            require(f.write(b)==len(b),'write')
            f.flush()
            os.fsync(f.fileno())
    require(read(p)==b,'readback')
    print(fn,len(b),sha(b),flush=True)
    return sha(b)
def panel():
    read(W/'PKG1_PREREG_CONTRACT.md',CONTRACT)
    p=list(map(json.loads,read(S/'inner30_panel.jsonl',PANEL).splitlines()))
    require(len(p)==30==len({i['pdb_id']for i in p}) and len({i['inner_val_v3_comp_id']for i in p})==29,'panel')
    require(all(re.fullmatch('[0-9][a-z0-9]{3}',r['pdb_id']) and r['status']=='ok' and r['inner_val_v3_split']=='inner_train' and r['window'] in 'ABC' and '1900-01-01'<=r['release_date']<='2025-06-30' for r in p),'eligibility')
    return {r['pdb_id']:r for r in p}
def pooltable(pool,pan):
    root,h=FROZEN[pool]
    t=json.loads(read(root/(pool+'_eval.json'),h))['records']
    require(len(t)==30 and {i['pdb_id'] for i in t}==pan.keys(),'panel mismatch')
    for r in t:
        row=pan[r['pdb_id']]
        require(r['split']=='inner_train'and r['comp_id']==row['inner_val_v3_comp_id'] and all(r[k]==row[k] for k in ['release_date','domain','n_atoms','n_tokens'])and r['n_sample']==len(r['samples'])==10 and 0<=r['top1_idx']<10 and r['top1']==r['samples'][r['top1_idx']],'pool metadata')
    return {q['pdb_id']:q for q in t}
def predictions(pool,r):
    p=FROZEN[pool][0]/'predictions'/pool/(r['pdb_id']+'.npz')
    require(p==Path(r['pred_npz']),'prediction path')
    with np.load(io.BytesIO(read(p,r['pred_npz_sha256'])),allow_pickle=False)as f:
        x=f['pred_coords']
    require(x.shape==(10,r['n_atoms'],3)and x.dtype==np.dtype('<f4') and np.isfinite(x).all(),'prediction tensor')
    return x
class Record:
    def __new__(cls,*args):return object.__new__(cls)
class MetaReader(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n) in [('biotite.structure','AtomArray'),('biotite.structure.bonds','BondList'),('protenix.data.tokenizer','TokenArray'),('protenix.data.tokenizer','Token')]:return Record
        if m.replace('._core','.core') in ('numpy.core.multiarray','numpy.core.numeric')and n in ['scalar','_reconstruct','_frombuffer']:
            return getattr(getattr(getattr(np,'_core',None) or getattr(np,'core'),m.split('.')[-1]),n)
        if m=='numpy'and n in ('ndarray','dtype'):return getattr(np,n)
        if m=='builtins' and n in ('slice','set','list','dict'):return getattr(__import__('builtins'),n)
        if m=='collections' and n=='defaultdict':return defaultdict
        raise ValueError('unregistered object '+str((m,n)))
def bio(row,pin):
    p=Path(row['bioassembly_pkl'])
    require(p.parent in CACHES and p.name==row['pdb_id']+'.pkl.gz' and re.fullmatch('[0-9a-f]{64}',pin),'assembly path')
    z=MetaReader(io.BytesIO(gzip.decompress(read(p,pin)))).load()
    a=z['atom_array']
    require(str(z['release_date'])==row['release_date'] and z['pdb_id'].lower()==row['pdb_id'] and a._coord.shape==(row['n_atoms'],3),'atom/date mismatch')
    return a

PINS='b8516c4e32add9bd6ea7e209984eef67d31e0e03506409cc49673d85d4e02178'
def refs():
    return json.loads(read(W/'input_pins.json',PINS))['targets']
def lengths(x,ij):
    v=x[ij[:,0]]-x[ij[:,1]]
    return np.sqrt(np.einsum('ij,ij->i',v,v))
def vnorm(x):return np.sqrt(np.sum(x*x,axis=-1))
def pack(a,w=2):return np.array(a,dtype=np.int32).reshape(-1,w)
def volume(x,quads,unit=False):
    a,b,c,d=x[quads].transpose(1,0,2)
    s=np.cross(b-a,c-a)
    if unit:
        n=vnorm(s)
        s=s/np.maximum(n[:,None],1e-15)
    return np.einsum('ij,ij->i',s,d-a)
def maxabs(v):return float(np.max(np.abs(v),initial=0.))
def rms(v):return float(np.sqrt(np.mean(v*v)))if len(v) else None
def report_length(v,lo,hi):
    return dict(n=len(v),min=float(v.min())if len(v)else None,max=float(v.max())if len(v)else None,
                bad=int(np.count_nonzero((v<lo)|(v>hi))))
def summary(xx):
    xx=[float(v)for v in xx if v is not None and np.isfinite(v)]
    if not xx:return {'n':0}
    return dict(n=len(xx),mean=statistics.mean(xx),min=min(xx),median=statistics.median(xx),p95=float(np.quantile(xx,.95)),max=max(xx))
def checked(x,shape):
    require(x.shape==shape and x.dtype==np.dtype('<f4') and np.isfinite(x).all() and maxabs(x)<1e6,'coords')
    return np.ascontiguousarray(x)
def byte_diff(x,y):return np.any(x.view(np.uint32)!=y.view(np.uint32),axis=-1)
def angle_fit(x,y,align,evals):
    if len(align)<3 or len(evals)==0:return None
    a=x[align].mean(axis=0)
    b=y[align].mean(axis=0)
    cross=(x[align]-a).T@(y[align]-b)
    u,s,vt=np.linalg.svd(cross)
    if s[1]<=1e-8:return None
    if np.linalg.det(u@vt)<0:u[:,-1]*=-1
    return rms(vnorm((x[evals]-a)@(u@vt)+b-y[evals]))
def contacts(x,idx,cut):
    return idx[cKDTree(x[idx]).query_pairs(cut,output_type='ndarray')] if len(idx)>1 else pack([])
def pair_id(ij,n):return ij[:,0]*np.int64(n)+ij[:,1]
# Explicit sidechain eligibility and plane definitions from RNA-Pro e22f56d protein.py.
SIDE={r[0]:set(r[1:]) for r in map(str.split,[
 'ARG CG CD NE CZ NH1 NH2','ASN CG OD1 ND2','ASP CG OD1 OD2','GLN CG CD OE1 NE2','GLU CG CD OE1 OE2',
 'HIS CG ND1 CE1 NE2 CD2','ILE CG1 CD1 CG2','LEU CG CD1 CD2','LYS CG CD CE NZ','MET CG SD CE',
 'PHE CG CD1 CE1 CZ CE2 CD2','SER OG','THR OG1 CG2','TRP CG CD1 NE1 CE2 CD2 CE3 CZ3 CH2 CZ2',
 'TYR CG CD1 CE1 CZ CE2 CD2 OH','VAL CG1 CG2'])}
PLANES={r[0]:r[1:] for r in map(str.split,[
 'PHE CG CE1 CE2 CD1 CZ CD2 CB','TYR CG CE1 CE2 CD1 CZ CD2 OH CB','TRP CG NE1 CZ3 CD1 CE2 CD2 CE3 CH2 CZ2 CB',
 'HIS CG CE1 NE2 CD2 ND1 CB','ARG NE NH1 NH2 CZ','ASN CB OD1 ND2 CG','ASP CB OD1 OD2 CG','GLN CG OE1 NE2 CD','GLU CG OE1 OE2 CD'])}
def hard_limit(d,lo,hi,ra,rb,same,eps=1e-6):
    rad=np.where(same,0.,ra+rb)
    return ((d+rad)<np.asarray(lo)-eps)|((d-rad)>np.asarray(hi)+eps)

class Graph:
    def __init__(self,a):
        b=a._annot
        self.nt=n=len(b['atom_name'])
        self.nm=nm=np.array(b['atom_name'],str)
        self.uid=uid=np.array(b['ref_space_uid'],int)
        self.ch=ch=np.asarray(b['asym_id_int'],int)
        self.element=el=np.char.upper(b['element'])
        self.heavy=heavy=~np.isin(el,('H','D'))
        self.ix=np.flatnonzero(heavy)
        self.rna=rn=(b['mol_type']=='rna')&heavy
        self.pro=pr=(b['mol_type']=='protein')&heavy
        self.bb=pr&np.isin(nm,['N','CA','C','O','OXT','CB'])
        self.entity=np.where(rn,0,np.where(pr,1,2))
        self.np=n*n
        e=np.asarray(a._bonds._bonds,dtype=np.int64)
        require(e.ndim==2 and e.shape[1]==3 and (e[:,:2]>=0).all()and (e[:,:2]<n).all()and set(e[:,2])<={0,1,2,3,4,5,6,7,8,9},'bond topology')
        pairs=np.sort(e[(e[:,2]!=8)&heavy[e[:,0]]&heavy[e[:,1]],:2],axis=1)
        self.edges=pairs=np.unique(pairs,axis=0)
        require((pairs[:,0]!=pairs[:,1]).all(),'self bond')
        self.bid=pair_id(pairs,n)
        i,j=pairs.T
        self.r_bond=rr=rn[i]&rn[j]
        self.p_bond=pp=pr[i]&pr[j]
        self.ss=pp&(nm[i]=='SG')&(nm[j]=='SG')
        self.cross=~(pp|rr)&(rn[i]|rn[j]|pr[i]|pr[j])
        self.chainrna=np.asarray(b['is_rna'],bool)&heavy
        self.link=ll=self.chainrna[i]&self.chainrna[j]&(ch[i]==ch[j])&(((nm[i]=="O3'")&(nm[j]=='P'))|((nm[j]=="O3'")&(nm[i]=='P')))
        self.lo=np.select([ll,self.ss,pp],[1.52,1.90,1.10],default=1.)
        self.hi=np.select([ll,self.ss],[1.70,2.20],default=2.)
        self.nei=nb=defaultdict(set)
        for l,r in pairs.tolist():
            nb[l].add(r)
            nb[r].add(l)
        residues=defaultdict(dict)
        for j in np.flatnonzero(rn|pr):
            m=residues[uid[j]]
            require(nm[j]not in m,'duplicate atom')
            m[str(nm[j])]=int(j)
        self.missing=self.linkmiss=0
        self.ordinal=np.full(n,-1,int)
        self.c1chains=defaultdict(list)
        sugars=[]
        plane=[]
        chi=[]
        self.side=np.zeros(n,bool)
        self.sideres=[]
        prev={}
        for rid,m in residues.items():
            j=next(iter(m.values()))
            name=str(b['res_name'][j])
            chain=int(ch[j])
            if rn[j]:
                self.ordinal[list(m.values())]=len(self.c1chains[chain])
                if chain in prev and int(b['res_id'][j])==prev[chain][0]+1:
                    old=prev[chain][1]
                    if "O3'"not in old or 'P'not in m or m['P']not in nb[old["O3'"]]:self.linkmiss+=1
                prev[chain]=(int(b['res_id'][j]),m)
                if "C1'"not in m:self.missing+=4;continue
                self.c1chains[chain].append(m["C1'"])
                nn=[k for k in ['N9','N1']if k in m and m[k]in nb[m["C1'"]]]
                for u,names in enumerate([("C1'","O4'","C2'",nn[0]if len(nn)==1 else '?'),("C2'","C1'","C3'","O2'"),("C3'","C2'","C4'","O3'"),("C4'","C3'","C5'","O4'")]):
                    if set(names)<=m.keys():sugars.append([m[k]for k in names]+[u])
                    else:self.missing+=1
            if pr[j]and name in SIDE:
                required=SIDE[name]|{'N','CA','C','O','CB'}
                if set(m)-{'OXT'}!=required or any(el[m[k]]!=k[0]for k in required):continue
                ids=[m[v]for v in sorted(SIDE[name])]
                if any(uid[z]!=rid for v in ids for z in nb[v]):continue
                self.side[ids]=True
                ed=[(h,z)for h in ids for z in nb[h]if (h<z or z==m['CB'])]
                self.sideres.append((ids,pack(ed)))
                if name in ('ILE','THR'):chi.append([m[k]for k in ('CB','CA','CG1'if name=='ILE'else'OG1','CG2')])
                if name in PLANES:
                    loc=[m[k]for k in PLANES[name]]
                    plane.extend([*loc[:3],k]for k in loc[3:])
        self.su=pack(sugars,5)
        self.pl=pack(plane,4)
        self.chi=pack(chi,4)
        self.c1=np.array([v for chain in self.c1chains.values()for v in chain],int)
        self.missing+=int(not len(self.c1))
        # Undirected fixed topology only, with no geometry-derived extra bonds.
        self.far=self.long(self.c1)
        self.frozen_pairs=np.flatnonzero(self.r_bond|self.link|self.p_bond)
        self.excl=set(self.bid.tolist())
    def long(self,ii):
        pairs=ii[np.stack(np.triu_indices(len(ii),k=1),axis=1)]
        i,j=pairs.T
        return pairs[(self.ch[i]!=self.ch[j])|(np.abs(self.ordinal[i]-self.ordinal[j])>=12)]
    def clashes(self,x):
        pairs=contacts(x,self.ix,2.)
        dist=lengths(x,pairs)
        mask=(dist<2.)&~np.isin(pair_id(pairs,self.nt),self.bid)
        return pairs[mask],dist[mask]
    def masks(self,x):
        narrow=np.zeros(self.nt,bool)
        aa=self.side.copy()
        for ids,e in self.sideres:
            d=lengths(x,e)
            if (d<1.10).any()or (d>2.).any()or len(e)==0:aa[ids]=False
        if aa.any() and self.rna.any():
            pi=np.flatnonzero(self.pro)
            ri=np.flatnonzero(self.rna)
            close=cKDTree(x[pi]).query(x[ri])[0]<2.10
            hot=self.rna&np.isin(self.uid,self.uid[ri[close]])
            if hot.any():
                idx=np.flatnonzero(aa)
                narrow[idx]=cKDTree(x[hot]).query(x[idx])[0]<3.50
        return narrow,aa

    def raw_geom(self,x):
        xy,d=self.clashes(x)
        p,q=xy.T
        cat=self.entity[p]+self.entity[q]
        pp=self.pro[p]&self.pro[q]
        b=lengths(x,self.edges)
        rr=(b<self.lo)|(b>self.hi)
        link=b[self.link]
        v=volume(x,self.su[:,:4])
        sv=v*np.array([1,-1,-1,-1])[self.su[:,4]]
        counts=np.bincount(self.su[sv<.35,4],minlength=4)
        rn_bad=(self.rna[p]|self.rna[q])
        rgb=(int(rn_bad.sum())+int(rr[self.r_bond|self.link].sum())+int(counts.sum())+self.missing+self.linkmiss)==0
        ok=rgb and len(d)==0 and not rr[self.p_bond].any()
        ret=dict(clashes=len(d),c15=int((d<1.50).sum()),rr=int((cat==0).sum()),rp=int((cat==1).sum()),pp=int(pp.sum()),
            other=int(((cat>1)&~pp).sum()),rna_any=int(rn_bad.sum()),min_clash=float(d.min())if len(d)else None,
            link=report_length(link,1.52,1.70),link_broad=report_length(link,1.30,2.),link_gt25=int((link>2.5).sum()),
            link_gt3=int((link>3).sum()),missing_link=self.linkmiss,
            rna_bond=report_length(b[self.r_bond&~self.link],1.,2.),protein_bond=report_length(b[self.p_bond&~self.ss],1.1,2.),
            ss=report_length(b[self.ss],1.9,2.2),other_bond=report_length(b[~(self.r_bond|self.p_bond)],1.,2.),
            centers_bad=counts.tolist(),missing_center=self.missing,wrong_sign=int((sv<=0).sum()),min_volume=float(sv.min())if len(sv)else None,
            ri_gate=bool(rgb),pp_gate=bool(not pp.any()and not rr[self.p_bond].any()),G=bool(ok))
        return ret,xy,d,b,rr,v
    def certificates(self,x,base,masks):
        out={}
        _,xy,ds,bb,_,_=base
        for label,mask,cap in zip(['A','B'],masks,[.3499,.35]):
            r=np.where(self.rna,1.48,np.where(mask,cap,0.))
            i,j=xy.T
            unsat=hard_limit(ds,2.,np.inf,r[i],r[j],False)
            i,j=self.edges.T
            bad=hard_limit(bb,self.lo,self.hi,r[i],r[j],False)&(self.p_bond|self.r_bond|self.link)
            ev=[['nb',int(i),int(j),float(d),float(r[i]+r[j])] for (i,j),d in zip(xy[unsat],ds[unsat])]
            ev.extend(['bond',int(i),int(j),float(d),float(r[i]+r[j])] for (i,j),d in zip(self.edges[bad],bb[bad]))
            pp_n=sum(bool(self.pro[i]and self.pro[j]) for _,i,j,_,_ in ev)
            out[label]=dict(dead=bool(ev),n=len(ev),pp=pp_n,moving=int(mask.sum()),edges=ev)
        return out
    def delta(self,x,raw,task,arm,original=None):
        require(task in ('P1-A','P1-B','P2-A','P2-B'),'task')
        p2=task.startswith('P2')
        x=checked(x,raw.shape)
        raw=checked(raw,x.shape)
        changed=byte_diff(x,raw)
        y,z=x.astype(float),raw.astype(float)
        old,oldp,_,b0,oldbad,v0=original or self.raw_geom(z)
        g,xy,_,b,bad,v=self.raw_geom(y)
        narrow=arm=='A'
        pm=self.masks(z)[0 if narrow else 1] if task=='P2-A' else np.zeros_like(self.pro)
        delta=vnorm(y-z)
        unmoved=~(self.rna|pm)
        newcl=set(pair_id(xy,self.nt).tolist())-set(pair_id(oldp,self.nt).tolist())
        active=self.p_bond&(changed[self.edges[:,0]]|changed[self.edges[:,1]])
        dc=maxabs((b-b0)[self.cross])
        pb=maxabs((b-b0)[active])
        side=changed&self.pro
        ch=self.chi[np.any(side[self.chi],axis=1)]
        planes=self.pl[np.any(side[self.pl],axis=1)]
        u,u0=volume(y,ch),volume(z,ch)
        perr=maxabs(volume(y,planes,True)-volume(z,planes,True))
        badsign=int(np.sum((u*u0<=0.)|(np.abs(u)<.35)))
        ld=lengths(y,self.far)-lengths(z,self.far)
        nbb=int(np.sum(changed&self.bb))
        flips=int(np.sum(v*v0<=0))
        drift=dict(new_clashes=len(newcl),new_bad_bonds=int(np.sum(bad&~oldbad&(self.p_bond|self.r_bond|self.link))),
                sugar_flips=flips,bb_cb_byte_changes=nbb,bb_cb_max=maxabs(delta[self.bb]),protein_max=maxabs(delta[self.pro]),
                frozen_changes=int((unmoved&changed).sum()),rna_max=maxabs(delta[self.rna]),p_bond_delta=pb,
                cross_delta=dc,plane_delta=perr,side_stereo=badsign,long_rms=rms(ld),long_max=maxabs(ld),
                identical=not changed.any(),ri_lost=bool(old['ri_gate'] and not g['ri_gate']),pp_lost=bool(old['pp_gate']and not g['pp_gate']))
        simple=not (flips or nbb or drift['frozen_changes'] or badsign or dc>.045 or pb>.045 or perr>.045)
        if p2:
            simple=bool(simple and drift['rna_max']<=1.48 and drift['protein_max']<=(.3499 if narrow else .35))
        if task=='P2-B':
            simple=bool(simple and len(ld)>0 and rms(ld)<=.1 and maxabs(ld)<=.5)
        drift['permission']=bool(simple)
        drift['geometry_regression']=bool(not simple or (old['G'] and not g['G']) or (p2 and (newcl or drift['new_bad_bonds'] or drift['ri_lost'] or drift['pp_lost'] or sum(g['centers_bad'])>sum(old['centers_bad']))))
        g['G']=bool(g['G']and simple)
        return g,drift

def lddt_values(d):
    z=np.abs(d)
    return ((z<.5).astype(np.int8)+(z<1.)+(z<2.)+(z<4.))*.25
class Ref:
    def __init__(self,a,g):
        self.g=g
        self.truth=t=np.array(a._coord,float)
        self.obs=obs=g.heavy&np.asarray(a._annot['is_resolved'],bool)&np.isfinite(t).all(axis=1)
        rr=np.flatnonzero(g.rna&obs)
        pp=np.flatnonzero(g.pro&obs)
        c=g.c1[obs[g.c1]]
        self.c=c
        self.far=g.long(c)
        self.grid=[]
        for ch,ids in g.c1chains.items():
            for k,seg in enumerate(np.array_split(np.array(ids,int),max(1,math.ceil(len(ids)/16)))):
                target=seg[obs[seg]]
                other=np.setdiff1d(c,target)
                self.grid.append((target,other))
        pairs=contacts(t,rr,30.)
        self.rr=self.pairs(t,pairs,30.)
        self.cc=self.pairs(t,contacts(t,c,30.),30.)
        if len(pp) and len(rr):
            cross=cKDTree(t[rr]).sparse_distance_matrix(cKDTree(t[pp]),15.,output_type='coo_matrix')
            ip=np.column_stack([rr[cross.row],pp[cross.col]])
        else:ip=pack([])
        self.ip=self.pairs(t,ip,15.)
        self.sameres=g.uid[self.rr[0][:,0]]==g.uid[self.rr[0][:,1]]
        self.rfd=lengths(t,self.far)
        self.legacy=None
        if np.any(g.rna!=g.chainrna):
            ir=np.flatnonzero(g.chainrna&obs)
            ic=np.flatnonzero(g.chainrna&obs&(g.nm=="C1'"))
            if len(pp):
                cross=cKDTree(t[ir]).sparse_distance_matrix(cKDTree(t[pp]),15.,output_type='coo_matrix')
                ip=np.column_stack([ir[cross.row],pp[cross.col]])
            else:ip=pack([])
            self.legacy=(self.pairs(t,contacts(t,ir,30.),30.),self.pairs(t,contacts(t,ic,30.),30.),self.pairs(t,ip,15.))
    @staticmethod
    def pairs(t,ij,cut):
        ds=lengths(t,ij)
        m=ds<cut
        return ij[m].astype(np.int32),ds[m]
    def score(self,x):
        x=x.astype(float)
        t=self.truth
        def metric(v,same=None):
            ii,ref=v
            if not len(ii):return (None,None,None)
            su=np.zeros(len(t));cnt=np.bincount(ii.ravel(),minlength=len(t))
            tot=inter=0.
            for start in range(0,len(ii),100000):
                sl=slice(start,start+100000)
                w=lddt_values(lengths(x,ii[sl])-ref[sl])
                tot+=float(w.sum())
                su+=np.bincount(ii[sl,0],weights=w,minlength=len(t))+np.bincount(ii[sl,1],weights=w,minlength=len(t))
                if same is not None:inter+=float(w[~same[sl]].sum())
            n=int((~same).sum()) if same is not None else 0
            return tot/len(ii),(inter/n if n else None),float(np.mean(su[cnt>0]/cnt[cnt>0]))
        rna,inter,ra=metric(self.rr,self.sameres)
        c1,_,ca=metric(self.cc)
        interface,_,ia=metric(self.ip)
        if self.legacy is not None:ra,ca,ia=[metric(p)[2]for p in self.legacy]
        seg=[angle_fit(x,t,idx,idx) if len(idx)>=4 else None for idx,_ in self.grid]
        remote=[angle_fit(x,t,other,idx) if len(idx)>=4 else None for idx,other in self.grid]
        return dict(rna_lddt=rna,rna_interres_lddt=inter,legacy=dict(rna_lddt=ra,c1_lddt=ca,iface_lddt=ia),c1_lddt=c1,iface_lddt15=interface,
                    c1_rmsd=angle_fit(x,t,self.c,self.c),long_drms=rms(lengths(x,self.far)-self.rfd),
                    segment_rmsd=seg,remote_rmsd_by_segment=remote,
                    remote_rmsd=statistics.mean(remote)if len(remote)>=2 and None not in remote and None not in seg else None)
def potential(scores,key):
    x=[[np.nan if z is None else z for z in v[key]]for v in scores]
    u=np.array(x,float)
    if u.shape[1]<2 or not np.isfinite(u).all():return dict(eligible=False,reason='insufficient_fixed_regions')
    a=np.min(np.sqrt(np.mean(u*u,axis=1)))
    b=np.sqrt(np.mean(np.min(u*u,axis=0)))
    chosen=np.argmin(u,axis=0).tolist()
    return dict(eligible=bool(a-b>=.20 and len(set(chosen))>=2),gain=float(a-b),whole_best=float(a),ideal=float(b),distinct_donors=len(set(chosen)))
def no_loss(metric,base,key,tol=.005):
    return base[key] is None or (metric[key] is not None and metric[key]>=base[key]-tol)
def oracle(scores):
    require(len(scores)==10 and all(i['rna_lddt']is not None for i in scores),'pool must be complete')
    return max(range(10),key=lambda j:scores[j]['rna_lddt'])

def rowstats(slots):
    s=[x['score']for x in slots]
    g=[x['geo']for x in slots]
    res={'n':len(slots),'G':sum(x['G']for x in g),'ri_gate':sum(x['ri_gate']for x in g),'pp_gate':sum(x['pp_gate']for x in g)}
    for key in ('clashes','c15','pp','rp','rr','other','rna_any','wrong_sign','link_gt25','link_gt3','missing_link'):
        v=[x[key]for x in g]
        res[key]=dict(summary(v),affected=sum(i>0 for i in v),total=sum(v))
    for key in ('link','link_broad','rna_bond','protein_bond','ss'):
        v=[x[key]['bad']for x in g]
        res[key]=dict(summary(v),affected=sum(i>0 for i in v),total=sum(v),checked=sum(x[key]['n']for x in g))
    for key in ('rna_lddt','rna_interres_lddt','c1_lddt','iface_lddt15','remote_rmsd','c1_rmsd','long_drms'):
        res[key]=summary(x[key]for x in s)
    for key in ('A','B'):
        cs=[x['certificate'][key]for x in slots if 'certificate' in x]
        if cs:
            h=sum(c['dead']for c in cs)
            res['certificate_'+key]=dict(n=len(cs),h=h,U=len(cs)-h,pp_proven=sum(c['pp']>0 for c in cs),witness_count=sum(c['n']for c in cs))
    return res
def group_records(r,pan):
    records={}
    for label in ['ALL','RNP','RNA','RNA_single','RNA_multi','MIXED']:
        ids=[k for k,v in pan.items()if label in ('ALL',v['domain'])or (v['domain']=='RNA'and label==('RNA_single'if v['n_rna_chains']==1 else 'RNA_multi'))]
        t=[r[k] for k in ids]
        records[label]=dict(targets=len(t),components=len({pan[k]['inner_val_v3_comp_id'] for k in ids}),
                slots=rowstats([u for rec in t for u in rec['slots']]),top=rowstats([rec['slots'][rec['top1']]for rec in t]),
                at_least_one_G=sum(any(u['geo']['G']for u in rec['slots'])for rec in t),
                local_eligible=sum(rec['local']['eligible']for rec in t),
                remote_eligible=sum(rec['remote']['eligible']for rec in t))
    return records
def count_legacy(d,rr,slot):
    for key,val in d.items():
        old=rr['samples'][slot].get(key)
        if val is not None and old is not None:
            yield key,abs(val-float(old))
def baseline():
    pan=panel()
    pins=refs()
    tables={p:pooltable(p,pan) for p in FROZEN}
    records={p:{} for p in tables}
    legacy=defaultdict(list)
    seen=Counter()
    for k,meta in pan.items():
        a=bio(meta,pins[k]['assembly'])
        g=Graph(a)
        ref=Ref(a,g)
        require(not g.linkmiss and g.missing==0,'topology QA '+k)
        for pool,table in tables.items():
            rr=table[k]
            x=predictions(pool,rr)
            scores=[];slots=[]
            with_cert=pool==BASE and meta['domain']=='RNP'
            for j,y in enumerate(x):
                yf=y.astype(float)
                base=g.raw_geom(yf)
                score=ref.score(y)
                scores.append(score)
                for nm,d in count_legacy(score['legacy'],rr,j):legacy[nm].append(d)
                entry=dict(slot=j,score=score,geo=base[0],xyz_sha=sha(y.tobytes()))
                if with_cert:entry['certificate']=g.certificates(yf,base,g.masks(yf))
                if pool==BASE and j==rr['top1_idx']:
                    zz,dd=g.delta(y,y,'P2-A','A',base)
                    require(zz==base[0]and dd['permission']and dd['identical'] and not dd['geometry_regression'],'identity QA')
                    seen['identical']+=1
                slots.append(entry)
            win=oracle(scores)
            records[pool][k]=dict(slots=slots,oracle=win,oracle_G=max((i for i,v in enumerate(slots)if v['geo']['G']),key=lambda j:scores[j]['rna_lddt'],default=None),
                top1=rr['top1_idx'],local=potential(scores,'segment_rmsd'),remote=potential(scores,'remote_rmsd_by_segment'),
                resolved_pairs=dict(rna=len(ref.rr[0]),c1=len(ref.cc[0]),interface=len(ref.ip[0])),sha256=rr['pred_npz_sha256'])
        print('historical assembly audited',len(records[BASE]),'of 30',flush=True)
    qa={k:dict(summary(v),above_1e_5=sum(x>1.e-5 for x in v))for k,v in legacy.items()}
    print('historical check',qa,flush=True)
    require(seen['identical']==30 and len(legacy['rna_lddt'])==1200 and len(legacy['c1_lddt'])==1200,'missing accuracy checks')
    digest=dump('baseline_private.json',dict(tag=TAG,contract=CONTRACT,pins=PINS,restriction='Truth-side only. Never supply to proposer or ranker.',data=records))
    groups={pool:group_records(v,pan) for pool,v in records.items()}
    return dump('baseline_summary.json',dict(tag=TAG,contract=CONTRACT,pins=PINS,detail=digest,legacy_absolute_difference=qa,
        identity_n=seen['identical'],groups=groups,legacy_note='Legacy validation uses per-atom means and chain-level RNA status. Package primary measures pair means and mol_type, all predicted heavy atoms for geometry.'))

TRUTH_PIN='6bfe27688ef7da99676619e2b3ef06d29f7d34a63eb66635c20e7fb01be3b751'
SUMMARY_PIN='62ad9a5bd3d6f618221bf9d20151a288a5fe563da6a26833bc894bd928fc5d68'
def proof_path(rel,suffix):
    p=Path(rel)
    if p.is_absolute():p=p.relative_to(K)
    require(p.parts and p.parts[0] in {'runs','codex_E2','codex_E1','leader_E'} and '..'not in p.parts and p.suffix==suffix,'manifest containment')
    return named(K/p)
def unique_object(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,'duplicate json key')
        out[k]=v
    return out
def jsonload(b):return json.loads(b,object_pairs_hook=unique_object,parse_constant=lambda z:require(False,'NaN in input'))
def ishash(s):return isinstance(s,str)and bool(re.fullmatch('[0-9a-f]{64}',s))
def manifest_groups(doc,pan):
    require(doc.get('tag')==TAG and isinstance(doc.get('rows'),list),'manifest label')
    data=defaultdict(dict)
    def group(row):
        task=row['task'];pool=row['pool']
        require(task in ('P1-A','P1-B','P2-A','P2-B')and pool in FROZEN,'unregistered data')
        g=(task,pool,row.get('host','archived'),str(row.get('pack','0')),row.get('stage','cpu'),row['arm'])
        require(all(isinstance(h,str)and re.fullmatch('[a-zA-Z0-9_.+-]{1,96}',h)for h in g),'bad group')
        return g
    for entry in doc.get('plan',[]):data[group(entry)]
    for row in doc['rows']:
        g=group(row)
        pid=row['pdb_id'];j=row['slot']
        require(pid in pan and type(j)is int and 0<=j<10,'unplanned slot')
        require((pid,j)not in data[g],'duplicate slot')
        require(g[0].startswith('P1')or pan[pid]['domain']==('RNP'if g[0]=='P2-A'else'RNA'),'domain')
        data[g][pid,j]=row
    require(data,'no plan')
    return data

def load_candidate(row,g,pid,slot,cache):
    task,pool,host,pack,stage,arm=g
    path=proof_path(row['path'],'.npz')
    digest=row['sha256']
    require(ishash(digest),'missing coordinate pin')
    if (path,digest)not in cache:
        require(path.stat().st_size<100_000_000,'batch size')
        raw=read(path,digest)
        with zipfile.ZipFile(io.BytesIO(raw))as f:
            require(len(set(f.namelist()))==len(f.namelist())and sum(t.file_size for t in f.infolist())<200_000_000,'archive size')
        with np.load(io.BytesIO(raw),allow_pickle=False)as z:
            key=[k for k in ('pred_coords','coords')if k in z]
            require(len(key)==1 and ('tag'not in z or str(z['tag'])==TAG),'coordinate schema')
            a=z[key[0]]
            require(a.ndim in (2,3) and a.dtype==np.dtype('<f4'),'rank or dtype')
            cache[path,digest]=a[None]if a.ndim==2 else a
    idx=row.get('index',0)
    arr=cache[path,digest]
    require(type(idx)is int and 0<=idx<len(arr),'unplanned index')
    y=arr[idx]
    if task=='P1-A'and 'details_path'in row:
        p=proof_path(row['details_path'],'.json')
        h=row['details_sha256']
        require(ishash(h),'receipt digest')
        if (p,h)not in cache:cache[p,h]=jsonload(read(p,h))
        d=cache[p,h]
        require(d['tag']==TAG and d['source']['pool']==pool and d['source']['pdb_id']==pid,'receipt origin')
        require(d['outputs'][arm]['sha256']==digest and d['outputs'][arm]['path']==row['path'],'receipt payload')
        line=d['arms'][arm][slot]
        require(line['sha256']==sha(y.tobytes()) and line['slot']==slot and
                line['parent']==row.get('parent',slot) and line['stage']==row['generation_stage'] and
                line['node_donors']==row['node_donors'] and line['tree_edge_donors']==row['tree_edge_donors']and
                line['independent_cycles']==row['n_independent_cycles'] and line['fallback']==row.get('fallback',False) and
                d['eligible']==row.get('eligible',True)and d['blocks']==row['blocks'],'receipt row mismatch')
    return y

def score_candidate(row,group,ctx,j):
    g,ref,old,raw,rec,cache,far,c1pair=ctx
    task,pool,_,_,stage,arm=group
    if task=='P1-A'and 'details_path'in row:
        p=proof_path(row['details_path'],'.json')
        h=row['details_sha256']
        require(ishash(h),'details pin')
        if (p,h)not in cache:cache[p,h]=jsonload(read(p,h))
        require(cache[p,h]['source']['input_sha256']==rec['sha256'],'receipt parent')
    par=row.get('parent',j)
    require(type(par)is int and 0<=par<10 and (task.startswith('P1')or par==j),'lineage')
    y=checked(load_candidate(row,group,row['pdb_id'],j,cache),raw[par].shape)
    require(all(type(row.get(n,False))is bool for n in ('fallback','selected','eligible')),'decision types')
    if 'seconds'in row:require(type(row['seconds'])in (int,float) and 0<=row['seconds']<1e10,'time')
    require(task.startswith('P1')or row.get('selected',j==rec['top1'])==(j==rec['top1']),'P2 rerank')
    if 'safety_slot'in row:
        require(row['safety_slot']==rec['top1'],'parent mismatch')
        if j==rec['top1']:require(y.tobytes()==raw[j].tobytes(),'top1 changed')
    if task=='P1-A' and stage=='cpu'and arm=='Arm0':require(raw[j].tobytes()==y.tobytes(),'parent control')
    geo,dr=g.delta(y,raw[par],task,arm,old[par])
    fallback=row.get('fallback',False)
    if fallback or row.get('generation_stage','candidate')not in ('candidate','accepted'):
        require(dr['identical'],'nonidentical fallback')
    parent=rec['slots'][par]['score']
    metric=parent if dr['identical']else ref.score(y)
    win=rec['slots'][rec['oracle']]['score']
    accurate=no_loss(metric,parent,'rna_lddt') and no_loss(metric,parent,'iface_lddt15')
    if row.get('eligible',True)is False:require(dr['identical'],'inactive drift')
    active=(not fallback)and row.get('eligible',True) and not dr['identical']
    P1=task.startswith('P1')
    ok=bool(geo['G']and (P1 or accurate))
    before=bool(old[par][0]['G'])
    selected=row.get('selected') if P1 else j==rec['top1']
    res=dict(slot=j,parent=par,valid=True,selected=selected,fallback=fallback,eligible=row.get('eligible',True),
             active=active,seconds=row.get('seconds'),xy_sha=sha(y.tobytes()),geo=geo,change=dr,score=metric,
             parent_G=before,accuracy_guard=accurate,deliver=ok,added=bool(ok and active and not before),
             lost=bool(before and not ok),Q=float(metric['rna_lddt']) if ok else 0.,
             regression=bool(dr['geometry_regression']or (before and not ok)or (not P1 and not accurate)),
             oracle=rec['oracle'],delta_oracle=metric['rna_lddt']-win['rna_lddt'],delta_parent=metric['rna_lddt']-parent['rna_lddt'])
    if P1:
        donors=row.get('node_donors',row.get('donors',[]))
        cycles=row.get('n_independent_cycles',0)
        require(type(cycles)is int and cycles>=0 and isinstance(donors,list)and all(type(i)is int and 0<=i<10 for i in donors),'donor proof')
        dist=lengths(y.astype(float),c1pair)
        closest=float(np.min(np.sqrt(np.mean((far-dist)**2,axis=1))))if len(dist)else 0.
        possible=bool(active and len(set(donors))>=2 and closest>.10)
        new=bool(possible and cycles>0)
        remote=bool(win['remote_rmsd']is not None and metric['remote_rmsd']is not None and metric['remote_rmsd']<=win['remote_rmsd']-.25
             and win['long_drms']is not None and metric['long_drms']is not None and metric['long_drms']<=win['long_drms'])
        over=bool(res['delta_oracle']>=.005 and no_loss(metric,win,'c1_lddt')and no_loss(metric,win,'iface_lddt15'))
        res.update(min_c1_internal_rms=closest,distinct_donors=len(set(donors)),cycles=cycles,
            remote_better=remote,novel=new,legal_novel=bool(new and ok),
            oracle_accuracy=over,over_raw_oracle=bool(over and remote and ok and new),
            diagnostic_over_without_cycle=bool(over and remote and ok and possible))
    return res

def group_report(rows,pan):
    counts=Counter()
    top=[]
    wins=set(); legal=set();added=set()
    summary_q=defaultdict(list)
    for pid,z in rows.items():
        sel=[i for i in z if i.get('selected')is True]
        comp=pan[pid]['inner_val_v3_comp_id']
        complete=len(sel)==1 and all(i.get('selected')is not None for i in z)
        if not complete:counts['not_ranked']+=1
        if complete:
            t=sel[0]
            top.append(dict(pdb=pid,slot=t['slot'],Q=t['Q'],deliver=t['deliver'],added=t['added'],lost=t['lost']))
            summary_q[comp].append(t['Q'])
        elif any(i.get('selected')is not None for i in z):summary_q[comp].append(0.)
        for v in z:
            counts['planned']+=1
            for k in ('valid','active','fallback','deliver','added','lost','regression','novel','legal_novel','over_raw_oracle','diagnostic_over_without_cycle'):
                counts[k]+=int(bool(v.get(k,False)))
            if v.get('added'):added.add(comp)
            if v.get('legal_novel'):legal.add(comp)
            if v.get('over_raw_oracle'):wins.add(comp)
    return dict(counts=counts,targets=len(rows),components=len({pan[pid]['inner_val_v3_comp_id']for pid in rows}),
             selected=top,top_pass=sum(t['deliver'] for t in top),top_net=sum(int(t['added'])-int(t['lost'])for t in top),
             Q_macro=statistics.mean(statistics.mean(v)for v in summary_q.values())if not counts['not_ranked']and summary_q else None,
             new_deliver_components=len(added),new_structure_components=len(legal),beyond_components=len(wins))

def evaluate(manifest,digest,name):
    require(ishash(digest),'must pin manifest')
    path=proof_path(manifest,'.json')
    doc=jsonload(read(path,digest))
    pan=panel();pins=refs()
    base=json.loads(read(W/'baseline_private.json',TRUTH_PIN))['data']
    plans=manifest_groups(doc,pan)
    tables={p:pooltable(p,pan) for p in {g[1]for g in plans}}
    if path==K/'runs/p1_x1_cpu/manifest.json':
        pre=jsonload(read(path.with_name('PRELOCK.json')))
        require(pre['tag']==TAG and pre['config_sha256']==doc['config_sha256']and pre['config']['code_sha256']==doc['code_sha256'],'frozen identity')
        require(ishash(doc['summary_sha256'])and ishash(doc['code_sha256']),'must pin source')
        read(K/'src/p1_x1_recombine.py',doc['code_sha256'])
        read(path.with_name('summary.json'),doc['summary_sha256'])
        require(set(plans)=={('P1-A',pool,'archived','0','cpu',arm)for pool in (BASE,'Hybrid_Split_S10')for arm in ('Arm0','Arm1','Arm2','Arm3')},'P1 groups')
    result={g:{}for g in plans}
    missing=0
    for pid,m in pan.items():
        tasks=[g for g in plans if g[0].startswith('P1')or m['domain']==('RNP'if g[0]=='P2-A'else'RNA')]
        if not tasks:continue
        a=bio(m,pins[pid]['assembly'])
        graph=Graph(a);ref=Ref(a,graph)
        c1=graph.c1
        dp=c1[np.stack(np.triu_indices(len(c1),k=1),axis=1)]
        for pool in sorted({g[1]for g in tasks}):
            rec=base[pool][pid];raw=predictions(pool,tables[pool][pid])
            require(rec['sha256']==pins[pid]['pools'][pool]['sha256'],'parent digest')
            old=[graph.raw_geom(x.astype(float))for x in raw]
            far=np.array([lengths(x.astype(float),dp)for x in raw])
            ctx=graph,ref,old,raw,rec,{},far,dp
            for group in [g for g in tasks if g[1]==pool]:
                result[group][pid]=rows=[]
                for j in range(10):
                    info=plans[group].get((pid,j))
                    try:
                        require(info is not None,'missing planned slot')
                        val=score_candidate(info,group,ctx,j)
                    except (ValueError,KeyError,TypeError,IndexError,OSError,EOFError,zipfile.BadZipFile,np.linalg.LinAlgError)as exc:
                        missing+=1
                        sel=info.get('selected') if info and group[0].startswith('P1')else (None if group[0].startswith('P1')else j==rec['top1'])
                        val=dict(slot=j,valid=False,reason=str(exc)[:140],deliver=False,Q=0.,regression=True,selected=sel,
                                 lost=bool(old[j][0]['G']),added=False)
                    rows.append(val)
    require(sha(read(path))==digest,'manifest changed')
    out={}
    for g,data in sorted(result.items()):
        stats=group_report(data,pan)
        if g[0]=='P2-B':
            stats['single']=group_report({k:v for k,v in data.items()if pan[k]['n_rna_chains']==1},pan)
        out['/'.join(g)]=dict(stats=stats,targets=data)
    dump(name,dict(tag=TAG,contract=CONTRACT,manifest_sha=digest,scorer_sha=sha(read(Path(__file__).resolve())),invalid=missing,
                host_go=False,groups=out,scope='Truth-side discovery only. No automatic GO. Missing ranking means no top-1 claim. Unverified budget, lineage, same-suffix pool, and TC require separate signoff.'))
    return 2 if missing else 0

def selftest_data():
    cases=[]
    for r in [0.,.1,.2,.25,.3,.35]:
        # Each case below has a direct interval witness. Equality never certifies a conflict.
        def trial(label,d,lo,hi,x,y,rigid,expected):
            result=bool(hard_limit(float(d),lo,hi,float(x),float(y),rigid))
            require(result==expected,'geometric bound '+label)
            cases.append(dict(label=label,d=d,lo=lo,hi=hi,radii=[x,y],rigid=rigid,dead=result,expected=expected))
        trial('frozen',1.99,2.,5.,0.,0.,False,True)
        trial('one-free-equality',2.-r,2.,5.,r,0.,False,False)
        trial('free-equality',2.-2*r,2.,5.,r,r,False,False)
        trial('short',2.-2*r-.01,2.,5.,r,r,False,True)
        trial('upper-equality',1.7+2*r,1.52,1.7,r,r,False,False)
        trial('long',1.7+2*r+.01,1.52,1.7,r,r,False,True)
        trial('same-body',1.999,2.,5.,r,r,True,True)
        trial('possible',2.+r/2,2.,5.,r,r,False,False)
    # Two opposite interval constraints are individually satisfiable, jointly impossible.
    require(not any(hard_limit(np.array([1.8,1.8]),2.,5.,.35,0.,False))and .2>-.2,'unknown joint')
    require(np.array_equal(lddt_values(np.array([0,.5,1.,2.,4.])),np.array([1.,.75,.5,.25,0.])),'strict thresholds')
    x=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    t=x@np.array([[0.,1,0],[-1.,0,0],[0,0,1.]])+3
    idx=np.arange(4)
    require(angle_fit(x,t,idx,idx)<1e-12 and angle_fit(x,-x,idx,idx)>.1,'proper rotation')
    require(volume(x,idx[None])[0]>0 and volume(-x,idx[None])[0]<0,'handedness')
    xx=x.astype('f4');y=xx.copy();y[0,1]=-0.
    require(byte_diff(xx,y).sum()==1,'signed zero')
    pa=panel();pins=refs();key=next(i for i,p in pa.items()if p['domain']=='RNP')
    a=bio(pa[key],pins[key]['assembly']);g=Graph(a)
    r=pooltable(BASE,pa)[key]
    raw=predictions(BASE,r)
    y=raw[0].copy()
    j=np.flatnonzero(g.bb)[0];y[j,0]=np.nextafter(y[j,0],np.float32(np.inf))
    geom,dd=g.delta(y,raw[0],'P2-A','B')
    require(not geom['G'] and not dd['permission']and dd['bb_cb_byte_changes']==1,'backbone byte')
    for task in ('P1-A','P1-B','P2-A','P2-B'):
        a1,b1=g.delta(raw[0],raw[0],task,'B')
        require(b1['identical'] and not b1['geometry_regression'],'unchanged control')
    y[0,0]=np.nan
    try:checked(y,raw[0].shape)
    except ValueError:pass
    else:raise RuntimeError('accepted nonfinite')
    u={'task':'P2-A','pdb_id':key,'pool':BASE,'arm':'B','slot':0}
    try:manifest_groups({'tag':TAG,'rows':[u,u]},pa)
    except ValueError:pass
    else:raise RuntimeError('duplicate accepted')
    for trial_path in ('../escape.npz','runs/../../skip.npz','/tmp/no.npz'):
        try:proof_path(trial_path,'.npz')
        except ValueError:continue
        raise RuntimeError('path bypass')
    return dict(tag=TAG,contract=CONTRACT,analytic=cases,analytic_pass=len(cases),other_tests='joint unknown, strict lDDT, proper rotation, mirror, signed zero, 1 ULP backbone, four identity routes, NaN, duplicate, containment',result='PASS')
def main():
    p=argparse.ArgumentParser(description=TAG)
    p.add_argument('cmd',choices=['selftest','baseline','score'])
    p.add_argument('--manifest')
    p.add_argument('--pin')
    p.add_argument('--out')
    q=p.parse_args()
    print(TAG,flush=True)
    if q.cmd=='selftest':dump(q.out or 'selftest.json',selftest_data())
    elif q.cmd=='baseline':baseline()
    else:
        require(q.manifest and q.pin and q.out,'supply --manifest --pin --out under audit contract')
        return evaluate(q.manifest,q.pin,q.out)
    return 0
if __name__=='__main__':sys.exit(main())
