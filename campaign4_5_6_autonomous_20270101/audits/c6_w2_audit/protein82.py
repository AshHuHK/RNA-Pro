"""Rebuild all heavy protein bonds from Amber residue templates. No hpolish imports."""
from base82 import *
from scipy.spatial import cKDTree
import xml.etree.ElementTree as ET
ff=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/boltz_design/lib/python3.10/site-packages/openmm/app/data/amber14/protein.ff14SB.xml')
chem=ET.parse(check(ff,'d9f9779c09d67cd5f8bc657692f174ffab14c469dfd06d560ac1899fa7e976b8')).getroot()
templates={r.get('name'):[(v.get('atomName1'),v.get('atomName2')) for v in r.findall('Bond') if not any(v.get(t).startswith('H') for t in ('atomName1','atomName2'))] for r in chem.findall('Residues/Residue')}
chi={'ILE':'CB CA CG1 CG2','THR':'CB CA OG1 CG2'}
planar={'ARG':'NE NH1 NH2 CZ','ASN':'CB OD1 ND2 CG','ASP':'CB OD1 OD2 CG','GLN':'CG OE1 NE2 CD','GLU':'CG OE1 OE2 CD','HIS':'CG CE1 NE2 CD2 ND1 CB','TRP':'CG NE1 CZ3 CD1 CE2 CD2 CE3 CH2 CZ2 CB','PHE':'CG CE1 CE2 CD1 CZ CD2 CB','TYR':'CG CE1 CE2 CD1 CZ CD2 CB OH'}
main={'N','CA','C','O','OXT','CB'}
def topology(raw):
    n=raw['prot'];keys=raw['keys'];prot=keys[:n];assert n and all(h=='p' for h,i,a in prot)
    names=raw['atoms']['label_comp_id'][:n];t={};res={};back=[];bb=[]
    for j,(h,i,a) in enumerate(prot):
        t.setdefault(i,{})[a]=j;res[i]=names[j]
        if a in main:back.append(j)
        if a in main-{'CB'}:bb.append(j)
    bonds=set();pchi=[];planes=[];movable=set()
    for i,m in t.items():
        c=res[i];z=templates['HID' if c=='HIS' else c]
        assert set(m)-{'OXT'}==set(itertools.chain(*z)),(c,m,z)
        for a,b in z:bonds.add(tuple(sorted([m[a],m[b]])))
        if 'OXT' in m:bonds.add(tuple(sorted([m['C'],m['OXT']])))
        if i>1:bonds.add((t[i-1]['C'],m['N']))
        if c in chi:pchi.append([m[a] for a in chi[c].split()])
        if c in planar:
            a,b,d,*vs=[m[v] for v in planar[c].split()]
            planes.extend([[a,b,d,v] for v in vs])
        if c not in ('CYS','PRO','GLY','ALA') and all(1.1<=np.linalg.norm(raw['xyz'][m[a]]-raw['xyz'][m[b]])<=2. for a,b in z if not {a,b}<=main):
            movable.update(j for a,j in m.items() if a not in main)
    x=raw['xyz'].astype(float);xt=x[:n];xr=x[n:]
    ri=[i for _,i,a in keys[n:]];tree=cKDTree(xt)
    hot={i for i,d in zip(ri,tree.query(xr)[0]) if d<2.10}
    if hot:
        near=cKDTree(xr[[i in hot for i in ri]]).query(xt)[0]
        allowed={j for j in movable if near[j]<3.5}
    else:allowed=set()
    return dict(back=back,bb=bb,bonds=bonds,pchi=pchi,planes=planes,allowed=allowed,hot=sorted(hot))
def contacts(x,bonds,cut):
    return cKDTree(x).query_pairs(np.nextafter(cut,0.))-bonds
def limit(q):return float(np.max(np.abs(q),initial=0.))
def inspect(raw,pose,top,mode):
    n=raw['prot'];a=raw['xyz'][:n];b=pose['xyz'][:n];x=a.astype(float);y=b.astype(float);keys=raw['keys']
    shift=np.linalg.norm(y-x,axis=1);moved=set(np.flatnonzero(shift>0).tolist());fixed=set(range(n))-top['allowed']
    beyond=moved-top['allowed'];bb=top['bb'];back=top['back'];fr=sorted(fixed)
    u=dict(p_moved=len(moved),p_max=limit(shift),bb_cb_max=limit(shift[back]),bb_max=limit(shift[bb]),outside_allowed=len(beyond),
       bb_cb_bits=eq(a[back],b[back]),fixed_bits=eq(a[fr],b[fr]),protein_bits=eq(a,b),eligible=len(top['allowed']),hot=len(top['hot']))
    details=dict(moved=[[keys[j],shift[j]] for j in sorted(moved)],unauthorized=[keys[j] for j in sorted(beyond)],hot=top['hot'])
    bonds=top['bonds']
    for s in (15,20):
        before,after=(contacts(t,bonds,s/10.) for t in (x,y));new=after-before
        u['pp_all'+str(s)]=len(after);u['pp_new'+str(s)]=len(new);u['pp_lost'+str(s)]=len(before-after)
        details['new'+str(s)]=[[keys[i],keys[j],np.linalg.norm(x[i]-x[j]),np.linalg.norm(y[i]-y[j])] for i,j in sorted(new)]
    ij=np.array(sorted(bonds));ii,jj=ij.T
    dx,dy=[np.linalg.norm(t[ii]-t[jj],axis=1) for t in (x,y)]
    u['p_bond_delta']=limit(dx-dy);u['p_bond_new_bad']=int((((dy<1.1)|(dy>2.))&(dx>=1.1)&(dx<=2.)).sum())
    def four(t,grp):
        a,b,c,d=t[np.array(top[grp],int).reshape(-1,4)].transpose(1,0,2)
        w=np.cross(b-a,c-a);v=(w*(d-a)).sum(axis=-1)
        return v if grp=='pchi' else v/np.linalg.norm(w,axis=1)
    u['p_plane_delta']=limit(four(x,'planes')-four(y,'planes'))
    v,w=[four(t,'pchi') for t in (x,y)];u['p_chi_bad']=int(((v*w<=0)|((np.abs(w)<.35)&(np.abs(v)>=.35))).sum())
    if mode!='openmm':
        if mode!='v42_rnp':assert u['protein_bits']
        assert u['fixed_bits'] and u['bb_cb_bits'] and not beyond and not u['pp_new20'] and not u['pp_new15'] and u['p_max']<=.35,u
        assert u['p_plane_delta']<=.04501 and u['p_bond_delta']<=.04501 and not u['p_chi_bad']+u['p_bond_new_bad']
    return u,details
