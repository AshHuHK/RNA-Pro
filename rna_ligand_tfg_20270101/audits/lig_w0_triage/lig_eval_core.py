"""CPU evaluation only. No model, no ranking by reference. All distances in A, coordinates in float32."""
import os,sys,math,csv,json,hashlib,subprocess,collections
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from rdkit import Chem
import gemmi
D=Path(__file__).resolve().parent
T=D.parents[1];B=D.parent/'lig_b43_review';A=T/'exp/lig_a42_audit'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
sys.path.insert(0,str(D/'runtime/pb'))
import posebusters
from posebusters.tools.protein import get_atom_type_mask
from allatom import assess_probe
assert posebusters.__version__=='0.7.1'
def load(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def dump(o):return json.dumps(o,sort_keys=True,allow_nan=False,ensure_ascii=False,default=lambda a:a.item() if isinstance(a,np.generic) else list(a) if isinstance(a,set) else str(a))
def put(p,z):
    assert not (D/'SHA256SUMS').exists()
    with p.open('x') as f:f.write(dump(z)+'\n')
def out(name,z):
    assert not (D/'SHA256SUMS').exists()
    with (D/(name+'.tsv')).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in z for key in row)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for row in z:w.writerow({k:dump(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})
assert sha(B/'w0_inputs.tsv')=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
Q={v['id']:v for v in read(B/'w0_inputs.tsv')}
Y={v['id']:v for v in read(B/'w0_audit.tsv')}
G=load(D/'graphs.json')
BOND=load(D.parent/'b06_p0_and_kernel_audit/ccd.json')['atoms']
IDEAL=load(D.parent/'b12_w1b_audit/ideal_signs.json')
SUGAR={"C1'":["O4'","C2'",'N9'],"C2'":["C1'","C3'","O2'"],"C3'":["C2'","C4'","O3'"],"C4'":["C3'","C5'","O4'"]}
F=np.float32
def pts(a):return np.asarray(a,dtype=F).reshape(-1,3)
def norm(a):return np.linalg.norm(a,axis=-1)
def ds(x,y):return norm(x[:,None]-y[None,:])
def rms(x,y):return float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1))))
def align(x,y):
    assert x.shape==y.shape and x.shape[0]>=3 and np.isfinite(x).all() and np.isfinite(y).all()
    u=x.mean(0);v=y.mean(0)
    h=(x-u).T@(y-v)
    assert np.linalg.matrix_rank(h)>=2
    a,_,b=np.linalg.svd(h);a[:,-1]*=1 if np.linalg.det(a@b)>0 else -1
    R=a@b
    assert R.dtype==x.dtype and abs(np.linalg.det(R)-1)<1.e-4
    return lambda w:(w-u)@R+v
def sym_fit(x,y,key):
    perms=G[key]['perms']
    assert x.shape==y.shape==(len(G[key]['names']),3)
    ix=np.asarray(perms,dtype=int);d=np.sqrt(np.mean(np.sum((x[ix]-y)**2,axis=2),axis=1))
    assert np.isfinite(d).all()
    j=int(np.argmin(d));return float(d[j]),j
def lddt(diff):
    assert len(diff) and np.isfinite(diff).all()
    return sum(int((diff<a).sum()) for a in (.5,1.,2.,4.))/(4*len(diff))
def score_frame(x,u,y,v,key):
    common=sorted(x.keys()&y.keys());assert len(common)>30
    ca=[p for p in common if p[1]=="C1'"]
    cx,cy=[pts([r[i] for i in ca]) for r in (x,y)]
    near=ds(cy,v).min(1)<=10.
    f=align(cx[near],cy[near]);g=align(cx,cy)
    L,perm=sym_fit(f(u),v,key);Lall,perm_all=sym_fit(g(u),v,key)
    u1=u[G[key]['perms'][perm]]
    xx,yy=[pts([r[i] for i in common]) for r in (x,y)]
    ri=np.array([i for i,a in common]);d=ds(yy,v);p=ds(xx,u1);mask=d<6.
    d30=ds(yy,yy);j,k=np.where(np.triu((d30<30.) & (ri[:,None]!=ri[None,:]),1))
    w=np.abs(norm(xx[j]-xx[k])-d30[j,k]);closehits=(p<4.5)&(d<4.5)
    f1=2*int(closehits.sum())/(int((d<4.5).sum())+int((p<4.5).sum()))
    return dict(lrms=L,lrms_chain=Lall,lrms_unpermuted=rms(f(u),v),perm=perm,perm_chain=perm_all,nperm=len(G[key]['perms']),
                center_dist=float(norm(f(u).mean(0)-v.mean(0))),c1=rms(g(cx),cy),pocket_c1=rms(f(cx[near]),cy[near]),
                ligand_distance_mae=float(np.mean(abs(ds(u1,u1)-ds(v,v)))),ligand_contact_f1=f1,
                pli=lddt(abs(p[mask]-d[mask])),lddt30=lddt(w),npli=int(mask.sum()),n30=len(j),n_common=len(common),
                n_pocket=int(near.sum()),n_c1=len(ca),pocket1=[int(i) for (i,a),m in zip(ca,near) if m])
def pred(path,k,nmg):
    seq,key=Q[k]['seq'],Q[k]['ccd']
    with np.load(path,allow_pickle=False) as z:
        xyz=z['xyz'];t=z['token']
        assert xyz.dtype==F and xyz.shape==(1,len(t),3) and np.isfinite(xyz).all()
        x={};l={};ions=[]
        for v,base,i,a,e in zip(xyz[0],z['res_name'],t,z['atom_name'],z['element'],strict=True):
            a=str(a);i=int(i);assert e.upper() not in ('H','D')
            if i<len(seq):
                assert i>=0 and seq[i]==base and (i+1,a) not in x
                x[i+1,a]=v
            elif base==key:
                assert a not in l and e.upper()==G[key]['elements'][G[key]['names'].index(a)].upper()
                l[a]=v
            else:
                assert base=='MG' and e.upper()=='MG'
                ions.append(v)
    assert len(ions)==nmg and set(l)==set(G[key]['names']) and len(x)+len(l)+nmg==len(t)
    return x,pts([l[a] for a in G[key]['names']]),pts(ions)
@lru_cache(None)
def reference(k):
    seq,key=Q[k]['seq'],Q[k]['ccd'];info=Y[k]
    assert '2021-09-30'<info['ordinal1']<='2025-06-30' and info['assembly']=='1'
    p=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(k+'.cif')
    assert sha(p)==next(r for r in read(A/'candidates.tsv') if r['pdb']==k)['sha256']
    b=gemmi.cif.read_file(str(p)).sole_block()
    assert [v for i,v in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if i=='1']==[info['ordinal1']]
    x={};l={};oc={}
    for row in b.find('_atom_site.','label_asym_id label_seq_id label_atom_id label_comp_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'.split()):
        ch,i,a,c,el,alt,o,v,w,z,m=[gemmi.cif.as_string(q) for q in row]
        if m!='1' or el in ('H','D') or float(o)<=0:continue
        q=np.array([v,w,z],F)
        if ch==info['RNA']:
            idx=(int(i),a)
            assert seq[int(i)-1]==c
            pr=(float(o),int(alt in ('','A')))
            if idx not in oc or pr>oc[idx]:x[idx]=q;oc[idx]=pr
        elif ch==info['lig_asym']:
            assert c==key and a not in l and not alt and float(o)==1.
            assert el.upper()==G[key]['elements'][G[key]['names'].index(a)].upper()
            l[a]=q
    assert set(l)==set(G[key]['names']) and len({i for i,a in x if a=="C1'"})==len(seq)-len([n for n in info['missC1'].split(',') if n])
    return x,pts([l[a] for a in G[key]['names']])
@lru_cache(None)
def graph(key):
    m=Chem.Mol(bytes.fromhex(G[key]['graph']))
    Chem.SanitizeMol(m)
    assert m.GetNumConformers()==0 and Chem.MolToSmiles(m,True)==G[key]['smiles']
    return m
def physical(x,u,ions,seq,key):
    keys=sorted(x);rn=len(keys);nl=len(u);atoms=np.concatenate([pts([x[p] for p in keys]),u,ions])
    labels=[f'{seq[i-1]}{i}.{a}' for i,a in keys]+[key+'.'+a for a in G[key]['names']]+['MG.'+str(j+1) for j in range(len(ions))]
    topo=Chem.GetDistanceMatrix(graph(key))
    events=[];chiral=[];links=[];bond_errors=[];dists=[];out={}
    counts={z:[] for z in ('rr','rl','ll','ri','li','ii')}
    for a,b in sorted(cKDTree(atoms).query_pairs(2.00001)):
        if b<rn:
            i,c=keys[a];j,h=keys[b]
            if i==j or (i+1==j and c=="O3'" and h=='P'):continue
            cat='rr'
        elif b<rn+nl:
            if a<rn:cat='rl'
            elif topo[a-rn,b-rn]<=2:continue
            else:cat='ll'
        else:cat='ri' if a<rn else ('li' if a<rn+nl else 'ii')
        v=float(norm(atoms[a]-atoms[b]))
        if v<2:
            counts[cat].append(v);events.append([cat,labels[a],labels[b],v])
    for k,vs in counts.items():
        out[k+'15']=sum(v<1.5 for v in vs);out[k+'20']=len(vs)
    for lab,subset in [('noion',('rr','rl','ll')),('full',tuple(counts))]:
        for tag in ('15','20'):out[lab+tag]=sum(out[c+tag] for c in subset)
    for i,c in enumerate(seq,1):
        for a,b in BOND[c]:
            if 'OP3' in (a,b) and (i,'OP3') not in x:continue
            if (i,a) not in x or (i,b) not in x:
                bond_errors.append([i,a,b,None]);continue
            d=float(norm(x[i,a]-x[i,b]));dists.append(d)
            if d<1 or d>2:bond_errors.append([i,a,b,d])
        for a,names in SUGAR.items():
            mat=np.array([x[i,b if b!='N9' or c in 'AG' else 'N1']-x[i,a] for b in names],dtype=F)
            v=float(np.linalg.det(mat))
            if v*IDEAL[c][a]<=0:chiral.append([i,c,a,v])
        if i<len(seq) and (i,"O3'") in x and (i+1,'P') in x:links.append([i,float(norm(x[i,"O3'"]-x[i+1,'P']))])
    out.update(min_link=min(t for i,t in links),max_link=max(t for i,t in links),missing_link=len(seq)-1-len(links),
        short_link=sum(t<1.3 for i,t in links),break_link=sum(t>2 for i,t in links),outside_narrow=sum(not 1.52<=t<=1.70 for i,t in links),
        bond_bad=len(bond_errors),bond_min=min(dists),bond_max=max(dists),
        closest_RL=float(ds(atoms[:rn],u).min()),min_ion=float(ds(atoms[:rn+nl],ions).min()) if len(ions) else None,
        tetra_fail=len(chiral),worst=min([z[-1] for z in events],default=None))
    for j,a in enumerate(SUGAR,1):out['sugar'+str(j)]=sum(z[2]==a for z in chiral)
    out['rna_ok']=not any(out[a] for a in ('rr20','missing_link','short_link','break_link','bond_bad','tetra_fail'))
    out['geometry_noion']=out['rna_ok'] and not out['noion20']
    out['geometry_full']=out['geometry_noion'] and not out['full20']
    return out,dict(collisions=events,sugar=chiral,links=links,bond_errors=bond_errors)
def ligand(key,u):
    m=Chem.Mol(graph(key));Chem.RemoveStereochemistry(m)
    c=Chem.Conformer(len(u));c.Set3D(True)
    for j,t in enumerate(u):c.SetAtomPosition(j,t.astype(float))
    m.AddConformer(c,assignId=True)
    Chem.AssignStereochemistryFrom3D(m,replaceExistingTags=True);Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    return m
def stereo(key,m):
    base=graph(key)
    ch=[];db=[]
    for a in base.GetAtoms():
        t=a.GetChiralTag()
        if t in (Chem.ChiralType.CHI_TETRAHEDRAL_CW,Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
            j=a.GetIdx()
            if t!=m.GetAtomWithIdx(j).GetChiralTag():ch.append(G[key]['names'][j])
    for b in base.GetBonds():
        if str(b.GetStereo()) not in ('STEREOE','STEREOZ','STEREOCIS','STEREOTRANS'):continue
        a=m.GetBondWithIdx(b.GetIdx())
        if b.GetStereo()!=a.GetStereo():db.append([b.GetIdx(),str(b.GetStereo()),str(a.GetStereo())])
    return ch,db
def receptor(x,ions,seq):
    rw=Chem.RWMol();c=Chem.Conformer(len(x)+len(ions));c.Set3D(True)
    for j,((i,a),v) in enumerate(sorted(x.items())+[((l+1,'MG'),v) for l,v in enumerate(ions)]):
        metal=j>=len(x)
        atom=Chem.Atom('Mg' if metal else a[0]);atom.SetNoImplicit(True)
        if metal:atom.SetFormalCharge(2)
        entry=Chem.AtomPDBResidueInfo()
        entry.SetName(a.ljust(4));entry.SetIsHeteroAtom(metal);entry.SetResidueName('MG' if metal else seq[i-1])
        entry.SetResidueNumber(i);entry.SetChainId('I' if metal else 'A');atom.SetMonomerInfo(entry)
        assert rw.AddAtom(atom)==j
        c.SetAtomPosition(j,v.astype(float))
    rw.AddConformer(c,assignId=True);m=rw.GetMol();m.UpdatePropertyCache(strict=False)
    assert get_atom_type_mask(m,['hydrogens','organic_cofactors','inorganic_cofactors','waters'])==[True]*len(x)+[False]*len(ions)
    assert get_atom_type_mask(m,['hydrogens','protein','organic_cofactors','waters'])==[False]*len(x)+[True]*len(ions)
    return m
@lru_cache(None)
def engine():return posebusters.PoseBusters(config='dock',max_workers=0)
def pose(key,u,x,ions,seq):
    m=ligand(key,u);ch,db=stereo(key,m)
    cond=receptor(x,ions,seq)
    pb=engine()
    ne=sum(len(q.get('chosen_binary_test_output',[])) for q in pb.config['modules'])
    result=pb.bust(mol_pred=m,mol_cond=cond,full_report=True)
    assert len(result)==1
    row=result.iloc[0];values=row.iloc[:ne].to_dict()
    assert ne==len(values)==22
    tests={k:bool(v) if isinstance(v,(bool,np.bool_)) else None for k,v in values.items()}
    numbers={};required=['energy_ratio','mol_pred_energy','ensemble_avg_energy','number_bonds','number_angles',
                         'number_noncov_pairs','shortest_bond_relative_length','longest_bond_relative_length',
                         'most_extreme_relative_angle','shortest_noncovalent_relative_distance','number_clashes']
    for group in ('aromatic_ring','non-aromatic_ring','double_bond'):
        col='number_'+group+'s_checked'
        required+=[col,'number_'+group+'s_pass']
        if col in row and row[col]>0:required.append(group+'_maximum_distance_from_plane')
    for field,q,scale in [('protein',pts(list(x.values())),0.8),('inorganic_cofactors',ions,0.5)]:
        if len(q):
            closest=float(ds(q.astype(float),u.astype(float)).min())
            numbers['closest_'+field]=closest
            required.append('num_pairwise_clashes_'+field)
            if closest<=6:required.append('smallest_distance_'+field)
            if closest<=6*scale:required.append('volume_overlap_'+field)
    for col in required:
        if col not in row or not np.isfinite(float(row[col])):tests['missing_'+col]=None
        else:numbers[col]=float(row[col])
    bad=[k for k,v in tests.items() if v is False];missing=[k for k,v in tests.items() if v is None]
    ratio=row.get('energy_ratio')
    details=dict(tests=tests,numbers=numbers,lig_stereo=ch,lig_ez=db)
    return dict(stereo_ok=not(ch or db),lig_chiral_fail=len(ch),lig_ez_fail=len(db),pb_pass=not missing and not bad,
                pb_n=ne,pb_failed=bad,pb_missing=missing,pb_complete=not missing,
                energy_ratio=float(ratio) if ratio is not None and np.isfinite(float(ratio)) else None),details
def resolved(k,x):
    seq=Q[k]['seq'];valid=[]
    for i,c in enumerate(seq,1):
        names={a for pair in BOND[c] for a in pair if "'" not in a and a not in ('P','OP3','OP2','OP1')}
        assert len(names)>=7
        if all((i,a) in x for a in names):valid.append(i)
    return set(valid)
def lw_metrics(ref,predicted,valid,short):
    z={}
    for label,want in [('cww',True),('nc17',False)]:
        def select(source):
            return {(i,j,v) for i,j,v in source if i in valid and j in valid and (v=='cWW')==want}
        r,p=select(ref),select(predicted);n=len(p)+len(r)
        z.update({short+label+'_f1':2*len(r&p)/n if n else None,short+label+'_tp':len(r&p),short+label+'_true':len(r),short+label+'_pred':len(p)})
    return z

def crossfit(x,u,y,v,key,a):
    # Independently re-solve the two proper rotations by Horn's quaternion eigensystem.
    from scipy.spatial.transform import Rotation
    ca=sorted(k for k in x.keys()&y.keys() if k[1]=="C1'")
    cx,cy=[np.stack([t[k] for k in ca]).astype(float) for t in (x,y)]
    mask=np.array([min(math.dist(t,pt) for pt in v)<=10 for t in cy])
    assert [i for (i,_),use in zip(ca,mask) if use]==a['pocket1']
    delta=[]
    for take,tag,coord in [(mask,'lrms','pocket_c1'),(np.ones(len(cx),bool),'lrms_chain','c1')]:
        p,q=cx[take],cy[take]
        h=(p-p.mean(0)).T@(q-q.mean(0)); tr=h.trace()
        g=np.array([h[1,2]-h[2,1],h[2,0]-h[0,2],h[0,1]-h[1,0]])
        H=np.zeros((4,4));H[:3,:3]=h+h.T-tr*np.eye(3);H[3,:3]=H[:3,3]=g;H[3,3]=tr
        R=Rotation.from_quat(np.linalg.eigh(H)[1][:,-1])
        def fn(t):return R.apply(t-p.mean(0))+q.mean(0)
        l=min(rms(fn(u[i]),v) for i in G[key]['perms'])
        assert all((l<lim)==(a[tag]<lim) for lim in [2.,4.])
        delta+=[abs(l-a[tag]),abs(rms(fn(p),q)-a[coord])]
    assert max(delta)<1.e-3,delta
    return max(delta)
