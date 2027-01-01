"""Exercise exact adapter functions on synthetic chain poses and frozen CCD only."""
import ast, hashlib, json, os, sys
from functools import reduce
from pathlib import Path
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
assert Path.cwd()==D
X=D.parent;TEAM=X.parents[1]
B=TEAM/'audits/lig_w0_triage'
PRO=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
PKL=Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif.rdkit_mol.pkl'
sources=[X/f for f in ('polish_batch.py','blind_chem.py','hpolish_v3.py','hpolish_v3_1.py','layout_xray.py','graphs.json','chem/graphs.json')]
sources.extend([B/'lig_eval_core.py',B.parent/'b06_p0_and_kernel_audit/ccd.json',B.parent/'b12_w1b_audit/ideal_signs.json',
                B/'runtime/pb/posebusters/tools/protein.py',PRO/'protenix/data/core/ccd.py',PKL])
def permit(ev,args):
    if ev!='open' or not isinstance(args[0],(bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in {'.pdb','.cif','.mmcif','.ent','.parquet','.pt','.pth'}:raise PermissionError(p)
    if p.suffix=='.npz' and p.parent!=D/'tmp':raise PermissionError(p)
    if p.is_relative_to(TEAM) and p not in sources and not p.is_relative_to(D) and not p.is_relative_to(B/'runtime/pb'):raise PermissionError(p)
sys.addaudithook(permit)
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
snap={p:sha(p) for p in sources}
assert snap[PKL]=='d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35'
assert snap[X/'graphs.json']==snap[X/'chem/graphs.json']=='d9c24e04d1b2c235ad6fe992f8199e79b4d50fa7139f2e46d927bebcb1d00504'
sys.path[:0]=[str(X),str(PRO)]
import numpy as np
import torch
from rdkit import Chem,rdBase
import blind_chem as c
import layout_xray as ly
import hpolish_v3 as v30
import hpolish_v3_1 as v31
assert ly.ccd.RKDIT_MOL_PKL==PKL
print('CPU',torch.__version__,'RDKit',rdBase.rdkitVersion,'PB',c.posebusters.__version__)
src=X/'polish_batch.py'
selected=[node for node in ast.parse(src.read_bytes()).body if isinstance(node,ast.FunctionDef) and node.name in ('receptor','compute')]
assert [n.name for n in selected]==['receptor','compute']
# Do not execute the main entry point or open any real trajectory or input.
ns={'c':c,'np':np,'Chem':Chem,'D':X,'hashlib':hashlib,'reduce':reduce,'v30':v30,'v31':v31}
exec(compile(ast.Module(body=selected,type_ignores=[]),str(src),'exec'),ns)
c.receptor=ns['receptor']
compute=ns['compute']
F=np.float32
class Atoms:
    def __init__(self,labels):
        for k,v in zip(('chain_id','res_id','res_name','atom_name','element'),zip(*labels)):
            setattr(self,k,np.array(v))
    def __len__(self):return len(self.atom_name)
def component(k):
    q=ly.ccd.get_component_rdkit_mol(k)
    name={v:n for n,v in q.atom_map.items()}
    a=[(name[t.GetIdx()],t.GetSymbol().upper(),t.GetIdx()) for t in q.GetAtoms() if t.GetAtomicNum()>1]
    names,elements,idx=zip(*a)
    xyz=q.GetConformer(q.ref_conf_id).GetPositions()[list(idx)].astype(F)
    xyz-=xyz.mean(0)
    return list(names),list(elements),xyz
def graphcheck():
    for k,g in c.G.items():
        nm,el,pos=component(k)
        assert nm==g['names'] and el==list(map(str.upper,g['elements']))
        m=c.graph(k)
        assert m.GetNumAtoms()==m.GetNumHeavyAtoms()==len(nm)
        assert m.GetNumConformers()==0 and [a.GetSymbol().upper() for a in m.GetAtoms()]==el
        assert list(map(list,m.GetSubstructMatches(m,uniquify=False,useChirality=True,maxMatches=10001)))==g['perms']
        mol=c.ligand(k,pos)
        a,b=c.stereo(k,mol)
        assert not a and not b,(k,a,b)
        print('CCD',k,len(nm),'heavy',m.GetNumBonds(),'bonds',len(g['perms']),'automorphisms, stereo PASS')
def sample(k,polymer=True):
    units=[('A','A',[-40.,0,0]),('B','U',[45.,0,0])] if polymer else [('A','A',[-40.,0,0]),('A','U',[45.,0,0])]
    if polymer:units += [('C','ALA',[0.,45.,0]),('D','GLY',[0.,-45.,0])]
    labels=[];positions=[];token=[];blocks=[]
    for t,(chain,s,offset) in enumerate(units):
        n,e,xyz=component(s)
        xyz+=np.array(offset,dtype=F)
        labels.extend((chain,1 if polymer else t+1,s,i,j) for i,j in zip(n,e))
        token.extend([t]*len(n));positions.extend(xyz);blocks.append(len(n))
    lig_xyz=[]
    n,e,x=component(k)
    for j,chain in enumerate(('E','F')):
        # Force the adapter to reassemble the CCD by name, not by storage order.
        coords=x+np.array([0,0,22.*j],dtype=F)
        lig_xyz.append(coords)
        idx=np.roll(np.arange(len(n))[::-1],j+1)
        labels.extend((chain,1,k,n[i],e[i]) for i in idx)
        start=len(units)+j*len(idx);token.extend(range(start,start+len(idx)))
        positions.extend(coords[idx])
    row=dict(seq='A,U' if polymer else 'AU',protein='A,G' if polymer else '',ccd=k,n_lig='2')
    atom=Atoms(labels)
    feats={'ref_pos':torch.tensor(np.array(positions)), 'ref_mask':torch.ones(len(atom),dtype=torch.int32),'atom_to_token_idx':torch.tensor(token)}
    kw={'input_feature_dict':feats}
    arr,meta=ly.layout_xray(kw,atom,row)
    assert meta['copies']==2 and meta['n_lig']==2*len(n)
    assert meta['n_protein']==(sum(blocks[2:]) if polymer else 0)
    assert meta['n_rna']==(sum(blocks[:2]) if polymer else sum(blocks))
    assert meta['n_rna']+meta['n_protein']==sum(blocks)
    r=sum(blocks)
    base=np.array(positions,dtype=F)
    return arr,meta,row,atom,kw,base,lig_xyz
def negative():
    arr,meta,row,atom,kw,base,legs=sample('NMN')
    feat=kw['input_feature_dict']
    def accepts():
        try:ly.layout_xray(kw,atom,row)
        except (ValueError,AssertionError):return False
        return True
    feat['ref_mask'][-1]=0;assert not accepts();feat['ref_mask'][-1]=1
    old=atom.atom_name[-1];atom.atom_name[-1]=atom.atom_name[-2];assert not accepts()
    atom.atom_name[-1]='ZX';print('layout accepts unknown unique ligand name',accepts())
    atom.atom_name[-1]=old;old=atom.element[-1];atom.element[-1]='BR';print('layout accepts wrong ligand element',accepts())
    atom.element[-1]=old;feat['ref_mask'][0]=0;print('layout accepts masked RNA atom',accepts())
    print('negative controls zero ligand mask and repeated atom name rejected')
def evaluate(k,polymer=True,collision='none',version='v31'):
    arr,meta,row,atom,kw,xyz,legs=sample(k,polymer)
    # Bring each RNA residue close enough for the PB docking proximity test
    # while preserving a 3.7 Å minimum gap to its own ligand.
    for ix,leg in enumerate(legs):
        loc=np.where(arr['token']==ix)[0]
        endpoint=leg[np.argmax(leg[:,0])]
        anchor=xyz[loc[np.argmin(xyz[loc,0])]]
        xyz[loc]+=endpoint+np.array([3.7,0,0],dtype=F)-anchor
    if collision!='none':
        # Overlay one receptor atom only on the second ligand.
        label={'RNA':'B','protein':'D'}[collision]
        ix=np.where(atom.chain_id==label)[0][0]
        xyz[ix]=legs[1][0]+np.array([.01,0,0],dtype=F)
    src=D/'tmp'/'synthetic.npz'
    with src.open('wb') as out:np.savez(out,xyz=xyz[None],**arr)
    meta.update(raw_sha=sha(src),atoms=len(xyz))
    called=[]
    original=c.pose
    def trace(key,lig,x,ions,seq):
        copy=len(called)%2
        assert key==k and not len(ions)
        if len(called)<2:assert np.array_equal(lig,legs[copy])
        m=c.receptor(x,ions,seq)
        assert m.GetNumAtoms()==len(x)==meta['n_rna']+meta['n_protein']
        assert {a.GetPDBResidueInfo().GetChainId() for a in m.GetAtoms()}==set('ABCD' if polymer else 'A')
        assert all(c.get_atom_type_mask(m,['hydrogens','organic_cofactors','inorganic_cofactors','waters']))
        assert not any(c.get_atom_type_mask(m,['hydrogens','protein','organic_cofactors','waters']))
        res,detail=original(key,lig,x,ions,seq)
        assert res['pb_n']==22 and res['pb_complete'],res
        called.append((res,detail['numbers']['closest_protein'],detail['numbers']['num_pairwise_clashes_protein']))
        return res,detail
    c.pose=trace
    try:q,states,info=compute(src,meta,row,version)
    finally:c.pose=original
    assert len(called)==(2 if info['skipped'] else 4)
    assert info['copies']==2
    for stage in ('raw','fixed_budget'):
        chem=info[stage]['chem']
        assert len(chem['copies'])==2
        for flag in ['stereo_ok','pb_pass','pb_complete']:
            assert chem[flag]==all(a[flag] for a in chem['copies'])
    if collision!='none':
        assert called[0][2]==0 and called[1][1]<.02 and called[1][2]>0 and not called[1][0]['pb_pass']
    assert np.array_equal(states['with_rollback'],xyz) if info['rollback'] else True
    assert not torch.cuda.is_initialized()
    print(version,k,'polymer atoms',meta['n_rna'],meta['n_protein'],'overlay',collision,'PB calls',len(called),'raw pass and clashes',[(z[0]['pb_pass'],z[2],z[0]['pb_failed']) for z in called[:2]],'skip',info['skipped'],'rollback',info['rollback'])
    return len(called)
if __name__=='__main__':
    graphcheck()
    negative()
    count=sum(evaluate(k) for k in c.G)
    count+=evaluate('NMN',True,'RNA')+evaluate('NMN',True,'protein')
    count+=evaluate('NMN',False,version='v30')
    print('PB complete calls',count,'boolean checks',22*count)
    assert snap=={p:sha(p) for p in sources}
    with (D/'sources.sha256').open('x') as out:
        for p,v in snap.items():print(v,p,sep='  ',file=out)
