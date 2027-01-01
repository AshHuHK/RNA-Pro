"""Deterministic toy graphs and coordinates. No inputs, datasets, checkpoints or structures."""
from hpolish_v3_1 import Geometry,polish,Chem,torch,F,np,soft_energy
import json

# Nonphysical small tree with all four sugar-center labels and phosphate/link stubs.
# This fixture tests numerical behavior and chirality protection, not chemical validity.
toy={"C1'":(0,0,0),"C2'":(1.4,0,0),"C3'":(2,1.3,0),"C4'":(.8,2.2,0),
     "O4'":(-.4,1.4,0),"N9":(0,0,1.4),"O2'":(1.4,0,1.4),
     "O3'":(2,1.3,1.4),"C5'":(.8,2.2,1.4),"P":(-1.3,0,1.4)}
bonds={"A":[("C1'","O4'"),("C1'","C2'"),("C1'","N9"),("C2'","C3'"),("C2'","O2'"),
            ("C3'","C4'"),("C3'","O3'"),("C4'","C5'"),("C4'","O4'"),("N9","P")]}
ideal={"A":{"C1'":-1,"C2'":-1,"C3'":-1,"C4'":1}}
def xyz(rows):return np.array(rows,dtype=np.float32).reshape(-1,3)
def make(chains=(2,),offsets=None,mols=(),lig=(),protein=(),ion=(),placeholder=None):
    seq='A'*sum(chains)
    if offsets is None:offsets=[(4.9*i,1.3*i,0) for i in range(len(seq))]
    x=np.concatenate([xyz(list(toy.values()))+xyz([o]) for o in offsets]+[xyz(lig),xyz(protein),xyz(ion)])
    tk=np.repeat(np.arange(len(seq)),len(toy))
    tk=np.concatenate([tk,np.arange(len(seq),len(seq)+len(x)-len(tk))])
    names=list(toy)*len(seq)
    names+=['X']*(len(x)-len(names))
    elements=[a[0] for a in toy]*len(seq)+[v.GetSymbol() for mol in mols for v in mol.GetAtoms()]+['C']*len(protein)+['Mg']*len(ion)
    return Geometry(x,seq,tk,names,elements,bonds,ideal,mols if mols else placeholder,chain_lengths=chains,
                    n_protein=len(protein),n_ions=len(ion))
def chemok(x):return {'pb_pass':True,'stereo_ok':True}
def chemfail(x):return {'pb_pass':True,'stereo_ok':False}
def same(x,y):return x.tobytes()==y.tobytes()
def run(tag,g,check,skipped,rollback):
    out=polish(g,check)
    a,c,report=out
    json.dumps(report,allow_nan=False)
    assert np.isfinite(a).all() and np.isfinite(c).all()
    assert a.dtype==c.dtype==np.float32
    assert same(a[g.r+g.m:],g.ref.numpy()[g.r+g.m:])
    assert same(c[g.r+g.m:],g.ref.numpy()[g.r+g.m:])
    assert report['fixed_budget']['lig_internal_delta_max']<2.e-5
    print(tag,'skip',report['skipped'],'rollback',report['rollback'],report['why'],'nb20',report['raw']['nb20'],report['fixed_budget']['nb20'],
          'flips',report['raw']['flipped'],report['fixed_budget']['flipped'],'links',g.links.shape[1],
          'lig_atoms',g.m,'lig_copies',g.n_copies,'max_frozen_shift',report['fixed_budget']['frozen_move'])
    assert report['skipped']==skipped and report['rollback']==rollback
    assert same(c,g.ref.numpy()) if skipped or rollback else same(c,a)
    if not skipped:
        assert len(report['stages'])==3 and [v['hard'] for v in report['stages']]==[24,256,4096]
        if not rollback:
            assert report['fixed_budget']['safe'] and not report['fixed_budget']['narrow']
    return out

if __name__=='__main__':
    assert not torch.cuda.is_initialized()
    # Buffer reaches 0 at 2.55, with continuous gradients capped below 2.
    d=torch.tensor([1.,2.,2.25,2.55,3.],dtype=F,requires_grad=True)
    soft_energy(d).backward()
    assert torch.allclose(d.grad,torch.tensor([-1.1,-1.1,-.6,0.,0.],dtype=F),atol=1.e-6)
    print('soft_gradient',d.grad.tolist())
    run('RNA-only safe',make(),None,True,False)
    run('one residue',make((1,)),None,True,False)
    # Force actual optimization in zero-ligand mode, including a short O3'-P.
    repair=make(offsets=[(0,0,0),(4.5,1.3,0)],placeholder=Chem.MolFromSmiles(''))
    a=run('RNA-only repair',repair,None,False,False)
    b=run('RNA-only repeat',repair,None,False,False)
    assert same(a[0],b[0]) and same(a[1],b[1]) and a[2]==b[2]
    # Mg is immutable. An unsafe contact moves RNA; a coincident frozen pair must fail closed.
    run('RNA plus Mg',make(ion=[(-3.1,0,1.4)]),None,False,False)
    run('fixed pair conflict',make(ion=[(12.,0.,0.),(12.5,0.,0.)]),None,False,True)
    # Independent chains do not acquire a false inter-chain O3'-P.
    mono=make((1,1),offsets=[(0,0,0),(5.2,1.3,0)])
    assert mono.links.shape==(2,0)
    run('multichain repair',mono,None,False,False)
    # A callback verifies the ligand at both endpoints; rigid shape is measured per copy.
    mol=Chem.MolFromSmiles('CO')
    p=make(mols=[mol],lig=[(-3.1,0,1.4),(-4.5,0,1.4)])
    run('single ligand',p,chemok,False,False)
    run('failed chemistry',p,chemfail,False,True)
    try:polish(p,None)
    except ValueError:print('missing callback rejected')
    else:raise AssertionError
    q=make((1,1),offsets=[(0,0,0),(8.,0,0)],mols=[mol,mol],
           lig=[(-3.1,0,1.4),(-4.5,0,1.4),(11.8,1.3,1.4),(13.2,1.3,1.4)],
           protein=[(1.,-1.85,0.),(22.,0.,0.)],ion=[(40.,0.,-0.)])
    y,_,info=run('two-copy protein RNA ion',q,chemok,False,False)
    assert q.links.shape==(2,0) and q.lig_all.shape[1]==2 and q.ll.shape[1]==4
    assert info['raw']['rp20']>0 and info['raw']['rl20']>0
    assert not np.allclose(y[q.r]-q.ref[q.r].numpy(),y[q.r+2]-q.ref[q.r+2].numpy())
    for i in range(4):
        u=make()
        v=u.ref.clone()
        ix=u.quads[i]
        v[ix[3]]=2*v[ix[0]]-v[ix[3]]
        assert u.check(v)['flipped']>0
    print('all four orientation sign probes detected')
    assert not torch.cuda.is_initialized()
    print('all synthetic checks passed')
    # Distinct copies may not overlap. No independent movement of receptor atoms.
    p=make(mols=[mol,mol],lig=[(10.,0.,0.),(11.4,0.,0.),(10.,0.,0.),(11.4,0.,0.)])
    assert p.check(p.ref,chemok)['ll20']==4
    run('two-copy impossible separation',p,chemok,False,True)
    # Empty upper triangle for a single ligand atom is also legal.
    one=Chem.MolFromSmiles('C')
    p=make(mols=[one],lig=[(-3.1,0.,1.4)])
    run('single heavy ligand atom',p,chemok,False,False)
    # A frozen protein clash cannot be evaded by shifting a ligand far away.
    p=make(mols=[mol],lig=[(20.,0.,0.),(21.4,0.,0.)],protein=[(20.,1.,0.)])
    assert p.check(p.ref,chemok)['pl20']==2
    run('protein ligand impossible separation',p,chemok,False,True)
    # Budgeted check uses orientation conservation even when post coordinates
    # have the signs predicted by the mock ideal table.
    p=make()
    p.sign[0].neg_()
    _,_,log=run('initial chirality inversion',p,None,False,True)
    assert 'sugar_orientation' in log['why'] or 'incomplete_safety' in log['why']
    assert not torch.cuda.is_initialized()
    print('extended synthetic checks passed')
