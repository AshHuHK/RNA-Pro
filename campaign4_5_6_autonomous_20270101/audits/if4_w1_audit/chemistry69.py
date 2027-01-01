"""Pinned CCD graph and ring scaffold checks. No ligand conformer in any output."""
from base69 import *
from rdkit import Chem,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold as mur
def skeleton(m):
    core=mur.GetScaffoldForMol(m)
    return Chem.MolToSmiles(mur.MakeScaffoldGeneric(core),isomericSmiles=False) if core.GetNumAtoms() else ''
def host():
    p=Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif.rdkit_mol.pkl'
    check(p,'d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35')
    sys.path.insert(0,str(R.parent/'Protenix_v3'))
    from protenix.data.core import ccd
    assert Path(ccd.RKDIT_MOL_PKL)==p
    return ccd
def graphs(keys):
    source=host();g={}
    for k in sorted(keys):
        q=source.get_component_rdkit_mol(k)
        if q is None:print(k,'absent');continue
        mol=Chem.Mol(q);mol.RemoveAllConformers()
        lookup={i:n for n,i in q.atom_map.items()}
        assert len(lookup)==mol.GetNumAtoms()
        for a in mol.GetAtoms():a.SetProp('a_name',lookup[a.GetIdx()])
        Chem.SanitizeMol(mol);mol=Chem.RemoveHs(mol)
        assert mol.GetNumHeavyAtoms()==mol.GetNumAtoms() and len(Chem.GetMolFrags(mol))==1
        names=[a.GetProp('a_name') for a in mol.GetAtoms()]
        assert len(names)==len(set(names)) and mol.GetNumConformers()==0
        Chem.AssignStereochemistry(mol,cleanIt=True,force=True)
        autos=mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=10001)
        assert 0<len(autos)<=10000
        g[k]=dict(graph=mol.ToBinary().hex(),names=names,elements=[a.GetSymbol() for a in mol.GetAtoms()],
                 smiles=Chem.MolToSmiles(mol,True),perms=autos,rdkit=rdBase.rdkitVersion,ref_type=q.ref_conf_type,scaffold=skeleton(mol))
        assert Chem.Mol(bytes.fromhex(g[k]['graph'])).GetNumConformers()==0
    return g
if __name__=='__main__':
    data=graphs('GUN O2I 747 TFX VTE VTR GAI SAH A1IY6 PRF NI4'.split())
    old=load(check(U/'lig_w0_triage/graphs.json','eae438ed490bf2ba8b74e4209f1dd267c2f594971cb208c136a509e9ebc1d3a1'))
    old.update(load(check(U/'hp3_w1_audit/inputs/graphs.json','ddf440a44284fa95deb17bc74fbe31cba006a23a7bb31903294b769b79568bf9')))
    old.pop('9SO')
    prior={k:skeleton(Chem.Mol(bytes.fromhex(v['graph']))) for k,v in old.items()}
    for k,h in data.items():
        h['prior']=[j for j,p in prior.items() if p and p==h['scaffold']]
        print(k,len(h['names']),h['ref_type'],h['prior'],h['scaffold'])
    put(D/'ccd_checks.json',data)
