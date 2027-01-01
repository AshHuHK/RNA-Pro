"""Read the pinned host CCD for auditing, never return coordinates."""
from screen73 import *
from rdkit import Chem,RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold as mur
import pickle
def descriptor(m):
    Chem.SanitizeMol(m)
    m=Chem.RemoveHs(m);m.RemoveAllConformers()
    sc=mur.GetScaffoldForMol(m)
    return dict(smiles=Chem.MolToSmiles(m,True),scaffold=Chem.MolToSmiles(sc,False),
                generic=Chem.MolToSmiles(mur.MakeScaffoldGeneric(sc),False) if sc.GetNumAtoms() else '',
                connected=len(Chem.GetMolFrags(m))==1,heavy=m.GetNumHeavyAtoms(),carbon=any(x.GetAtomicNum()==6 for x in m.GetAtoms()))
def catalog():
    p=Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif.rdkit_mol.pkl'
    check(p,'d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35')
    with p.open('rb') as inp:items=pickle.load(inp)
    RDLogger.DisableLog('rdApp.warning')
    seen={k for r in load(D/'metadata.json') for k in r['ccd']}
    held=load(check(U/'lig_w0_triage/graphs.json','eae438ed490bf2ba8b74e4209f1dd267c2f594971cb208c136a509e9ebc1d3a1'))
    held.update(load(check(U/'hp3_w1_audit/inputs/graphs.json','ddf440a44284fa95deb17bc74fbe31cba006a23a7bb31903294b769b79568bf9')))
    held.pop('9SO')
    held.update(load(check(B69/'assembly_candidates/frozen_ccd.json','f43d7ff091793739a6b5aae6b0f3bbb3886da25a165bae1f478326feb227d79e')))
    assert len(held)==20
    out={}
    for k in sorted(seen|set(held)):
        if items.get(k) is None:out[k]=dict(ok=False,reject='CCD_unavailable');continue
        item=items[k];m=Chem.Mol(item);m.RemoveAllConformers()
        try:h=descriptor(m)
        except (RuntimeError,ValueError):out[k]=dict(ok=False,reject='sanitize');continue
        atoms={a:m.GetAtomWithIdx(i).GetSymbol().upper() for a,i in item.atom_map.items() if m.GetAtomWithIdx(i).GetAtomicNum()>1}
        reason='additive' if k in BUFFER else 'small_or_inorganic' if not h['carbon'] or h['heavy']<6 or not h['connected'] else 'graph' if len(atoms)!=h['heavy'] else ''
        if k in held:
            assert {a:e.upper() for a,e in zip(held[k]['names'],held[k]['elements'])}==atoms
            assert h['generic']==descriptor(Chem.Mol(bytes.fromhex(held[k]['graph'])))['generic']
        h.update(atoms=atoms,ok=not reason,reject=reason,held=k in held)
        out[k]=h
    put(D/'chem.json',out)
    print(collections.Counter(v['reject'] for v in out.values()))
if __name__=='__main__':catalog()
