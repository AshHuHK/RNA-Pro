"""Typing only. No conformers or force-field energies."""
from contacts import *
from rdkit.Chem import AllChem,rdMolDescriptors
assert not (ROOT/'SHA256SUMS').exists()
rows_out=[]
for k in sorted(W):
    key=Q[k]['ccd']
    mol=Chem.Mol(graph(key))
    h=Chem.AddHs(mol)
    assert h.GetNumConformers()==mol.GetNumConformers()==0
    strict=rdMolDescriptors.CalcNumRotatableBonds(mol,rdMolDescriptors.NumRotatableBondsOptions.Strict)
    groups=list(systems(mol))
    row=dict(id=k,ccd=key,heavy=mol.GetNumAtoms(),formal_charge=Chem.GetFormalCharge(mol),
        n_aromatic_systems=len(groups),n_aromatic_rings=sum(len(g) for g in groups),
        strict_rotors=strict,mmff_coverage=AllChem.MMFFHasAllMoleculeParams(h),
        uff_coverage=AllChem.UFFHasAllMoleculeParams(h))
    rows_out.append(row)
save('typing.tsv',rows_out)
