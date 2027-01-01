"""No labels or target-specific switches. Positions are zero-based, half-open."""
import hashlib
import numpy as np
import torch
from protenix.data.core import ccd
from rdkit import Chem
def layout_xray(kw,atoms,row):
    feat=kw['input_feature_dict']
    arr={k:np.asarray(getattr(atoms,k),dtype='U') for k in ('atom_name','res_name','chain_id','element')}
    arr.update(res_id=np.asarray(atoms.res_id,dtype=np.int64),
               token=feat['atom_to_token_idx'].cpu().numpy().astype('int64'))
    rna=row['seq'].split(',')
    protein=row['protein'].split(',') if row['protein'] else []
    lig=row['ccd']
    cc=int(row['n_lig'])
    q=ccd.get_component_rdkit_mol(lig)
    assert q and q.ref_conf_id>=0 and q.ref_conf_type=='rdkit'
    m=Chem.Mol(q)
    Chem.SanitizeMol(m)
    atoms_per=q.GetNumHeavyAtoms()
    assert not (set(arr['element'])&{'H','D'})
    assert torch.isfinite(feat['ref_pos']).all()
    specs=[('rna',s) for s in rna]+[('protein',s) for s in protein]+[('ligand',lig)]*cc
    chains=list(dict.fromkeys(arr['chain_id'].tolist()))
    assert len(chains)==len(specs)
    layout=[]
    i=t=0
    totals=dict(rna=0,protein=0,ligand=0)
    for ch,(kind,value) in zip(chains,specs,strict=True):
        n=int(np.sum(arr['chain_id']==ch)); j=i+n
        assert (arr['chain_id'][i:j]==ch).all()
        tokens=arr['token'][i:j]
        end=t+(atoms_per if kind=='ligand' else len(value))
        assert sorted(set(tokens))==list(range(t,end))
        if kind=='ligand':
            assert n==atoms_per and set(arr['res_name'][i:j])=={value}
            assert len(set(arr['atom_name'][i:j]))==atoms_per
            assert torch.all(feat['ref_mask'][i:j]>0)
        elif kind=='rna':
            assert all(value[u-t]==v for u,v in zip(tokens,arr['res_name'][i:j]))
        else:
            from Bio.SeqUtils import seq1
            assert all(seq1(v)==value[u-t] for u,v in zip(tokens,arr['res_name'][i:j]))
        layout.append(dict(kind=kind,chain=ch,atoms=[i,j],tokens=[t,end]))
        totals[kind]+=n
        i=j;t=end
    assert i==len(atoms)
    return arr,dict(n_rna=totals['rna'],n_lig=totals['ligand'],n_protein=totals['protein'],n_mg=0,
        copies=cc,chain_layout=layout,ref_conf_id=q.ref_conf_id,ref_conf_type=q.ref_conf_type,
        canonical_smiles=Chem.MolToSmiles(m,canonical=True,isomericSmiles=True),
        atoms_sha={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arr.items()})
