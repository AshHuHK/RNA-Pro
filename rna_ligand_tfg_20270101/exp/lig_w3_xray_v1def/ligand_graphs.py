"""Freeze named heavy ligand graph and stereo directly from the pinned host CCD library, never a target pose."""
import sys,os,csv,json,hashlib
from pathlib import Path
from rdkit import Chem,rdBase
assert os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).resolve().parent
A=D.parents[1]/'exp/lig_a42_audit';B=D.parent/'lig_b43_review'
sys.path.insert(0,'/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
from protenix.data.core import ccd
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    assert sha(D/'xray_confirm_inputs.tsv')=='1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec'
    verify={b:a for a,b in (x.split('  ',1) for x in (A/'ccd_sources.sha256').read_text().splitlines())}
    assert sha(ccd.RKDIT_MOL_PKL)==verify[str(ccd.RKDIT_MOL_PKL)]
    z={}
    for r in csv.DictReader((D/'xray_confirm_inputs.tsv').open(),delimiter='\t'):
        k=r['ccd'];q=ccd.get_component_rdkit_mol(k)
        assert q is not None and q.ref_conf_type=='rdkit'
        m=Chem.Mol(q); idx={i:n for n,i in q.atom_map.items()};assert len(idx)==q.GetNumAtoms()
        for a in m.GetAtoms():a.SetProp('a_name',idx[a.GetIdx()])
        Chem.SanitizeMol(m);m=Chem.RemoveHs(m)
        assert m.GetNumHeavyAtoms()==m.GetNumAtoms() and len(Chem.GetMolFrags(m))==1
        names=[a.GetProp('a_name') for a in m.GetAtoms()]
        assert len(set(names))==len(names)
        Chem.AssignStereochemistry(m,cleanIt=True,force=True)
        m.RemoveAllConformers()
        perms=m.GetSubstructMatches(m,uniquify=False,useChirality=True,maxMatches=10001)
        assert 0<len(perms)<=10000
        smiles=Chem.MolToSmiles(m,True)
        print(k,len(names),len(perms),smiles,Chem.FindMolChiralCenters(m,includeUnassigned=True),[str(b.GetStereo()) for b in m.GetBonds() if b.GetStereo()])
        z[k]=dict(graph=m.ToBinary().hex(),names=names,elements=[a.GetSymbol() for a in m.GetAtoms()],smiles=smiles,perms=perms,ref_conf_id=q.ref_conf_id,rdkit=rdBase.rdkitVersion)
    with (D/'graphs.json').open('x') as f:json.dump(z,f,sort_keys=True)
if __name__=='__main__':main()
