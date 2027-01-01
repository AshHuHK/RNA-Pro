"""Synthetic RNA geometry, covalent exclusions, determinism and rollback."""
import json
import math
import numpy as np
import pytest
import torch
from rdkit import Chem
from hpolish_rna import audit_cif,polish_bytes,polish_cif
from hpolish_rna.polish import deterministic,geometry
from hpolish_rna.cif_io import parse_cif
from hpolish_rna.cli import main
from hpolish_rna.energy_v31 import SUGAR
from hpolish_rna.energy_v4_riding_h import Geometry
from hpolish_rna.safety import BONDS,IDEAL

def adenine():
    """Numerical fixture built from regular rings, not a physical conformer."""
    names=["C1'","C2'","C3'","C4'","O4'"]
    z=np.array([0.,0.,1.])
    x={name:1.22*np.array([np.cos(i*2*np.pi/5),np.sin(i*2*np.pi/5),0.])
       for i,name in enumerate(names)}
    for name,(a,b,c) in SUGAR.items():
        if b not in x:a,b,c=c,a,b
        sign=np.sign(np.cross(x[a]-x[name],x[b]-x[name])[2]*IDEAL['A'][name])
        x[c]=x[name]+sign*z*1.44
    x["O5'"]=x["C5'"]+[0,1.42,0]
    x['P']=x["O5'"]+[0,1.55,0]
    for name,delta in [('OP1',[1.48,0,0]),('OP2',[0,1.48,0])]:
        x[name]=x['P']+delta
    v=x['N9']
    for a,dx,dy in [('C8',1.32,0),('N7',1.73,1.26),('C5',.66,2.05),('C4',-.41,1.26)]:
        x[a]=v+[dx,dy,0]
    p=x['C5'];vec=x['C5']-x['C4']
    r=np.array([[.5,-math.sqrt(.75),0],[math.sqrt(.75),.5,0],[0,0,1.]])
    for name in ('C6','N1','C2','N3'):
        vec=r@vec;p=p+vec;x[name]=p
    x['N6']=x['C6']+[0,1.35,0]
    return x

def cif(n=1,mirror=False,protein=None,ion=None,split=False):
    header="data_mock\n_entry.id mock\nloop_\n"+''.join('_atom_site.'+k+'\n' for k in
        'group_PDB id type_symbol label_atom_id label_comp_id label_asym_id label_entity_id label_seq_id Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv'.split())
    rows=[]
    for j in range(n):
        for name,v in adenine().items():
            x,y,z=v
            if mirror:z=-z
            chain='B' if split and j else 'A'
            rows.append(f'ATOM {len(rows)+1} {name[0]} "{name}" A {chain} 1 {1 if split else j+1} {x+25*j} {y} {z} 1 88.500')
    for p,kind,el,a,res,chain,entity in [(protein,'ATOM','C','CA','ALA','P',2),(ion,'HETATM','MG','MG','MG','I',3)]:
        if p is not None:
            rows.append(f'{kind} {len(rows)+1} {el} {a} {res} {chain} {entity} 1 {p[0]} {p[1]} {p[2]} 1 92.000')
    return (header+'\n'.join(rows)+'\n#\n').encode()

@pytest.mark.parametrize('mode',['v31','v4_allh'])
def test_ids_and_links(mode):
    raw=cif()
    buf,r=polish_bytes(raw,mode=mode)
    assert buf==raw and r['status']=='unchanged',r
    assert r['before']['chem']['pb_pass'] is None
    assert r['before']['link_count']==0
    for raw,why in [(cif(2),'RNA_LINK_BROKEN'),(cif(mirror=True),'RNA_SUGAR_STEREO')]:
        buf,r=polish_bytes(raw,mode=mode)
        assert buf==raw and r['status']=='rollback' and why in r['reasons'],r
    raw=cif(2,split=True)
    buf,r=polish_bytes(raw,mode=mode)
    assert buf==raw and r['before']['safe'] and r['before']['link_count']==0

def test_all_bases_and_finite_gradient():
    seq='ACGU'
    token=[];atoms=[];elements=[]
    for i,b in enumerate(seq):
        for a in sorted({atom for bond in BONDS[b] for atom in bond}):
            token.append(i);atoms.append(a);elements.append(a[0])
    xyz=np.random.default_rng(14).normal(size=(len(atoms),3)).astype(np.float32)
    with deterministic('cpu'):
        g=Geometry(xyz,seq,np.array(token),atoms,elements,BONDS,IDEAL,None)
        h=g.hydrogen
        x=g.ref.clone().requires_grad_()
        loc=h.coordinates(x)
        # Sugar 6 + OH per nt. Bases A4, C4, G4, U3. One 3' terminal OH.
        assert loc.shape==(44,3)
        assert h.donor.sum()==13
        lengths=torch.linalg.vector_norm(loc-x[h.parent],dim=-1)
        assert lengths.min()>.83 and lengths.max()<.99
        assert not torch.any(h.donor[h.heavy[0]] & h.acceptor[h.heavy[1]])
        adjacency=[{i} for i in range(len(x))]
        for i,j in torch.cat((g.bonds,g.links),1).t().tolist():
            adjacency[i].add(j);adjacency[j].add(i)
        for i,j in h.hh.t().tolist():assert int(h.parent[j]) not in adjacency[int(h.parent[i])]
        for i,j in h.heavy.t().tolist():
            assert all(j not in adjacency[k] for k in adjacency[int(h.parent[i])])
        loss=h.energy(x)
        loss.backward()
        assert loss.dtype==torch.float32 and torch.isfinite(x.grad).all() and x.grad.abs().max()>0
        shift=torch.tensor([5.,-2.,.45])
        assert torch.allclose(h.coordinates(x+shift),loc+shift,atol=2e-5)

@pytest.mark.parametrize('protein,ion',[([1.8,0,0],None),(None,[1.8,0,0])])
def test_frozen_partner(protein,ion):
    raw=cif(protein=protein,ion=ion)
    a,info=polish_bytes(raw,mode='v4_allh')
    b,other=polish_bytes(raw,mode='v4_allh')
    assert a==b and info==other
    assert 'error' not in info,info
    assert info['before']['nb15']>0
    assert parse_cif(a).xyz[-1].tobytes()==parse_cif(raw).xyz[-1].tobytes()
    assert (info['after']['safe'] and info['status']=='accepted') or a==raw

def test_multiple_ligand_copies():
    s=parse_cif(cif())
    x=np.vstack([s.xyz,np.array([[10,8,0],[10.4,8,0]],np.float32)])
    mols=[Chem.MolFromSmiles('C') for _ in range(2)]
    with deterministic('cpu'):
        g=Geometry(x,s.seq,np.r_[s.token,1,2],list(s.atom_name)+['C','C'],list(s.element)+['C','C'],BONDS,IDEAL,mols)
        check=g.check(g.ref,lambda _:dict(stereo_ok=True,pb_pass=True))
        assert check['ll20']==1 and not check['safe']

def test_cli(tmp_path,capsys):
    src=tmp_path/'a.cif';src.write_bytes(cif())
    out=tmp_path/'out.cif';receipt=tmp_path/'out.json'
    assert main(['polish','--in',str(src),'--out',str(out),'--mode','v4_allh','--audit-json',str(receipt)])==0
    assert src.read_bytes()==out.read_bytes()
    assert json.loads(receipt.read_text())['status']=='unchanged'
    assert main(['audit','--cif',str(src),'--ref',str(out)])==0
    with pytest.raises(ValueError):polish_cif(src,src)
    manifest=tmp_path/'manifest.tsv';manifest.write_text('id\tinput\nq\ta.cif\n')
    assert main(['batch','--manifest',str(manifest),'--out-dir',str(tmp_path/'run'),'--mode','v31'])==0
    assert (tmp_path/'run/q.cif').read_bytes()==src.read_bytes()
    manifest.write_text('id\tinput\n../outside\ta.cif\n')
    with pytest.raises(SystemExit):main(['batch','--manifest',str(manifest),'--out-dir',str(tmp_path/'bad')])
    assert not (tmp_path/'outside.cif').exists()

def test_probe_unavailable_and_invalid_bytes(tmp_path):
    for raw,reason in [(cif(),'PROBE_UNAVAILABLE'),(b'not CIF\n','CIF_SYNTAX')]:
        out,info=polish_bytes(raw,probe='on',tools=tmp_path)
        assert out==raw and reason in info['reasons'],info
