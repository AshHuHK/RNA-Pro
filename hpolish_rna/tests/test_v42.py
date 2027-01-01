"""V4.2 prediction-only invariants on synthetic single-residue examples."""
import json
import numpy as np
import pytest
import torch
from test_polish import adenine,cif
from hpolish_rna import polish_bytes
from hpolish_rna.cif_io import parse_cif
from hpolish_rna.cli import main
from hpolish_rna.polish import deterministic,geometry
from hpolish_rna.energy_v31 import dist
from hpolish_rna.energy_v42 import clean_atoms

def interface():
    table=cif().decode().split('#')[0]
    origin=adenine()['P']
    rows=[]
    for n,offset in [(1,0.),(2,24.)]:
        for name,r in zip(('N','CA','C','O','CB','OG'),
            [(0,5.44,0),(0,4.1,0),(-1.5,4.1,0),(-2.7,4.1,0),(0,2.6,0),(0,1.2,0)]):
            x,y,z=origin+np.array(r)+[offset,0.,0.]
            rows.append(f'ATOM {100+len(rows)} {name[0]} {name} SER P 2 {n} {x} {y} {z} 1 88.500')
    return (table+'\n'.join(rows)+'\n#\n').encode()

def test_masks_and_serialization():
    s=parse_cif(interface())
    with deterministic('cpu'):
        g,_=geometry(s,'v42_rnp',None,'off')
        i=s.n_rna+5
        assert g.movable==[i]
        assert g.frozen[g.backbone].all()
        assert not g.clean[(s.atom_name[:s.n_rna]=='P')].item()
        assert torch.equal(clean_atoms(g),g.clean)
        assert torch.all(dist(g.ref,g.contact)>0)
        u=torch.zeros((s.n_rna+1,3))
        u[-1]=torch.tensor([500.,0.,0.])
        changed=g.xyz(u)
        assert .349<float(torch.linalg.vector_norm(changed[i]-g.ref[i]))<.35
        assert torch.equal(changed[g.frozen],g.ref[g.frozen])
        assert parse_cif(s.render(changed.numpy(),sidechain=g.movable)).xyz.tobytes()==changed.numpy().tobytes()
        with pytest.raises(ValueError):s.render(changed.numpy())
        with pytest.raises(ValueError):s.render(changed.numpy(),sidechain=[s.n_rna])
        wrong=g.ref.clone()
        wrong[i]=wrong[i-1]
        assert g.check(wrong)['protein']['bond_bad']>0
        assert not g.check(wrong)['safe']
        wrong=g.ref.clone()
        wrong[i,1]+=.31
        assert g.check(wrong)['protein']['new_clashes']>0 or g.check(wrong)['protein']['bond_bad']>0
        with pytest.raises(AssertionError):
            wrong[g.backbone[0],0]+=.1
            g.check(wrong)

def test_restart_and_determinism():
    data=interface()
    a,ra=polish_bytes(data,mode='v42_rnp')
    b,rb=polish_bytes(data,mode='v42_rnp')
    assert a==b and ra==rb
    assert 'error' not in ra
    assert ra['after']['protein']['backbone_cb_max']==0
    assert ra['after']['protein']['sidechain_max']<=.35
    assert ra['after']['protein']['new_clashes']==0
    assert [s['oh_rescanned'] for s in ra['stages']]==[0,2,0]
    if ra['status']=='rollback':assert a==data
    out,report=polish_bytes(data)
    assert report['mode']=='v42_allh'
    assert report['after']['protein']['protein_max']==0
    assert parse_cif(out).xyz[-12:].tobytes()==parse_cif(data).xyz[-12:].tobytes()

def test_cli_and_aliases(tmp_path):
    src=tmp_path/'raw.cif'
    src.write_bytes(cif())
    for i,(args,expected) in enumerate([
          ([], 'v42_allh'),(['--rnp-sidechain','off'],'v42_allh'),
          (['--rnp-sidechain','on'],'v42_rnp'),(['--mode','v42_rnp'],'v42_rnp')]):
        rec=tmp_path/f'{i}.json'
        assert main(['polish','--in',str(src),'--out',str(rec)+'.cif','--audit-json',str(rec),*args])==0
        assert json.loads(rec.read_text())['mode']==expected
    with pytest.raises(SystemExit):
        main(['polish','--in',str(src),'--out',str(src)+'x','--mode','v31','--rnp-sidechain','on'])
    with pytest.raises(ValueError):polish_bytes(src.read_bytes(),mode='v42_allh',device='cuda')
