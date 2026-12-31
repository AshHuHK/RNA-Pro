"""Audit the covalent graph of the four RNA monomers. Conservative gross-outlier counters."""
import numpy as np
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
def export():
    import gemmi
    p=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/common/components.cif')
    raw=p.read_bytes()
    mon={}
    for base in 'GUAC':
        idx=raw.index(('\ndata_'+base+'\n').encode())+1
        end=raw.index(b'\ndata_',idx+1)
        blk=gemmi.cif.read_string(raw[idx:end]).sole_block()
        elems={r.str(0):r.str(1) for r in blk.find('_chem_comp_atom.',['atom_id','type_symbol'])}
        mon[base]=[[r.str(0),r.str(1)] for r in blk.find('_chem_comp_bond.',['atom_id_1','atom_id_2']) if elems[r.str(0)]!='H' and elems[r.str(1)]!='H']
        assert len(mon[base])>=20
    (HERE/'ccd.json').write_text(json.dumps(dict(source=str(p),sha256=hashlib.sha256(raw).hexdigest(),atoms=mon),indent=1)+'\n')
def audit(x,seq):
    mon=json.loads((HERE/'ccd.json').read_text())['atoms']
    out=[]; lengths=[];nmiss=0
    for i,b in enumerate(seq):
        for u,v in mon[b]:
            if (i,u) not in x or (i,v) not in x:
                if 'OP3' not in (u,v):nmiss+=1
                continue
            length=float(np.linalg.norm(x[i,u]-x[i,v]))
            lengths.append(length)
            if not 1.0<=length<=2.0:out.append([i,u,v,length])
    return dict(bonds=len(lengths),bond_min=min(lengths),bond_max=max(lengths),missing_intra=nmiss,
                outliers=len(out),intra_out=out)
if __name__=='__main__':export()
