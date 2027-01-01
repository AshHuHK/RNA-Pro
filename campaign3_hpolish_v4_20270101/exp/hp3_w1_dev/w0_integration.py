"""End-to-end package parity on full-precision W0 CIF representations."""
from pathlib import Path
import hashlib,os,sys,csv,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io import pdbx
D=Path(__file__).resolve().parent;TEAM=D.parents[1]
sys.path[:0]=[str(D/'pkg_hpolish_rna'),str(TEAM/'audits/lig_w0_triage/runtime/pb')]
from hpolish_rna import polish_bytes
from hpolish_rna.cif_io import parse_cif
from hpolish_rna.polish import encode_json
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def cif(z):
    a=AtomArray(len(z['token']))
    for k in ('atom_name','chain_id','res_name','res_id','element'):
        setattr(a,k,z[k].copy())
    a.hetero=~np.isin(a.res_name,list('ACGU'))
    a.coord=z['xyz'][0].copy()
    a.set_annotation('occupancy',np.ones(len(a),dtype=np.float32))
    a.set_annotation('b_factor',np.arange(len(a),dtype=np.float32)%100)
    f=pdbx.CIFFile({'pred':pdbx.CIFBlock({'entry':pdbx.CIFCategory({'id':'prediction'})})})
    pdbx.set_structure(f,a,include_bonds=False)
    tab=f.block['atom_site']
    tab['label_entity_id']=np.where(a.hetero,'2','1')
    for i,key in enumerate(('Cartn_x','Cartn_y','Cartn_z')):
        tab[key]=np.asarray([format(q,'.9g') for q in a.coord[:,i]])
    return f.serialize().encode()
def one(row):
    assert not any((TEAM/q).exists() for q in ('PAUSE','STOP'))
    raw=(TEAM/row['raw']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row['raw_sha']
    with np.load(TEAM/row['raw'],allow_pickle=False) as z:buf=cif(dict(z))
    s=parse_cif(buf)
    result=[]
    for version,mode in [('v4_a','v4_allh'),('v31','v31')]:
        path=Path(version)/row['base']/row['target']/row['seed']
        before=D/'poses'/path
        out=D/'integration'/path
        out.mkdir(exist_ok=True,parents=True)
        if not (out/'raw.cif').exists():(out/'raw.cif').write_bytes(buf)
        outbuf,report=polish_bytes(buf,mode=mode,pb='on')
        data=encode_json(report)
        (out/'receipt.json').write_bytes(data)
        (out/'polished.cif').write_bytes(outbuf)
        q=parse_cif(outbuf)
        with np.load(before/'with_rollback.npz',allow_pickle=False) as z:y=z['xyz'][0]
        assert s.render(q.xyz)==outbuf
        if report['status'] in ('unchanged','rollback'):assert outbuf==buf
        ok=not report.get('error') and y.tobytes()==q.xyz.tobytes()
        result.append((str(path),report['status'],','.join(report['reasons']),ok,float(abs(y-q.xyz).max()),hashlib.sha256(outbuf).hexdigest()))
    return result
if __name__=='__main__':
    rows=list(csv.DictReader(open(D/'score/w0.tsv'),delimiter='\t'))
    if len(sys.argv)>1:rows=rows[int(sys.argv[1]):int(sys.argv[2])]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for values in pool.map(one,rows):
            for row in values:print(*row,sep='\t',flush=True)
