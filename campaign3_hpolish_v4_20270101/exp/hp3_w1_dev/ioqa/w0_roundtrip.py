"""Use only approved W0 L0 raw prediction arrays in the integration smoke test."""
import csv, hashlib, io, sys, os
from pathlib import Path
from collections import Counter
import numpy as np
from biotite import __version__ as biotite_version
from biotite.structure import AtomArray
from biotite.structure.io import pdbx
import gemmi
D=Path(__file__).resolve().parent
P=D.parent
T=P.parents[1]
assert D.name=='ioqa' and P.name=='hp3_w1_dev'
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
assert Path(os.environ['TMPDIR']).resolve().parent==D
sys.path.insert(0,str(P/'pkg_hpolish_rna'))
from hpolish_rna.cif_io import parse_cif
def sha(x):return hashlib.sha256(x).hexdigest()

def cif(z):
    a=AtomArray(len(z['token']))
    for k in ('atom_name','chain_id','res_name','res_id','element'):
        setattr(a,k,z[k].copy())
    a.hetero=~np.isin(a.res_name,list('ACGU'))
    a.coord=z['xyz'][0].copy()
    a.set_annotation('occupancy',np.ones(len(a),dtype=np.float32))
    a.set_annotation('b_factor',np.arange(len(a),dtype=np.float32)%100)
    block=pdbx.CIFBlock({'entry':pdbx.CIFCategory({'id':'io_roundtrip'})})
    f=pdbx.CIFFile({'test_predicted_by_protenix':block})
    pdbx.set_structure(f,a,include_bonds=False)
    tab=f.block['atom_site']
    tab['label_entity_id']=np.where(a.hetero,'2','1')
    # Preserve 32-bit values without an external file-format rounding step.
    for i,key in enumerate(('Cartn_x','Cartn_y','Cartn_z')):
        tab[key]=np.asarray([format(q,'.9g') for q in a.coord[:,i]])
    return f.serialize().encode('utf-8')
records=[]
links=[]
for model in ('v1def','v2'):
    F=T/'exp'/('lig_w0_'+model)
    wanted={line.split()[1].removeprefix('./'):line.split()[0] for line in (F/'SHA256SUMS').read_text().splitlines() if line.endswith('/L0/raw.npz')}
    for k in ('7E9I','7EOI','7TD7','8Q6N','8U5J','9BZC','8D28','8KHH'):
        for seed in ('20270101','20270102','20270103'):
            key=f'results/{k}/{seed}/L0/raw.npz'
            raw=(F/key).read_bytes()
            assert sha(raw)==wanted[key]
            with np.load(io.BytesIO(raw),allow_pickle=False) as src:
                z={x:src[x] for x in ('xyz','token','res_name','atom_name','res_id','chain_id','element')}
            assert z['xyz'].dtype==np.float32 and z['xyz'].shape==(1,len(z['token']),3)
            text=cif(z)
            parsed=parse_cif(text)
            for name in ('token','res_name','atom_name','res_id','chain_id','element'):
                assert np.array_equal(z[name],getattr(parsed,name)),(model,k,seed,name)
            assert parsed.xyz.tobytes()==z['xyz'][0].tobytes(),(model,k,seed)
            assert parsed.render(parsed.xyz)==text
            assert len(parsed.ligands)==1 and parsed.n_ions==parsed.n_protein==0
            nxt=parsed.xyz.copy()
            nxt[::19,0]+=np.float32(.0078125)
            nxt[::17,2]-=np.float32(.00390625)
            changed=parsed.render(nxt);other=parse_cif(changed)
            assert other.xyz.tobytes()==nxt.tobytes() and other.render(other.xyz)==changed
            assert other.seq==parsed.seq and other.ligands==parsed.ligands
            before=gemmi.cif.read_string(text).sole_block().find_mmcif_category('_atom_site.')
            after=gemmi.cif.read_string(changed).sole_block().find_mmcif_category('_atom_site.')
            assert list(before.tags)==list(after.tags)
            noncoords=[j for j,t in enumerate(before.tags) if not t.lower().startswith('_atom_site.cartn_')]
            assert all(u[j]==v[j] for u,v in zip(before,after,strict=True) for j in noncoords)
            links.append(f"{sha(raw)}  {(F/key).relative_to(T.parent)}")
            records.append(dict(model=model,id=k,seed=seed,n=len(nxt),nt=len(parsed.seq),n_rna=parsed.n_rna,
                changed_scalars=int(np.count_nonzero(nxt!=parsed.xyz)),noop_bitwise=1,metadata_equal=1,
                input_cif_sha=sha(text),output_cif_sha=sha(changed),xyz_sha=sha(nxt.tobytes())))
    print(model,len(records),flush=True)
assert len(records)==48
buf=io.StringIO()
writer=csv.DictWriter(buf,list(records[0]),delimiter='\t',lineterminator='\n')
writer.writeheader();writer.writerows(records)
for name,body in [('roundtrip.tsv',buf.getvalue()),('w0_inputs.sha256','\n'.join(links)+'\n')]:
    if sys.argv[1:]==['--emit']:
        assert not (D/'SHA256SUMS').exists()
        with (D/name).open('xb') as f:f.write(body.encode())
    else:assert (D/name).read_bytes()==body.encode()
print('numpy',np.__version__,'gemmi',gemmi.__version__,'biotite',biotite_version)
print('n_atoms',sum(q['n'] for q in records),'n_changed_fields',sum(q['changed_scalars'] for q in records))
