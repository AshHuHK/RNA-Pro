"""Exercise the installed Protenix CIFWriter on a synthetic mixed AtomArray."""
import hashlib, inspect, sys, os
from pathlib import Path
D=Path(__file__).resolve().parent
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
assert Path(os.environ['TMPDIR']).resolve().parent==D
os.environ['PROTENIX_ROOT_DIR']=str(D/'cache')
os.chdir(D)
sys.path.insert(0,str(D.parent/'pkg_hpolish_rna'))
import numpy as np
from hpolish_rna.cif_io import parse_cif
from biotite.structure import AtomArray
from protenix.data.utils import CIFWriter
rows=[]
for chain,ent,seq in [('P','1',['GLY','ALA']),('B','2',['G','U']),('A','2',['G','U']),
                      ('Z','3',['LIG']),('Y','3',['LIG']),('M','4',['MG']),('S','5',['K'])]:
    for i,r in enumerate(seq,1):
        atoms={'1':('N','CA','C','O'),'2':("P","C1'","O5'","O3'"),'3':('C01','N02','O03'),
               '4':('MG',),'5':('K',)}[ent]
        for name in atoms:
            rows.append((chain,ent,i,r,name,name if ent in ('4','5') else name[0],ent not in ('1','2')))
a=AtomArray(len(rows))
for col,values in zip(['chain_id','label_entity_id','res_id','res_name','atom_name','element','hetero'],zip(*rows)):
    a.set_annotation(col,np.array(values))
a.set_annotation('label_asym_id',a.chain_id.copy())
a.set_annotation('b_factor',np.arange(len(rows),dtype=np.float32))
a.coord=np.arange(len(rows)*3,dtype=np.float32).reshape(-1,3)/np.float32(8)
raw=CIFWriter.to_mmcif_string(a,{'1':'polypeptide(L)','2':'polyribonucleotide'},'synthetic').encode('utf-8')
s=parse_cif(raw)
assert (s.seq,s.chain_lengths,s.n_rna,s.n_protein,s.n_ions)==('GUGU',(2,2),16,8,2)
assert s.ligands==[('LIG',16,19),('LIG',19,22)]
assert s.render(s.xyz)==raw and s.chain_id[0]=='B' and s.chain_id[8]=='A'
xyz=s.xyz.copy()
xyz[:22,1]+=np.float32(.013)
result=s.render(xyz)
assert parse_cif(result).xyz.tobytes()==xyz.tobytes()
print('writer_source_sha',hashlib.sha256(Path(inspect.getsourcefile(CIFWriter)).read_bytes()).hexdigest())
print('synthetic_cif_sha',hashlib.sha256(raw).hexdigest(),'edited_cif_sha',hashlib.sha256(result).hexdigest())
print('RNA_chains',s.chain_lengths,'ligands',s.ligands,'protein_atoms',s.n_protein,'ions',s.n_ions)
