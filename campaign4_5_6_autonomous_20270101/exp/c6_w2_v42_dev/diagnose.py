from pathlib import Path as P
import sys,csv
import torch
sys.path.insert(0,'pkg_hpolish_rna_v020')
from hpolish_rna.cif_io import read_cif
from hpolish_rna.polish import geometry
from hpolish_rna.energy_v31 import dist
for row in csv.DictReader(open('manifest.tsv'),delimiter='\t'):
 if row['panel']!='rnp':continue
 s=read_cif(P('../..')/row['raw']);g,_=geometry(s,'v4_allh',None,'off')
 d=dist(g.ref,g.rp)
 hot=torch.where(d<1.)[0]
 print(*list(row.values())[1:5], 'links',g.check(g.ref)['link_max'],'severe',len(hot))
 for idx in hot:
    i,j=g.rp[:,idx]; print(round(float(d[idx]),3),s.atom_name[i],s.res_id[i],s.res_name[j],s.res_id[j],s.atom_name[j])
