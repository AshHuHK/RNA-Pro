"""Reference frame feasibility from public assembly #1. No scoring or fitted poses."""
from gate import *
import numpy as np
F=np.float32
audit={r['id']:r for r in read(D/'audit.tsv') if r['status']=='PROPOSE'}
ops={(z['id'],z['op']):(np.asarray(z['matrix'].split(','),F).reshape(3,3),np.asarray(z['translation'].split(','),F)) for z in read(D/'operators.tsv')}
frames=[]
for k,r in audit.items():
    b=opening(k)
    raw=defaultdict(dict)
    for a,c,i,n,e,alt,occ,x,y,z,model in rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'):
        if model!='1' or e in ('H','D') or F(occ)<=0:continue
        ix=(i,n)
        key=(F(occ),alt in ('','A'))
        if ix not in raw[a] or key>raw[a][ix][0]:raw[a][ix]=(key,np.asarray([x,y,z],F))
    def build(copies,marker=None):
        pts=[]
        for code in copies:
            a,o=code.split('@')
            rotation,shift=ops[k,o]
            for (i,n),(pr,q) in raw[a].items():
                if marker is None or n==marker:pts.append(rotation@q+shift)
        return np.asarray(pts,dtype=F).reshape(-1,3)
    ca=build([a for a in r['protein'].split(',') if a],'CA')
    c1=build(r['RNA'].split(','),"C1'")
    ligands=r['lig_asym'].split(',')
    def rank(p):return np.linalg.matrix_rank(p-p.mean(0)) if len(p) else 0
    for site in [[x] for x in ligands]+([ligands] if len(ligands)>1 else []):
        lig=build(site)
        def shell(v):return v[np.linalg.norm(v[:,None]-lig[None,:],axis=2).min(1)<=F(10)]
        a=shell(c1);u=shell(ca);both=np.vstack((a,u))
        frames.append(dict(id=k,ligand=','.join(site),C1_total=len(c1),C1_10=len(a),CA_total=len(ca),CA_10=len(u),
              RNA_rank=rank(a),all_rank=rank(both),RNA_frame=int(rank(a)>=2),all_frame=int(rank(both)>=2)))
assert all(r['all_frame']==1 for r in frames)
assert {r['id'] for r in frames if not r['RNA_frame']}=={'8TG4'}
put('anchors.tsv',table(frames))
print(table(frames),end='')
