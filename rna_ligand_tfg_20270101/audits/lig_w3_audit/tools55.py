"""Wave 3 audit helpers. Historical sources are immutable."""
import os,sys,hashlib,csv,json,collections,itertools,math,ast
from pathlib import Path
import numpy as np
import gemmi
from scipy.spatial.distance import cdist,pdist
from scipy.spatial import cKDTree
from statistics import mean
from functools import lru_cache
D=Path(__file__).resolve().parent
T=D.parents[1];E=T/'exp'
B=E/'lig_w3_xray_v1def';P=E/'lig_w3_xray_v2';EAR=E/'lig_w3_early_tfg'
OLD=D.parent/'lig_w2_audit';sys.path.insert(0,str(OLD))
from common import rows,load,read,digest,dump,verify,sha,eq,stop,B43,B46,B49,I,C,U,A,A48,W,MM
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
SEEDS3=range(20270121,20270124)
MODELS=['v2','v1def']
def writable(q):
    assert any(q.resolve().is_relative_to(f) and not (f/'SHA256SUMS').exists() for f in (D,B))
    stop();q.parent.mkdir(parents=True,exist_ok=True)
def put(q,v):
    writable(q)
    with q.open('x') as h:h.write(dump(v)+'\n')
def table(q,rr):
    writable(q);assert rr
    with q.open('x') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rr for k in r)),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rr:w.writerow({k:dump(v) if type(v) in (list,dict,tuple) else v for k,v in r.items()})
def checkp(q,h):
    assert sha(q)==h,q
    return q
CAL=MM.parents[1]/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
checkp(CAL,'66b99fab2a2a38e5c262894a3b2dc386aeafd5832185c099d8d72face353c6f9')
IDS=dict(zip('7WIE 8HB8 8K7W 7EDL 7V9E 7V2Z 8JOZ 8TG4 8IPM 8KBF 9BUN 8QMH'.split(),'7DG NMN 2ZY GET GUN ATP SFG 9SO SFG OJC FH8 W53'.split(),strict=True))
@lru_cache(None)
def dates():
    r=collections.defaultdict(list)
    with CAL.open() as h:
        for row in csv.DictReader(h):
            if row['Entry ID'] in IDS:r[row['Entry ID']].append(row['Release Date'])
    return r
def structure(k):
    assert k in IDS
    day,=dates()[k]; assert '2021-09-30'<day<='2025-06-30'
    file=MM/(k+'.cif');assert file.resolve().parent==MM.resolve()
    b=gemmi.cif.read_file(str(file)).sole_block();assert b.name==k
    assert rows(b,'exptl','method')==[('X-RAY DIFFRACTION',)]
    assert [v for i,v in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[day]
    return b,sha(file),day
def assembly(b):
    ops={}
    for a,*raw in rows(b,'pdbx_struct_oper_list','id '+' '.join('matrix[%d][%d]'%(i,j) for i in [1,2,3] for j in [1,2,3])+' vector[1] vector[2] vector[3]'):
        rot=np.array(raw[:9],float).reshape(3,3)
        assert np.allclose(rot.T@rot,np.eye(3),atol=1e-5) and np.linalg.det(rot)>0.
        ops[a]=(rot,np.array(raw[9:],float))
    order=[(h,o) for n,z,cs in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if n=='1' for o in z.split(',') for h in cs.split(',')]
    assert all(o in ops for h,o in order) and len(set(order))==len(order)>0
    return order,ops
def composition(b):
    ent=dict(rows(b,'struct_asym','id entity_id'))
    pol={e:(kind,''.join(s.split())) for e,kind,s in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code_can')}
    lig=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    return ent,pol,lig
def atomdata(b):
    raw=collections.defaultdict(dict);other=collections.defaultdict(list);choice={}
    for h,i,n,e,x,y,z,occ,c,al,m in rows(b,'atom_site','label_asym_id label_seq_id label_atom_id type_symbol Cartn_x Cartn_y Cartn_z occupancy label_comp_id label_alt_id pdbx_PDB_model_num'):
        if m!='1' or e in ('H','D'):continue
        v=float(occ);key=(int(i or 0),n)
        if v<1 or al:other[h].append([*key,v,al])
        if v<=0:continue
        pref=(v,al in ('','A'))
        if (h,key) in choice and choice[h,key]>=pref:continue
        choice[h,key]=pref
        raw[h][key]=(np.array([x,y,z],float),c,e.upper())
    return raw,other
def copies(b,key):
    ent,pol,lig=composition(b)
    order,ops=assembly(b)
    rna=[];prot=[];lgs=[]
    for h,o in order:
        e=ent[h]
        if e in pol:
            assert pol[e][0] in ('polyribonucleotide','polypeptide(L)')
            (rna if pol[e][0]=='polyribonucleotide' else prot).append((h,o,pol[e][1]))
        elif lig.get(e)==key:lgs.append((h,o,key))
    return rna,prot,lgs
def place(raw,ops,copy):
    a,o,_=copy;r,v=ops[o]
    return {k:r@t[0]+v for k,t in raw[a].items()}
