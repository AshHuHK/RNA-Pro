"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD. Exact S3B_CPU_1 input contract. No model or data readers."""
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import zipfile
import numpy as np

TAG='NON_PRODUCTION_RESEARCH · Stage 2 HOLD'
META=set('tag protocol slot release_date cutoff mode n_atoms n_tokens axis_sha256 ccd_version query_rows templates infer_sha256 topo_sha256 infer topo'.split())
PUBLIC={"STAGE3B_SMOKE_INTERFACE.md":"52f7c4d5ece0674e337320d7485e6ffe38de34ac0e79818778a8be3392fc81ed","meta.json":"9d0707c598cfc645d431059fc4e21e5747d72b0a1122efe4028f5cb6fbc2e46e","infer.npz":"dfa660f45b1ab5f885c6b57569d159736d4148e399d3e5b83ccfcdd5e9fe1d4d","topo.npz":"4b25b90dcc7ba1b461d01d6af640e90892f81213c3efe4fad9ef3ac364a5e35a"}
TRIO={k:v for k,v in PUBLIC.items() if not k.endswith('.md')}
AXIS='7c797c3ac4510128ba3c42bd798902df3604ea4d17e599e90c71880d563641d4'
SMOKE=Path(__file__).resolve().parents[3]/'codex_E1/stage3b_smoke_v1'
COUNTS='prot_pair_num_alignments prot_unpair_num_alignments rna_pair_num_alignments rna_unpair_num_alignments'.split()
def need(ok,why):
    if not ok:
        raise ValueError(TAG+' | '+why)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def hashed(a):
    return sha(a.tobytes(order='C'))
def axis_hash(g):
    return sha('|'.join(f'{int(i)}:{s}' for i,s in zip(g['res_index'],g['atom_name'],strict=True)).encode('ascii'))
def valid(h):
    return type(h) is str and re.fullmatch('[0-9a-f]{64}',h) is not None
def unique(pairs):
    need(len(pairs)==len(dict(pairs)),'repeated JSON key')
    return dict(pairs)
def parse(payload):
    def reject(_):raise ValueError('nonfinite JSON')
    return json.loads(payload.decode('utf8'),object_pairs_hook=unique,parse_constant=reject)
def directory_fd(path):
    p=Path(path)
    need(p.is_absolute() and '..' not in p.parts and p.anchor=='/','canonical directory')
    flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECTORY|os.O_CLOEXEC
    need(p!=Path('/'),'refuse fs root')
    fd=os.open('/',flags|os.O_PATH)
    try:
        for depth,part in enumerate(p.parts[1:],1):
            nxt=os.open(part,flags if depth==len(p.parts)-1 and p!=SMOKE else (flags|os.O_PATH),dir_fd=fd)
            os.close(fd)
            fd=nxt
        return fd
    except BaseException:
        os.close(fd)
        raise
def reserve(directory):
    path=Path(directory)
    need(path.name not in ('','.','..'),'output name')
    fd=directory_fd(path.parent)
    try:
        os.mkdir(path.name,mode=0o700,dir_fd=fd)
    finally:
        os.close(fd)
    return path
def locked(fd,name,expected,bound):
    need(name in tuple(PUBLIC) and valid(expected),'untrusted file')
    f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
    with os.fdopen(f,'rb') as stream:
        st=os.fstat(stream.fileno())
        need(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and 0<st.st_size<=bound,'file size/type')
        value=stream.read(bound+1)
        need(len(value)==st.st_size and sha(value)==expected,'untrusted digest')
        return value
def layout(t,a,b):
    def make(groups):
        return {k:(np.dtype(dt),shape) for dt,shape,fields in groups for k in fields.split()}
    return (make([('<i8',(t,),'residue_index token_index asym_id entity_id sym_id has_frame'),
                  ('<i8',(a,),'atom_to_token_idx atom_to_tokatom_idx ref_mask ref_charge ref_space_uid distogram_rep_atom_mask is_ligand'),
                  ('<i8',(a,128),'ref_element'),('<i8',(a,4,64),'ref_atom_name_chars'),('<i8',(1,t),'msa'),
                  ('<f4',(t,32),'restype profile'),('<f4',(t,),'deletion_mean'),('<f4',(1,t),'has_deletion deletion_value'),
                  ('<f4',(t,t),'token_bonds'),('<f4',(a,3),'ref_pos')]),
            make([('<U4',(a,),'atom_name'),('<U3',(a,),'res_name'),('<U2',(a,),'element'),
                  ('<U8',(a,),'chain_id'),('<U7',(a,),'mol_type'),
                  ('<i8',(a,),'res_index res_id asym_id_int'),('|b1',(a,),'backbone_cb rna protein heavy legal_sidechain is_rna'),
                  ('<i8',(b,2),'bonds')]))
def wire_layout(t,a,b):
    spec,top=layout(t,a,b)
    spec.update(frame_atom_index=(np.dtype('<i8'),(t,3)))
    for k in 'is_protein is_rna is_dna mol_id mol_atom_index entity_mol_id pae_rep_atom_mask plddt_m_rep_atom_mask modified_res_mask'.split():
        spec[k]=(np.dtype('<i8'),(a,))
    for k in COUNTS:spec[k]=(np.dtype('<i4'),())
    need(len(spec)==37 and len(top)==15,'wire width')
    return spec,top
def unpack(data,spec,table):
    need(type(table) is dict and table.keys()==spec.keys(),'descriptor keys')
    hashes={}
    for k,(dtype,shape) in spec.items():
        d=table[k]
        need(type(d) is dict and set(d)=={'dtype','shape','sha256'} and type(d['shape']) is list and
             all(type(x) is int for x in d['shape']) and tuple(d['shape'])==shape and d['dtype']==dtype.str,'descriptor '+k)
        hashes[k]=d['sha256']
    need(type(hashes) is dict and hashes.keys()==spec.keys() and all(valid(h) for h in hashes.values()),'array pins')
    out={}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(len(z.infolist())==len(spec) and set(z.namelist())=={k+'.npy' for k in spec} and
             z.comment==b'' and data.startswith(b'PK\x03\x04') and data[-22:-18]==b'PK\x05\x06','NPZ inventory')
        for key,(dtype,shape) in spec.items():
            entry=z.getinfo(key+'.npy')
            size=dtype.itemsize*math.prod(shape)
            need(size<entry.file_size<=size+1024 and not entry.comment and not entry.flag_bits&1 and
                 entry.compress_type in (0,8),'NPZ limits')
            fh=io.BytesIO(z.read(entry))
            need(np.lib.format.read_magic(fh)==(1,0),'NPY version')
            dims,fortran,dt=np.lib.format.read_array_header_1_0(fh,max_header_size=1024)
            need(not fortran and dims==shape and dt.str==dtype.str and dt==dtype and not dt.hasobject and fh.tell()+size==entry.file_size,'NPY schema '+key)
            payload=fh.read(size)
            need(sha(payload)==hashes[key],'array digest '+key)
            arr=np.frombuffer(payload,dtype=dtype).reshape(shape).copy()
            if dtype.kind=='f':need(np.isfinite(arr).all(),'nonfinite '+key)
            if dtype.kind=='b':need(np.frombuffer(payload,dtype=np.uint8).max(initial=0)<=1,'bool bytes')
            if dtype.kind=='U':
                need(all(re.fullmatch(r"[A-Za-z0-9_+*'\-]{1,8}",x) for x in arr.tolist()) and
                     np.array(arr.tolist(),dtype=dtype).tobytes()==payload,'discrete labels')
            out[key]=arr
    return out
def semantic(f,g,t,a):
    for key in ('ref_space_uid','ref_charge','residue_index','entity_id','sym_id'):
        need(np.all((f[key]>=-(2**31))&(f[key]<2**31)),'int32 range '+key)
    need(np.all((f['ref_charge']>=-128)&(f['ref_charge']<=127)),'charge range')
    for name in ['restype','ref_element','ref_atom_name_chars']:
        arr=f[name]
        need(((arr==0)|(arr==1)).all() and (arr.sum(-1)==1).all(),'one-hot '+name)
    for name in ['has_frame','distogram_rep_atom_mask','ref_mask','token_bonds','is_ligand']:
        need(np.isin(f[name],(0,1)).all(),'binary '+name)
    need(np.array_equal(f['token_bonds'].T,f['token_bonds']),'symmetric bonds')
    need(np.array_equal(f['msa'],f['restype'].argmax(1)[None]) and f['profile'].tobytes()==f['restype'].tobytes() and
         all(not f[k].view(np.uint32).any() for k in ('deletion_mean','deletion_value','has_deletion')),'query-only MSA')
    token=np.arange(t)
    idx=f['atom_to_token_idx']
    atom=f['atom_to_tokatom_idx']
    need(((idx>=0)&(idx<t)).all(),'token range')
    need(np.array_equal(f['token_index'],token) and np.array_equal(idx[f['distogram_rep_atom_mask']==1],token) and
         np.all(idx[:-1]<=idx[1:]) and np.all((atom>=0)&(atom<24)) and np.unique(idx*24+atom).size==a,'token axis')
    chain=f['asym_id']
    need(np.all(chain>=0) and
         np.array_equal(g['asym_id_int'],chain[idx]) and np.array_equal(g['res_id'],f['residue_index'][idx]),'axis mapping')
    rid=g['res_index']
    need(rid[0]==0 and np.isin(np.diff(rid),(0,1)).all() and np.array_equal(g['is_rna'].astype(bool),g['is_rna']),'residue axes')
    need(np.all(g['heavy']) and np.array_equal(g['rna'],g['mol_type']=='rna') and
         np.array_equal(g['protein'],g['mol_type']=='protein') and np.all(g['is_rna'][g['rna']]) and
         not np.any(g['protein']&g['is_rna'].astype(bool)) and
         np.isin(g['mol_type'],['rna','protein','dna','ligand']).all(),'topology type')
    bb=g['protein']&np.isin(g['atom_name'],['N','CA','C','O','OXT','CB'])
    need(np.array_equal(bb,g['backbone_cb']) and not np.any(g['legal_sidechain']&(~g['protein']|bb)),'permissions')
    chars=np.asarray([[min(63,max(0,ord(c)-32)) for c in s.ljust(4)[:4]] for s in g['atom_name']])
    need(np.array_equal(f['ref_atom_name_chars'].argmax(-1),chars),'atom axis')
    i,j=g['bonds'].T
    need(np.all((0<=i)&(i<j)&(j<a)) and np.all(np.diff(i*a+j)>0),'bond order')
    need(len(set(zip(rid,g['atom_name'])))==a,'duplicate atom')
    for x,y in [('chain_id','asym_id_int'),('asym_id_int','chain_id'),('res_index','res_id'),
                ('res_index','chain_id'),('res_index','res_name'),('res_index','mol_type')]:
        need(len(set(zip(g[x],g[y])))==np.unique(g[x]).size,'topology alignment')

def check_slot(phase,ordinal,slot):
    need(type(ordinal) is int and type(slot) is int and
         ((phase=='smoke' and ordinal==slot==0) or
          (phase=='formal' and 0<=ordinal<119 and slot==ordinal+1)),'package slot binding')

def validate_permissions(g):
    # Match the sealed package's conservative sidechain permission check.
    side={'ARG':'CG CD NE CZ NH1 NH2','ASN':'CG OD1 ND2','ASP':'CG OD1 OD2',
          'GLN':'CG CD OE1 NE2','GLU':'CG CD OE1 OE2','HIS':'CG ND1 CD2 CE1 NE2',
          'ILE':'CG1 CG2 CD1','LEU':'CG CD1 CD2','LYS':'CG CD CE NZ','MET':'CG SD CE',
          'PHE':'CG CD1 CD2 CE1 CE2 CZ','SER':'OG','THR':'OG1 CG2',
          'TRP':'CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2','TYR':'CG CD1 CD2 CE1 CE2 CZ OH','VAL':'CG1 CG2'}
    # The frozen engine intentionally excludes CYS and PRO.
    names=g['atom_name']
    legal=g['legal_sidechain']
    rid=g['res_index']
    for r in np.unique(rid[legal]):
        ids=np.flatnonzero(rid==r)
        typ=g['res_name'][ids[0]]
        need(typ in side,'sidechain chemistry')
        allowed=set(side[typ].split())
        actual={names[i]:i for i in ids}
        need(set(actual)-{'OXT'}==allowed|{'N','CA','CB','C','O'} and
             all(g['element'][i]==names[i][0] for i in ids) and
             set(names[ids[legal[ids]]])==allowed,'complete sidechain')
        permitted={actual[name] for name in allowed}
        adj={i:set() for i in permitted|{actual['CB']}}
        for i,j in g['bonds']:
            if i in permitted or j in permitted:
                need(i in adj and j in adj,'crosslinked sidechain')
                adj[i].add(j)
                adj[j].add(i)
        seen={actual['CB']}
        for _ in permitted:seen.update(set().union(*(adj[k] for k in seen)))
        need(permitted<=seen,'disconnected sidechain')

def check_extra(f,g,m,t,a,b):
    need(all(f[k].ndim==0 and f[k].dtype.str=='<i4' and f[k].item()==0 for k in COUNTS),'MSA counters')
    for key in 'is_protein is_rna is_dna is_ligand pae_rep_atom_mask plddt_m_rep_atom_mask modified_res_mask'.split():
        need(np.isin(f[key],(0,1)).all(),'binary '+key)
    need(np.array_equal(f['is_rna'],g['is_rna']) and np.all(f['is_protein'][g['protein']]) and
         np.all(f['is_protein']+f['is_rna']+f['is_dna']+f['is_ligand']==1),'chain type')
    for key in ('rna','protein','dna','ligand'):
        flags=f['is_'+key]
        need(len(set(zip(g['asym_id_int'],flags)))==len(np.unique(g['asym_id_int'])),'chain flag consistency')
        if key=='dna':
            # Only signed mixed nucleic acids. Chain identity and component identity are distinct.
            dna=g['mol_type']=='dna'
            hybrid=dna&(flags==0)
            need(np.all(f['is_rna'][hybrid]==1) and np.all(g['is_rna'][hybrid]),'hybrid chain')
            for rid in np.unique(g['res_index'][hybrid]):
                loc=g['res_index']==rid
                ids=np.flatnonzero(loc)
                chain=g['asym_id_int'][ids[0]]
                need(np.all(hybrid[ids]) and np.any(g['rna']&(g['asym_id_int']==chain)),'mixed polymer')
                need(not np.any(g['rna'][loc]|g['protein'][loc]|g['legal_sidechain'][loc]),'hybrid permissions')
                names=set(g['atom_name'][loc])
                need({"C1'","C2'","C3'","C4'","C5'","O3'","O4'","O5'"}<=names and "O2'" not in names,'deoxyribose')
                tokens=f['atom_to_token_idx'][loc]
                klass={'DA':26,'DG':27,'DC':28,'DT':29}.get(g['res_name'][ids[0]],30)
                need(np.all(f['msa'][0,tokens]==klass),'deoxy class')
                if klass==30:
                    need(np.all(f['modified_res_mask'][loc]==1) and len(np.unique(tokens))==len(ids),'modified deoxy')
                else:
                    need(np.all(f['modified_res_mask'][loc]==0) and len(np.unique(tokens))==1,'canonical deoxy')
        elif key!='ligand':
            need(np.all(flags[g['mol_type']==key]),'polymer component and chain')
    need(np.all(g['mol_type'][f['is_ligand']==1]=='ligand'),'ligand chain')
    validate_permissions(g)
    need(m['mode'] in ('rna','rnp') and g['rna'].any() and bool(g['protein'].any())==(m['mode']=='rnp'),'mode')
    need(all(k.min()>=0 and k.max()<2**31 for k in (f['mol_id'],f['mol_atom_index'],f['entity_mol_id'],f['ref_space_uid'])),
         'molecule indices')
    need(len(set(zip(f['mol_id'],f['mol_atom_index'])))==a,'molecule atom mapping')
    idx=f['atom_to_token_idx']
    need(np.array_equal(idx[f['pae_rep_atom_mask']==1],np.arange(t)),'PAE representative')
    need(np.array_equal(f['profile'],f['restype']) and not np.any(f['token_bonds'].diagonal()),'profile / bonds')
    edges={tuple(sorted(map(int,p))) for p in idx[g['bonds']]}
    need(all((int(i),int(j)) in edges for i,j in zip(*np.where(np.triu(f['token_bonds'],1)))),'unsupported token bond')
    elements=('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr '
             'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu '
             'Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg '
             'Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').upper().split()
    need(all(s.upper() in elements[1:] and elements.index(s.upper())==v for s,v in
             zip(g['element'],f['ref_element'].argmax(-1),strict=True)),'atomic number minus one')
    frames=f['frame_atom_index']
    need(np.all((frames>=-1)&(frames<a)),'frame range')
    for i,row in enumerate(frames):
        indices=np.flatnonzero(idx==i)
        ids=row[row>=0]
        anchor=indices[0]
        need(not f['has_frame'][i] or len(set(ids))==3,'incomplete valid frame')
        need(np.all(f['ref_space_uid'][ids]==f['ref_space_uid'][anchor]),'frame chemical group')
        name=g['res_name'][anchor]
        need(np.all(g['asym_id_int'][ids]==g['asym_id_int'][anchor]) and
             np.all(g['res_index'][ids]==g['res_index'][anchor]) and
             np.all(g['res_index'][indices]==g['res_index'][anchor]),'frame / token locality')
        regular=len(indices)>1 and g['mol_type'][anchor]!='ligand' and name in (
            'A G C U DA DG DC DT ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
        if len(ids)<3:
            need(not f['has_frame'][i] and row[0]==row[2]==-1 and
                 (row[1]==-1 or (idx[row[1]]==i and f['pae_rep_atom_mask'][row[1]]==1)),'absent frame')
        elif regular:
            expected=('N','CA','C') if g['protein'][anchor] else ("C1'","C3'","C4'")
            need(np.all(idx[ids]==i) and tuple(g['atom_name'][ids])==expected,'polymer frame')
        else:
            need(idx[row[1]]==i and f['pae_rep_atom_mask'][row[1]]==1,'central frame index')
            if f['has_frame'][i]:
                xyz=f['ref_pos'][row].astype(float)
                u,v=xyz[0]-xyz[1],xyz[2]-xyz[1]
                lengths=np.linalg.norm(u)*np.linalg.norm(v)
                need(np.all(f['ref_mask'][row]) and lengths>0 and
                     abs(float(u@v))<lengths*np.cos(np.deg2rad(25.)),'invalid active frame')
        if len(indices)>1 and g['rna'][anchor] and name in ('A','G','C','U'):
            code={'A':21,'G':22,'C':23,'U':24}[name]
            need(f['msa'][0,i]==code,'RNA identity')
    for group in np.unique(f['ref_space_uid']):
        xyz=f['ref_pos'][f['ref_space_uid']==group].astype(float)
        need(np.max(np.abs(xyz.mean(axis=0)))<=1.e-4,'CCD centering')
    need(axis_hash(g)==m['axis_sha256'],'atom signature')
    if m['axis_sha256']==AXIS:
        need((m['slot'],m['mode'],m['release_date'],t,a,b)==(0,'rna','2012-08-22',32,686,767),'public shape')
        need(np.all(f['has_frame']) and np.all(f['ref_mask']) and not np.any(f['token_bonds']) and
             np.all(f['ref_space_uid']==idx) and np.all(g['rna']),'public groups')
        for k in ('pae_rep_atom_mask','plddt_m_rep_atom_mask'):
            need(np.array_equal(f[k],g['atom_name']=="C1'"),'public center')
        need(np.array_equal(f['distogram_rep_atom_mask'],g['atom_name']==np.where(np.isin(g['res_name'],['A','G']),'C4','C2')),
             'public distogram centers')

def read_bundle(directory,pins):
    directory=Path(directory)
    need(type(pins) is dict and set(pins)==set(TRIO) and all(valid(h) for h in pins.values()),'external three pins')
    public=directory==SMOKE
    if public:need(pins==TRIO,'immutable smoke pins')
    fd=directory_fd(directory)
    try:
        if public:
            locked(fd,'STAGE3B_SMOKE_INTERFACE.md',PUBLIC['STAGE3B_SMOKE_INTERFACE.md'],65536)
        else:
            need(set(os.listdir(fd))==set(TRIO),'bundle inventory')
        payload={key:locked(fd,key,h,65536 if key=='meta.json' else 32*1024**2) for key,h in pins.items()}
    finally:
        os.close(fd)
    m=parse(payload['meta.json'])
    need(type(m) is dict and set(m)==META and m['tag']==TAG and m['protocol']=='S3B_CPU_1' and
         m['ccd_version']=='20240608' and m['cutoff']=='2025-06-30' and valid(m['axis_sha256']),'protocol')
    for key,lo,hi in [('slot',0,119),('n_tokens',1,382),('n_atoms',1,3783),('query_rows',1,1),('templates',0,0)]:
        need(type(m[key]) is int and lo<=m[key]<=hi,'envelope '+key)
    need(type(m['release_date']) is str,'date')
    day=datetime.date.fromisoformat(m['release_date'])
    need(day.isoformat()==m['release_date'] and day<=datetime.date(2025,6,30),'cutoff')
    t,a=m['n_tokens'],m['n_atoms']
    need(type(m['topo']) is dict and type(m['topo'].get('bonds')) is dict,'bond descriptor')
    shape=m['topo']['bonds'].get('shape')
    need(type(shape) is list and len(shape)==2 and type(shape[0]) is int and 1<=shape[0]<=8*a and
         shape[1]==2 and t<=a<=24*t,'dimensions')
    b=shape[0]
    need(all(pins[k+'.npz']==m[k+'_sha256'] for k in ('infer','topo')),'internal file pins')
    f,g=[unpack(payload[k+'.npz'],spec,m[k]) for k,spec in zip(('infer','topo'),wire_layout(t,a,b),strict=True)]
    semantic(f,g,t,a)
    check_extra(f,g,m,t,a,b)
    if m['slot']==0:need(pins==TRIO,'reserved smoke slot')
    if public:need(m['axis_sha256']==AXIS and [len(payload[k]) for k in TRIO]==[6766,20999,5340],'public lock')
    return f,g,m

def model_features(f):
    t,a=len(f['token_index']),len(f['ref_pos'])
    need(set(f)==set(wire_layout(t,a,1)[0]),'full wire schema')
    result={k:f[k] for k in layout(t,a,1)[0]}
    need(len(result)==23,'host consumer width')
    return result
