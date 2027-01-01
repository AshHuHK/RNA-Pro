"""Audit biological assembly 1. Only pre-cutoff records with unique official dates enter."""
from base import *
import numpy as np
from concurrent.futures import ProcessPoolExecutor
F=np.float32
def expr(text):
    s=text.strip().replace(' ','')
    groups=re.findall(r'\(([^()]+)\)',s)
    if not groups:groups=[s]
    elif ''.join('('+q+')' for q in groups)!=s:raise ValueError('operation syntax')
    def ids(spec):
        for token in spec.split(','):
            if re.fullmatch('[0-9]+-[0-9]+',token):
                i,j=map(int,token.split('-'))
                if i>j:raise ValueError('range')
                yield from map(str,range(i,j+1))
            else:yield token
    return list(itertools.product(*(list(ids(g)) for g in groups)))
def assembly(b):
    ops={}
    fmt='id '+' '.join(f'matrix[{i}][{j}]' for i in (1,2,3) for j in (1,2,3))+' vector[1] vector[2] vector[3]'
    for name,*raw in cat(b,'pdbx_struct_oper_list',fmt):
        if '?' in raw or not all(raw):continue
        R=np.array(raw[:9],F).reshape(3,3);t=np.array(raw[9:],F)
        if not np.allclose(R@R.T,np.eye(3,dtype=F),atol=1.e-3):continue
        if abs(float(np.linalg.det(R))-1.)>.001:continue
        ops[name]=R,t
    seen=set()
    for group,text,chains in cat(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list'):
        if group!='1':continue
        for order in expr(text):
            R=np.eye(3,dtype=F);t=np.zeros(3,F)
            for op in reversed(order):
                A,h=ops[op]
                t=A@t+h;R=A@R
            for ch in chains.split(','):
                if (ch,order) in seen:continue
                seen.add((ch,order))
                yield ch,'*'.join(order),R,t
def atoms(b,needed):
    keys='label_asym_id label_seq_id label_comp_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'
    raw=collections.defaultdict(list)
    for row in b.find('_atom_site.',keys.split()):
        ch=gemmi.cif.as_string(row[0])
        if ch not in needed or row[10]!='1' or row[4].upper() in ('H','D'):continue
        c,i,r,n,e,l,o,x,y,z,m=map(gemmi.cif.as_string,row)
        raw[c].append((i,r,n,e.upper(),l,float(o),x,y,z))
    return raw
def xyz(data,R,t):
    x=np.asarray([a[-3:] for a in data],F).reshape(-1,3)
    y=x@R.T+t
    assert y.dtype==F and np.isfinite(y).all()
    return y
def dist2(x,y):
    return np.sum(np.square(x[:,None]-y[None,:]),axis=-1)
def check1(row):
    guard();k=row['id']
    ctx=dict(id=k,stream=row['stream'],method=row['method'],date=row['date'])
    if row['outscope']=='1':return dict(**ctx,stage='outside_scope'),[]
    if row['stream']=='mixed':return dict(**ctx,stage='mixed_polymer'),[]
    b=get(k)
    assert sha(path(k))==row['sha']
    ctx['title']=' '.join(val(b,'struct.title').split())
    ctx['citation']=' '.join(val(b,'citation.title').split())
    ctx['doi']=val(b,'citation.pdbx_database_id_DOI')
    ctx['res']=val(b,'refine.ls_d_res_high')
    mapping=dict(cat(b,'struct_asym','id entity_id'))
    items=dict(cat(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    poly={i:(p,''.join(s.split())) for i,p,s in cat(b,'entity_poly','entity_id type pdbx_seq_one_letter_code_can')}
    mods=collections.defaultdict(set)
    for i,n in cat(b,'entity_poly_seq','entity_id mon_id'):
        if n not in ('A','C','G','U'):mods[i].add(n)
    links={j for typ,a,h in cat(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr2_label_asym_id') if typ.startswith(('covale','disulf','modres')) for j in (a,h)}
    try:
        units=list(assembly(b));assert all(c in mapping for c,_,_,_ in units)
    except (ValueError,KeyError,AssertionError):return dict(**ctx,stage='unknown_oper'),[]
    if not units:return dict(**ctx,stage='no_asm1'),[]
    rna=[];protein=[];lig=[];other=[]
    for z in units:
        c=z[0];e=mapping[c]
        if e in poly:
            (rna if poly[e][0]=='polyribonucleotide' else protein).append(z)
        elif e in items:
            if items[e] not in DROP:lig.append(z)
        elif e not in items and e not in water_ids(b):other.append(c)
    ctx.update(n_rna=len(rna),n_protein=len(protein),n_nonpoly=len(lig),unresolved=','.join(other))
    if not rna or not lig:return dict(**ctx,stage='missing_entity'),[]
    if bool(protein)!=(row['stream']=='RNP'):return dict(**ctx,stage='asm_stream_mismatch'),[]
    seq=[poly[mapping[h[0]]][1] for h in rna]
    ctx.update(seq=','.join(seq),n_nt=sum(map(len,seq)),rna_chains=','.join(f'{c}@{op}' for c,op,_,_ in rna),
        mods=','.join(sorted(set().union(*(mods[mapping[h[0]]] for h in rna)))))
    if ctx['n_nt']>2000 or len(lig)>200:return dict(**ctx,stage='assembly_size'),[]
    raw=atoms(b,{u[0] for u in rna+protein+lig})
    rx=[];px=[];res=[];hasc=set();matches=True;alt=0
    for j,(c,op,R,t) in enumerate(rna+protein):
        sel={}
        for a in raw[c]:
            if a[5]<=0:continue
            key=a[0],a[2]
            if key not in sel or a[5]>sel[key][5]:sel[key]=a
        data=list(sel.values());x=xyz(data,R,t)
        if j>=len(rna):px.append(x);continue
        rx.append(x)
        for a in data:
            i=int(a[0]);res.append((j,i))
            if a[4]:alt+=1
            if not 1<=i<=len(seq[j]) or seq[j][i-1]!=a[1]:matches=False
            if a[2]=="C1'":hasc.add((j,i))
    rx=np.concatenate(rx);px=np.concatenate(px) if px else np.empty((0,3),dtype=F)
    ctx.update(n_c1=len(hasc),seq_matches=int(matches),n_alt=alt)
    if not len(rx) or (protein and not len(px)):return dict(**ctx,stage='missing_poly_coords'),[]
    rows=[]
    for c,op,R,t in lig:
        ccd=items[mapping[c]];data=raw[c];u=xyz(data,R,t)
        rr=dict(id=k,chain=c,op=op,ccd=ccd,linked=int(c in links),n=len(u),alt=int(any(a[4] for a in data)),
                full=int(bool(data) and all(a[5]==1 for a in data)),correct=int(all(a[1]==ccd for a in data)),
                atomnames=[a[2] for a in data],elements=[a[3] for a in data])
        if len(u):
            d=dist2(u,rx);i=np.nonzero(np.min(d,axis=0)<F(4.5)**2)[0]
            near={res[idx] for idx in i}
            rr.update(rna_min=float(d.min()**F(.5)),protein_min=float(dist2(u,px).min()**F(.5)) if len(px) else None,
                nc=int((d<F(4.5)**2).sum()),nres=len(near),contact_missing_c1=len(near-hasc))
        rows.append(rr)
    return dict(**ctx,stage='resolved'),rows
def water_ids(b):return {e for e,v in cat(b,'entity','id type') if v=='water'}
if __name__=='__main__':
    guard()
    input_rows=[r for r in read('census.tsv') if r.get('ccd')]
    z=[];entries=[]
    with ProcessPoolExecutor(7) as pool:
        for a,l in pool.map(check1,input_rows,chunksize=3):z.append(a);entries.extend(l)
    table('assembly.tsv',z);table('ligands.tsv',entries)
    print('assemblies',len(z),'ligand entities',len(entries))
    print(collections.Counter((r['stream'],r['stage']) for r in z))
