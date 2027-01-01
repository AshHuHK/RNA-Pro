"""Check model-1 heavy atoms and all RNA neighbours across crystallographic operators."""
from pathlib import Path
import csv,hashlib,itertools,json,math,mmap,os,sys
import gemmi,numpy as np
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent;T=D.parents[1];A=T/'exp/lig_a42_audit'
assert not (D/'SHA256SUMS').exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
expected=dict((v.split('  ',1)[1],v.split('  ',1)[0]) for v in (A/'ccd_sources.sha256').read_text().splitlines())
ccd=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/common/components.cif')
assert sha(ccd)==expected[str(ccd)]
def rows(b,tab,names):return [[gemmi.cif.as_string(z) for z in v] for v in b.find('_'+tab+'.',names.split())]
def names(code):
    with ccd.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        at=m.find(b'\ndata_'+code.encode()+b'\n')+1
        assert at>0
        end=m.find(b'\ndata_',at)
        b=gemmi.cif.read_string(m[at:end]).sole_block()
    return {atom for atom,el in rows(b,'chem_comp_atom','atom_id type_symbol') if el not in ('H','D')}
def go(r, lig_asym=None):
    k=r['pdb'];lig=r['ligand'].split('*')[0]
    assert '2021-09-30'<r['ordinal1']<='2025-06-30' and (r['copies']=='1' or lig_asym)
    p=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(k+'.cif')
    assert sha(p)==r['cif_sha256']
    b=gemmi.cif.read_file(str(p)).sole_block()
    assert [v for i,v in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[r['ordinal1']]
    st=gemmi.make_structure_from_block(b)
    sym=st.find_spacegroup();assert sym
    asm=rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list')
    nr=[a for a,e in rows(b,'struct_asym','id entity_id') if e in {v for v,t in rows(b,'entity_poly','entity_id type') if t=='polyribonucleotide'}]
    assert len(nr)==1 or lig_asym
    lx=[];rx=[];res=[];la=[];alts=set();occs=[];index={}
    for a,c,i,n,el,o,alt,x,y,z,m in rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol occupancy label_alt_id Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'):
        if m!='1' or el in ('H','D') or float(o)<=0:continue
        xyz=np.array([float(x),float(y),float(z)])
        if a in nr:
            rx.append(xyz);res.append((a+':'+i) if lig_asym else int(i))
            if a==nr[0]:index.setdefault((int(i),n),xyz)
        elif c==lig and (lig_asym is None or a==lig_asym):
            lx.append(xyz);la.append(n);occs.append(float(o))
            if alt:alts.add(alt)
    want=names(lig)
    c1={i for i,n in index if n=="C1'"}
    links=[float(np.linalg.norm(index[i,"O3'"]-index[i+1,'P'])) for i in range(1,int(r['L'])) if (i,"O3'") in index and (i+1,'P') in index]
    assert len(lx) and len(rx)
    x=np.array(rx);q=np.array(lx)
    f=np.array(st.cell.frac.mat);g=np.array(st.cell.orth.mat)
    assert np.max(np.abs(f@g-np.eye(3)))<1e-6
    qf=q@f.T;xf=x@f.T
    # If a Cartesian distance is <=6 A, each fractional component differs by <=6 times the row norm.
    eps=6*np.linalg.norm(f,axis=1)+1e-7
    contacts=[]
    for op in sym.operations():
        y=xf@(np.array(op.rot)/op.DEN).T+np.array(op.tran)/op.DEN
        low=np.ceil(qf.min(0)-eps-y.max(0)).astype(int);high=np.floor(qf.max(0)+eps-y.min(0)).astype(int)
        for shift in itertools.product(*(range(a,b+1) for a,b in zip(low,high))):
            z=(y+shift)@g.T
            vals=cKDTree(q).sparse_distance_matrix(cKDTree(z),6.,output_type='dict')
            if not vals:continue
            base=op.triplet()=='x,y,z' and shift==(0,0,0)
            d=dict(pdb=k,asu=base,op=op.triplet(),shift=','.join(map(str,shift)),dmin=min(vals.values()),pairs6=len(vals))
            for cut,tag in [(4.5,'45'),(3.5,'35')]:
                ij=[(a,j) for (a,j),v in vals.items() if v<=cut]
                d['pairs'+tag]=len(ij);d['res'+tag]=','.join(map(str,sorted({res[j] for a,j in ij})))
                d['atoms'+tag]=','.join(sorted({la[a] for a,j in ij}))
            contacts.append(d)
    main,=[a for a in contacts if a['asu']]
    other=[a for a in contacts if not a['asu']]
    raw=dict(pdb=k,lig=lig,ccd=len(want),resolved=len(set(la)),missing=','.join(sorted(want-set(la))),extra=','.join(sorted(set(la)-want)),alt=','.join(sorted(alts)),minocc=min(occs),
        L=int(r['L']),C1=len(c1),missC1=','.join(str(i) for i in range(1,int(r['L'])+1) if i not in c1),links=len(links),breaks=sum(d>2 or d<1.3 for d in links),max_link=max(links),
        assembly_ops='|'.join(v for a,v,ids in asm if nr[0] in ids.split(',')),space_group=st.spacegroup_hm,asu45=main['pairs45'],asu35=main['pairs35'],asu_min=main['dmin'],
        mate45=sum(a['pairs45'] for a in other),mate35=sum(a['pairs35'] for a in other),mate_min=min([a['dmin'] for a in other],default='>6'))
    return raw,contacts
def out(name,rs):
    with (D/name).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rs)
if __name__=='__main__':
    z=[];c=[]
    for r in csv.DictReader((A/'draft.tsv').open(),delimiter='\t'):
        if r['panel']=='D1' and r['tier']=='single':
            a,b=go(r);z.append(a);c.extend(b);print(a)
    assert len(z)==8
    out('crystal.tsv',z);out('contacts.tsv',c)
