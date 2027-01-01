"""Full assembly checks. Input is label-asym IDs, not author strand IDs."""
from gate import *
import numpy as np
F=np.float32
assert sys.argv[1:] in ([],['--emit'])
pin(D/'proposed_inputs.tsv','1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec')
w0meta=read(T/'audits/lig_b43_review/w0_audit.tsv','8a66ad808fa7955dbc7aa127d88f4e55d35645607c74f8e397bc0aa4c8419b93')
c4meta=read(T/'exp/lig_w2_confirm_v2/curation/audit.tsv','211c631fbfad7f4e3381c8fa364444e6420a6293478530a1fe92884de2c8ec1d')
family_before=[r['family'] for r in w0meta+c4meta if r['id'] in {y['id'] for y in w0+c4}]
assert len(family_before)==12
familymap={'7WIE':'THF-II','8HB8':'NAD-II','8K7W':'Broccoli','7EDL':'Decoding-site','7V2Z':'NS3-helicase',
           '8JOZ':'CmoM-tRNA','8TG4':'Tpt1','8KBF':'CbTad1','9BUN':'RhoBAST','8QMH':'G2C4',
           '8IPM':'METTL15','7V9E':'Methyltransferase-ribozyme','8K85':'Broccoli'}
RNA='polyribonucleotide';PRO='polypeptide(L)'
aa=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),'ARNDCQEGHILKMFPSTWYV',strict=True))
def pairs(s):return ','.join(map(str,s))
def fmt(x):return f'{x:.4f}'
def molecule(s):return hashlib.sha256(s.encode()).hexdigest()
def xyz_dist(x,y):
    assert x.dtype==y.dtype==F
    return np.linalg.norm(x[:,None]-y[None,:],axis=2)
def code(p):return '@'.join(p)
def short(p):return ';'.join(p)
def full_assembly(b):
    cols='id '+' '.join(f'matrix[{i}][{j}]' for i in range(1,4) for j in range(1,4))+' vector[1] vector[2] vector[3]'
    operators={t[0]:(np.asarray(t[1:10],F).reshape(3,3),np.asarray(t[10:],F)) for t in rows(b,'pdbx_struct_oper_list',cols)}
    copies=[]
    for a,ops,grp in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list'):
        if a!='1':continue
        assert re.fullmatch('[0-9,]+',ops)
        for op in ops.split(','):
            R,t=operators[op]
            assert np.max(abs(R@R.T-np.eye(3,dtype=F)))<F(1e-5) and np.linalg.det(R)>0
            for x in grp.split(','):copies.append((x,op))
    assert copies and len(copies)==len(set(copies))
    return copies,operators

def lattice(b,all_xyz,ligpositions,allowed):
    # Exclude already-modelled transforms, including the second Broccoli protomer.
    st=gemmi.make_structure_from_block(b)
    f=np.array(st.cell.frac.mat,F);g=np.array(st.cell.orth.mat,F)
    assert np.max(np.abs(f@g-np.eye(3,dtype=F)))<F(1e-5)
    eps=F(6)*np.linalg.norm(f,axis=1)+F(.0001)
    qf=ligpositions@f.T
    secondary=[]
    for label,coords in all_xyz.items():
        xf=coords@f.T
        for op in st.find_spacegroup().operations():
            y=xf@(np.array(op.rot,F)/F(op.DEN)).T+np.array(op.tran,F)/F(op.DEN)
            lo=np.ceil(qf.min(0)-eps-y.max(0)).astype(int)
            hi=np.floor(qf.max(0)+eps-y.min(0)).astype(int)
            for shift in itertools.product(*(range(a,c+1) for a,c in zip(lo,hi))):
                v=(y+np.asarray(shift,F))@g.T
                if any(np.max(np.abs(w-v))<F(.002) for w in allowed.get(label,[])):continue
                # Avoid allocating large 3-way products for the protein.
                bbox=((v>=ligpositions.min(0)-F(6))&(v<=ligpositions.max(0)+F(6))).all(1)
                if not bbox.any():continue
                dist=xyz_dist(ligpositions,v[bbox])
                secondary.extend(dist[dist<=F(6)])
    return len(secondary),sum(bool(x<=F(4.5)) for x in secondary),sum(bool(x<=F(3.5)) for x in secondary),fmt(min(secondary)) if secondary else '>6'

overview=[];wires=[];candidates=[];opsheet=[];masks=[];clinks=[];allseq={};families=[];contact=[];promoted=[]
for k,ccd in requests.items():
    b=opening(k)
    title,=rows(b,'struct','title')[0]
    details,=[r for r in rows(b,'pdbx_struct_assembly','id details oligomeric_details oligomeric_count') if r[0]=='1']
    seqs={e:(t,norm(s),norm(p)) for e,t,s,p in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code_can pdbx_seq_one_letter_code')}
    entities=dict(rows(b,'struct_asym','id entity_id'))
    types=dict(rows(b,'entity','id type'))
    comp=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    ids,ops=full_assembly(b)
    assert all(types[entities[a]] in ('polymer','non-polymer','water') for a,o in ids)
    R=[x for x in ids if entities[x[0]] in seqs and seqs[entities[x[0]]][0]==RNA]
    P=[x for x in ids if entities[x[0]] in seqs and seqs[entities[x[0]]][0]==PRO]
    L=[x for x in ids if comp.get(entities[x[0]])==ccd]
    assert R and L and len(R)+len(P)==int(details[3])==sum(entities[a] in seqs for a,o in ids)
    for op in sorted({o for a,o in ids}):
        rot,tr=ops[op]
        opsheet.append(dict(id=k,op=op,asym=pairs(a for a,o in ids if o==op),matrix=pairs(rot.ravel()),translation=pairs(tr)))
    others=Counter(comp[entities[a]] for a,o in ids if types[entities[a]]=='non-polymer' and (a,o) not in L)
    assert set(others)<={'K','MG','HG','MN','BA','NA','CL','IRI','EDO','MPD','NO3'}
    mods=[];polseq={}
    for a,o in R+P:
        e=entities[a];typ,canonical,plain=seqs[e]
        seqrow=[(int(i),c,h) for ent,i,c,h in rows(b,'entity_poly_seq','entity_id num mon_id hetero') if ent==e]
        assert [j for j,c,h in seqrow]==list(range(1,len(canonical)+1))
        alphabet={v:v for v in 'ACGU'} if typ==RNA else aa
        bad=[f'{a}:{i}/{c}' for i,c,h in seqrow if c not in alphabet or h!='n']
        mods+=bad
        if not bad:assert ''.join(alphabet[c] for i,c,h in seqrow)==canonical==plain
        polseq[a]={i:c for i,c,h in seqrow}
    rr=[seqs[entities[a]][1] for a,o in R];pp=[seqs[entities[a]][1] for a,o in P]
    allseq[k]=rr
    nres=sum(map(len,rr+pp));fam=familymap[k]
    prev={t['id'] for t in w0+c4 for s in rr if words(s)&words(t['seq']) or s==t['seq']}
    othershared=[x['id'] for x in promoted if any(words(s)&words(q) or s==q for s in rr for q in x['seq'].split(','))]
    cl=rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_seq_id ptnr1_label_comp_id ptnr1_label_atom_id ptnr2_label_asym_id ptnr2_label_seq_id ptnr2_label_comp_id ptnr2_label_atom_id')
    conn=[];dsb=[];covalig=0
    for t,a,i,c,n,j,h,u,m in cl:
        if not (t.startswith('covale') or t in ('disulf','modres')) or not {a,j}&{x for x,o in ids}:continue
        z=f'{a}:{c}{i}/{n}-{j}:{u}{h}/{m}'
        connected=bool({j,a}&{x for x,o in L})
        if connected:covalig+=1
        if t=='disulf' and a==j and not connected:dsb.append(z)
        else:conn.append(z)
        clinks.append(dict(id=k,link=t,connection=z,ligand_involved=int(connected)))
    # Choose the highest occupancy receptor atom. Never resolve ligand alternates for admission.
    xyz=defaultdict(dict);atomrows=defaultdict(list);flags=defaultdict(list);seen=defaultdict(set)
    for a,c,i,n,e,alt,occ,x,y,z,model in rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'):
        if model!='1' or e in ('H','D'):continue
        if a in polseq:assert c==polseq[a][int(i)]
        if any(a==w for w,o in L):assert c==ccd
        q=np.asarray([x,y,z],F);assert np.isfinite(q).all()
        w=F(occ);atomrows[a].append((n,e,alt,w))
        if alt or w!=1:flags[a].append((i,n,alt,w))
        if w<=0:continue
        ix=(i,n);pr=(w,alt in ('','A'))
        if ix not in xyz[a] or pr>xyz[a][ix][0]:xyz[a][ix]=(pr,q)
    def transform(a,o):
        rot,tr=ops[o]
        return np.stack([q for pr,q in xyz[a].values()])@rot.T+tr
    positions={(a,o):transform(a,o) for a,o in R+P+L}
    formula=dict(rows(b,'chem_comp','id formula'))[ccd];expect=Counter()
    for token in formula.split():
        if token.isdigit() or token in ('+','-'):continue
        el,n=re.fullmatch('([A-Za-z]+)([0-9]*)',token).groups()
        if el.upper() not in ('H','D'):expect[el.upper()]+=int(n or 1)
    fail=[];low=[];altlig=[];miss=[];links=[];ncirc=[]
    for a,o in L:
        vals=atomrows[a]
        act=Counter(e.upper() for n,e,alt,w in vals if w>0)
        low.extend(f'{a}:{n}={w:.3f}' for n,e,alt,w in vals if w!=1)
        altlig.extend(f'{a}:{n}/{alt}' for n,e,alt,w in vals if alt)
        if act!=expect or not len(set(n for n,e,alt,w in vals))==len(vals):miss.append(code((a,o)))
        masks.append(dict(id=k,copy=code((a,o)),ccd=ccd,formula=formula,expected_heavy=sum(expect.values()),
            positive_heavy=len(xyz[a]),all_unit_occ=int(all(w==1 for n,e,alt,w in vals)),alt_count=sum(bool(alt) for n,e,alt,w in vals),
            name_element_sha=molecule(pairs(sorted(n+':'+e for n,e,alt,w in vals if w>0)))))
    for a,o in R+P:
        s=seqs[entities[a]][1];typ=seqs[entities[a]][0]
        marker="C1'" if typ==RNA else 'CA'
        holes=[i for i in range(1,len(s)+1) if (str(i),marker) not in xyz[a]]
        cyclic=''
        if typ==RNA:
            if ('1','P') in xyz[a] and (str(len(s)),"O3'") in xyz[a]:
                d=np.linalg.norm(xyz[a]['1','P'][1]-xyz[a][str(len(s)),"O3'"][1]);cyclic=fmt(d)
                if d<=F(2):ncirc.append(code((a,o)))
            links.extend(np.linalg.norm(xyz[a][str(i),"O3'"][1]-xyz[a][str(i+1),'P'][1]) for i in range(1,len(s)) if (str(i),"O3'") in xyz[a] and (str(i+1),'P') in xyz[a])
        wires.append(dict(id=k,copy=code((a,o)),type=typ,chain_length=len(s),sequence_sha256=molecule(s),
                          marker=marker,present=len(s)-len(holes),missing=pairs(holes),last_O3_first_P=cyclic,
                          alt_residues=pairs(sorted({int(i) for i,n,alt,w in flags[a] if alt})),
                          partial_records=sum(w!=1 for i,n,alt,w in flags[a])))
    if mods:fail.append('modified_residue')
    if low:fail.append('ligand_occupancy')
    if altlig:fail.append('ligand_altloc')
    if miss:fail.append('ligand_formula_or_duplicate')
    if conn:fail.append('covalent_link')
    if ncirc:fail.append('cyclic_RNA')
    if P and nres>350:fail.append('too_long')
    if prev:fail.append('prior_overlap')
    if othershared:fail.append('within_panel_overlap')
    if fam in family_before or fam in {familymap[t['id']] for t in promoted}:fail.append('repeat_group')
    selected=not fail
    if selected:
        assert all(set(s)<=set('ACGU') for s in rr) and all(set(s)<=set(aa.values()) for s in pp)
        promoted.append(dict(id=k,seq=pairs(rr),protein=pairs(pp),ccd=ccd,n_lig=len(L)))
        allxyz={a:np.stack([q for pr,q in xyz[a].values()]) for a,e in entities.items() if e in seqs}
        allowed={a:[positions[x] for x in R+P if x[0]==a] for a,o in R+P}
        for item in L:
            dist=[xyz_dist(positions[item],positions[x]) for x in R+P]
            counts=[int((d<F(6)).sum()) for d in dist]
            nc45=[int((d<=F(4.5)).sum()) for d in dist]
            lattice6,lattice45,lattice35,lmin=lattice(b,allxyz,positions[item],allowed)
            contact.append(dict(id=k,ligand=code(item),receptors=pairs(map(code,R+P)),pairs_lt6=pairs(counts),
                contacts45=pairs(nc45),RNA_PLI_pairs=sum(counts[:len(R)]),all_PLI_pairs=sum(counts),
                minimum=fmt(min(d.min() for d in dist)),mate_le6=lattice6,mate45=lattice45,mate35=lattice35,mate_min=lmin))
    overview.append(dict(id=k,status='PROPOSE' if selected else 'EXCLUDE',reasons=pairs(fail),
           assembly='1',RNA=pairs(map(code,R)),protein=pairs(map(code,P)),lig_asym=pairs(map(code,L)),
           ccd=ccd,n_lig=len(L),family=fam,ordinal1=dates[k],method='X-RAY DIFFRACTION',resolution=rows(b,'refine','ls_d_res_high')[0][0],
           assembly_details=details[2],all_polymer_length=nres,rna_lengths=pairs(map(len,rr)),protein_lengths=pairs(map(len,pp)),
           modifications=pairs(mods),RNA_cyclic=pairs(ncirc),ligand_covalent=covalig,internal_disulfide=pairs(dsb),
           lig_occ_nonunit=pairs(low),lig_alt=pairs(altlig),lig_mismatch=pairs(miss),
           O3P_observed=len(links),O3P_outside=sum(bool(x<F(1.3) or x>F(2)) for x in links),
           excluded_background=pairs(f'{a}*{n}' for a,n in sorted(others.items())),
           W0_C4_shared20_or_exact=pairs(sorted(prev)),panel_shared20_or_exact=pairs(othershared),title=title))
    print(k,overview[-1]['status'],pairs(fail),pairs(map(code,R+P)),ccd,len(L),nres,overview[-1]['O3P_outside'])
assert table(promoted)==(D/'proposed_inputs.tsv').read_text()
assert table(promoted[:4])==(D/'priority_inputs.tsv').read_text()
assert (D/'extra_inputs.tsv').read_text().splitlines()[1]==table(promoted).splitlines()[-1]
assert len(promoted)==len({familymap[r['id']] for r in promoted})==5
matrix=[]
for r in promoted:
    k=r['id']
    for panel,group in [('W0',w0),('Confirm-4',c4),('Xray',promoted)]:
        for v in group:
            if panel=='Xray' and k>=v['id']:continue
            a=allseq[k];b=v['seq'].split(',')
            tests=[(i,j,len(words(x)&words(y)),x==y) for i,x in enumerate(a) for j,y in enumerate(b)]
            assert all(n==0 and not same for i,j,n,same in tests)
            matrix.append(dict(id=k,other=v['id'],panel=panel,n_chain_pairs=len(tests),
                               n_full=0,n_matching_20=0,any_uninformative=int(any(min(len(x),len(y))<20 for x in a for y in b))))
for name,records in [('audit',overview),('chains',wires),('operators',opsheet),('ligand_occupancy',masks),
                     ('connections',clinks),('contacts',contact),('overlap',matrix)]:
    put(name+'.tsv',table(records))
put('sources.sha256',''.join(f'{h}  {p}\n' for p,h in sorted(inputs.items())))
print('verified',len(matrix),'comparisons',sum(r['n_chain_pairs'] for r in matrix),'chain pairs')
print('gemmi',gemmi.__version__,'numpy',np.__version__,'input count',len(inputs))
