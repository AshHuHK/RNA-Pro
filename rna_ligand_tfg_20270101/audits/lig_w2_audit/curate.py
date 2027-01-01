"""Evaluate only the eight named candidates. Derive copy counts and check actual polymer and ligand composition."""
from common import *
import mmap
from functools import lru_cache
R=index()
ids=dict(zip('7KVU 7FHI 8ZNQ 7RWR 8T5O 7WII 8ZAU 9IWF'.split(),'2ZY 53D NAZ FMN TAC NPR GUN XAN'.split()))
family=dict(zip(ids,'Squash fluorquinolone_bulge ACG_AUA_motif flavin_redox tetracycline_device THF_II methyltransferase_ribozyme xanthine'.split()))
ccd=Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif'
assert sha(ccd)=='bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5'
def expected(key):
    with ccd.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        i=m.find(b'\ndata_'+key.encode()+b'\n')+1
        assert i>0
        b=gemmi.cif.read_string(m[i:m.find(b'\ndata_',i)]).sole_block()
    return {n:e.upper() for n,e in rows(b,'chem_comp_atom','atom_id type_symbol') if e not in ['H','D']}
def contact(b,atoms,lig,chains):
    target=np.asarray(lig);st=gemmi.make_structure_from_block(b);sg=st.find_spacegroup()
    assert sg and st.cell.volume>1
    a=np.array(st.cell.frac.mat);o=np.array(st.cell.orth.mat)
    fx=target@a.T;pad=6*np.linalg.norm(a,axis=1)+1.e-7;seen=[]
    for chain in chains:
        mobile=np.asarray([p for key,p in atoms.items() if key[0]==chain]);f=mobile@a.T
        for op in sg.operations():
            m=(f@np.array(op.rot).T+np.array(op.tran))/op.DEN
            lower=np.ceil(fx.min(0)-pad-m.max(0)).astype(int);upper=np.floor(fx.max(0)+pad-m.min(0)).astype(int)
            for shift in itertools.product(*[range(u,v+1) for u,v in zip(lower,upper)]):
                if chain=='A' and op.triplet()=='x,y,z' and shift==(0,0,0):continue
                d=cdist(target,(m+shift)@o.T)
                if d.min()<=6:
                    seen.append(dict(chain=chain,op=op.triplet(),shift=list(shift),pairs45=int((d<=4.5).sum()),pairs35=int((d<=3.5).sum()),min=float(d.min())))
    return seen
def words(s):return {s[i:i+20] for i in range(len(s)-19)}
assert sha(W/'prep/SHA256SUMS')=='9bddb8645491a723afec4e9bd7b167b85a342458f482536f37a442e68142eac7'
assert sha(B43/'w0_inputs.tsv')=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
inputs=read(B43/'w0_inputs.tsv')
broad=block('8Q6N',R['8Q6N'])
seqs=collections.defaultdict(list)
for item in map(json.loads,(W/'prep/ids.jsonl').open()):seqs[item['split']].extend(item['seq'])
seqs['w0']=[q['seq'] for q in inputs]
terms={k:set.union(*(words(s) for s in lst)) for k,lst in seqs.items()}
def check(k,lig):
    r=R[k];b=block(k,r)
    assert [d for u,d in rows(b,'pdbx_struct_assembly','id oligomeric_details') if u=='1']==['monomeric']
    vals=rows(b,'pdbx_struct_oper_list','id '+' '.join('matrix[%d][%d]'%(i,j) for i in [1,2,3] for j in [1,2,3])+' vector[1] vector[2] vector[3]')
    assert np.array_equal(np.asarray(next(r[1:] for r in vals if r[0]=='1'),float),np.r_[np.eye(3).ravel(),[0,0,0]])
    ass=[x for i,o,v in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if i=='1' for x in v.split(',') if o=='1']
    assert all(o=='1' for i,o,v in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if i=='1')
    types=dict(rows(b,'entity_poly','entity_id type'));ent=dict(rows(b,'struct_asym','id entity_id'))
    code=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    rn=[a for a,h in ent.items() if types.get(h)=='polyribonucleotide']
    assert [a for a in ass if ent[a] in types]==['A'] and 'A' in rn
    drug,=[a for a in ass if code.get(ent[a])==lig]
    special=[(a,code.get(ent[a])) for a in ass if a not in ('A',drug) and code.get(ent[a]) not in ('HOH','MG','NA','K','BA','PO4')]
    seq=r['seq'];pol=[(int(i),c) for j,i,c in rows(b,'entity_poly_seq','entity_id num mon_id') if j==ent['A']]
    assert len(pol)==len(seq) and all(seq[i-1]==c for i,c in pol if c in ('A','C','G','U'))
    mods=[(i,c) for i,c in pol if c not in ('A','C','G','U')]
    cov=[(a,c,i,n,t,d,j,m) for z,a,c,i,n,t,d,j,m in rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_seq_id ptnr1_label_atom_id ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_seq_id ptnr2_label_atom_id') if z.startswith('covale') and a in ass and t in ass]
    atoms={};ligand={};els={};occ=[];alt=[];models=set();duplicates=[]
    for a,c,i,n,e,v,t,x,y,z,m in records(b):
        models.add(m)
        if m!='1' or e in ('H','D') or float(v)<=0:continue
        xyz=np.asarray([x,y,z],float)
        if a==drug:
            assert c==lig
            if n in ligand:duplicates.append(n)
            ligand[n]=xyz;els[n]=e.upper();occ.append(float(v))
            if t:alt.append([n,t])
        if a in rn:atoms.setdefault((a,int(i),n),xyz)
    expected_atoms=expected(lig)
    assert all(els[n]==expected_atoms[n] for n in set(els)&set(expected_atoms))
    rx={i[1:]:z for i,z in atoms.items() if i[0]=='A'}
    lx=list(ligand.values());d=cdist(lx,list(rx.values()));method=b.find_value('_exptl.method').strip("'")
    mates=contact(b,atoms,lx,rn) if method=='X-RAY DIFFRACTION' else []
    pairs=sum(z['pairs45'] for z in mates) if method=='X-RAY DIFFRACTION' else None
    c1=[i for i in range(1,len(seq)+1) if (i,"C1'") not in rx]
    links=[(i,math.dist(rx[i,"O3'"],rx[i+1,'P'])) for i in range(1,len(seq)) if (i,"O3'") in rx and (i+1,'P') in rx]
    bad=[(i,v) for i,v in links if not 1.3<=v<=2]
    reasons=[]
    if mods:reasons.append('polymer_modification')
    if special:reasons.append('extra_nonwater')
    if cov:reasons.append('polymer_or_external_covalence')
    if els!=expected_atoms or alt or duplicates or min(occ)<1:reasons.append('CCD_incomplete_alt_or_occupancy')
    if sum(z['pairs35'] for z in mates):reasons.append('lattice_35')
    if bad:reasons.append('chain_break')
    if int((d<=4.5).sum())<100:reasons.append('low_contacts')
    if k=='9IWF':
        assert 'xanthin' in R['8Q6N']['title'].lower() and 'xanthin' in r['title'].lower()
        reasons.append('broad_xanthine_W0')
    for tag,z in terms.items():
        if seq in seqs[tag] or words(seq)&z:reasons.append('overlap_'+tag)
    shared=[k2 for k2 in ids if k2!=k and words(seq)&words(R[k2]['seq'])]
    if shared:reasons.append('other_candidate_overlap')
    assert all(x in 'ACGU' for x in seq)
    return dict(id=k,ccd=lig,release=r['ordinal1'],assembly=1,chain='A',lig_chain=drug,n_RNA=1,method=method,models=len(models),n_nt=len(seq),n_C1=len(seq)-len(c1),missing=c1,
       polymer_mods=mods,other=special,connections=cov,ligand_linked=any(drug in [u[0],u[4]] for u in cov),ligand_found=len(els),ligand_ccd=len(expected_atoms),
       missing_atoms=sorted(set(expected_atoms)-set(els)),extra_atoms=sorted(set(els)-set(expected_atoms)),minocc=min(occ),dup=duplicates,alt=alt,
       native45=int((d<=4.5).sum()),lattice45=pairs,other_contacts=mates,bad_links=bad,n_links=len(links),
       **{t+'_k20':len(z&words(seq)) for t,z in terms.items()},candidate_k20=shared,family=family[k],title=r['title'],filename_sha=r['sha256'],
       sequence_sha=digest(seq.encode()),eligible=not reasons,reasons=reasons)
r=[check(k,v) for k,v in ids.items()]
for z in r:print(*[z[t] for t in ('id','release','n_C1','n_nt','polymer_mods','other','ligand_found','ligand_ccd','minocc','native45','lattice45','reasons')])
table(X/'curation.tsv',r);put(X/'curation.json',r)
eligible=[dict(id=z['id'],seq=R[z['id']]['seq'],ccd=z['ccd']) for z in r if z['eligible']]
table(X/'candidate_inputs.tsv',eligible);print('independent inputs',sha(X/'candidate_inputs.tsv'))
