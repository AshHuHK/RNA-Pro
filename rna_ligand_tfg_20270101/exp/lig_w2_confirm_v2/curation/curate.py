"""CPU-only admission for the eight public candidates. No inference or scoring."""
from sources import (D,T,B,A,U,TARGETS,metadata,dates,open_cif,sha,pin,inputs,norm,rows,tab)
from collections import Counter
import csv,sys,itertools,io,json,re
import gemmi
import numpy as np

F=np.float32
assert sys.argv[1:] in ([],['--emit'])
pin(B/'roster.py')
pin(B/'README.md','79e6ab613bebd0c46ed10dcbf8a2fa5dcfd48751317cdc3511c0e24fb59d158d')
w0=tab(B/'w0_inputs.tsv','c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868')
wa=tab(B/'w0_audit.tsv','8a66ad808fa7955dbc7aa127d88f4e55d35645607c74f8e397bc0aa4c8419b93')
prior={r['pdb']:r for r in tab(B/'screen.tsv','50924baf66bd79fb45278145a3be8caba084c7324681cb8219fdd24bb84b90ea') if r['pdb'] in TARGETS}
assert len(w0)==len(wa)==8
assert all(z['id']==r['id'] and z['sequence_sha']==sha(r['seq']) for r,z in zip(w0,wa,strict=True))
pin(U/'ids.jsonl','80017bc1e086a46ded6b1f6f1b9d28f0222317b4127338329144c9a4933dc09c')
training=list(map(json.loads,(U/'ids.jsonl').read_text().splitlines()))
assert len({r['id'] for r in training})==712 and max(r['ordinal1'] for r in training)<='2021-09-29'
assert Counter(r['split'] for r in training)=={'train':681,'dev':31}
panels={'train':[],'dev':[],'W0':[],'candidate':[]}
for r in training:
    for c,s in zip(r['chain'],r['seq'],strict=True):
        assert set(s)<=set('ACGUN')
        panels[r['split']].append((r['id'],c,s))
for r in w0:panels['W0'].append((r['id'],'',r['seq']))
for k in TARGETS:panels['candidate'].append((k,'',metadata[k]['seq']))
assert {g:len(v) for g,v in panels.items()}==dict(train=1060,dev=45,W0=8,candidate=8)
def km(seq):return {seq[i:i+20] for i in range(len(seq)-19)}
def join(z):return ','.join(map(str,z))
def tabulate(rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return s.getvalue()
def distance(X,Y):
    assert X.dtype==Y.dtype==F
    return np.linalg.norm(X[:,None]-Y[None,:],axis=2)
def mates(b,lig,allrna,primary,method):
    if method!='X-RAY DIFFRACTION':
        return '','','',''
    st=gemmi.make_structure_from_block(b)
    f=np.array(st.cell.frac.mat,F);g=np.array(st.cell.orth.mat,F)
    assert np.max(np.abs(f@g-np.eye(3,dtype=F)))<F('1e-5')
    eps=F(6)*np.linalg.norm(f,axis=1)+F('0.0001')
    qf=lig@f.T
    secondary=[]
    for label,coords in allrna.items():
        xf=coords@f.T
        for op in st.find_spacegroup().operations():
            y=xf@(np.array(op.rot,F)/F(op.DEN)).T+np.array(op.tran,F)/F(op.DEN)
            lo=np.ceil(qf.min(0)-eps-y.max(0)).astype(int)
            hi=np.floor(qf.max(0)+eps-y.min(0)).astype(int)
            for shift in itertools.product(*(range(a,c+1) for a,c in zip(lo,hi))):
                if op.triplet()=='x,y,z' and shift==(0,0,0) and label==primary:continue
                z=(y+np.asarray(shift,F))@g.T
                d=distance(lig,z)
                if np.min(d)<=F(6):secondary.append(d[d<=F(6)])
    ds=np.concatenate(secondary) if secondary else np.array([],F)
    return int((ds<=F(4.5)).sum()),int((ds<=F(3.5)).sum()),format(ds.min(),'.4f') if len(ds) else '>6',st.spacegroup_hm

# Published descriptions only, no fold classifier or inference-derived choices.
family_rules=[
 ('squash rna aptamer','Squash'),
 ('single bulge','Fluoroquinolone-single-bulge'),
 ('acg/aua motif','ACG-AUA-motif'),
 ('flavin redox potential','Flavin-redox-aptamer'),
 ('rna device 43','Tetracycline-device-43'),
 ('thf-ii riboswitch','THF-II'),
 ('methyl transferase ribozyme','Methyltransferase-ribozyme'),
 ('xanthine-ii riboswitch','Xanthine')]
w0families={r['family']:r['id'] for r in wa}
assert w0families['Xanthine']=='8Q6N' and 'xanthin riboswitch' in metadata['8Q6N']['title'].lower()
families=[];intersections=[];diagnostics=[];covalent=[];matrix=[];audit=[];proposal=[]
def gate(k,ccd):
    b=open_cif(k)
    title,=rows(b,'struct','title')[0];assert title==metadata[k]['title']
    family,=[fam for match,fam in family_rules if match in title.lower()]
    overlap=w0families.get(family,'')
    assert family not in [r['family'] for r in families]
    families.append(dict(id=k,family=family,title=title,primary_citation=rows(b,'citation','title')[0][0],
                         W0_same_group=overlap,W0_title=metadata[overlap]['title'] if overlap else '',
                         evidence='broad grouping, molecular homology not established' if overlap else 'distinct local descriptor only'))
    met,=rows(b,'exptl','method')[0]
    desc,=[v for v in rows(b,'pdbx_struct_assembly','id details oligomeric_details oligomeric_count') if v[0]=='1']
    assert desc[2:]==['monomeric','1']
    # Require a single generator and prove the op is the identity instead of assuming ASU.
    gen,=[q for q in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if q[0]=='1']
    assert gen[1]=='1'
    ops=rows(b,'pdbx_struct_oper_list','id '+' '.join(f'matrix[{i}][{j}]' for i in range(1,4) for j in range(1,4))+' vector[1] vector[2] vector[3]')
    op,=[np.asarray(q[1:],F) for q in ops if q[0]==gen[1]]
    assert np.array_equal(op,np.array([1,0,0,0,1,0,0,0,1,0,0,0],F))
    asyms=gen[2].split(',')
    assert len(set(asyms))==len(asyms)
    entity=dict(rows(b,'struct_asym','id entity_id'))
    etype=dict(rows(b,'entity','id type'))
    poly={a:(typ,norm(raw),norm(seq)) for a,typ,raw,seq in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can')}
    nonpoly=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    assert all(etype[entity[x]] in ('polymer','non-polymer','water') for x in asyms)
    RNA,=[x for x in asyms if etype[entity[x]]=='polymer']
    typ,raw,seq=poly[entity[RNA]]
    assert typ=='polyribonucleotide' and seq==metadata[k]['seq'] and sha(seq)==prior[k]['sequence_sha'] and set(seq)<=set('ACGU')
    seq_table=[(int(i),c,h) for e,i,c,h in rows(b,'entity_poly_seq','entity_id num mon_id hetero') if e==entity[RNA]]
    assert [j for j,c,h in seq_table]==list(range(1,len(seq)+1)) and all(h=='n' for j,c,h in seq_table)
    original={i:c for i,c,h in seq_table}
    mods=[f'{c}@{j}' for j,c,h in seq_table if c not in ('A','C','G','U')]
    assert all({'GTP':'G','1MA':'A'}.get(c,c)==seq[j-1] for j,c,h in seq_table)
    assert bool(mods)==(raw!=seq)
    asu_RNA=[x for x,e in entity.items() if e in poly and poly[e][0]=='polyribonucleotide']
    groups={x:nonpoly[entity[x]] for x in asyms if etype[entity[x]]=='non-polymer'}
    lig,=[x for x,c in groups.items() if c==ccd]
    links=rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_seq_id ptnr1_label_atom_id ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_seq_id ptnr2_label_atom_id')
    connected=set();cap=[];connections=[]
    for typ,a,c,i,n,u,d,j,m in links:
        if not (typ.startswith('covale') or typ in ('disulf','modres')) or not ({a,u}&set(asyms)):continue
        assert a in asyms and u in asyms
        connected|={a,u}
        pair=f'{a}:{c}{i}/{n}-{u}:{d}{j}/{m}'
        connections.append(pair)
        if c=='GTP' or d=='GTP':
            if d=='GTP':a,c,i,n,u,d,j,m=u,d,j,m,a,c,i,n
            assert c=='GTP' and n=="O3'" and u==RNA and m=='P'
            assert (i=='' and j=='1' and a!=RNA) or (i=='1' and j=='2' and a==RNA)
            cap.append('external_5prime_GTP' if not i else 'polymer_GTP_1')
        covalent.append(dict(id=k,link=pair,connection_type=typ))
    assert lig not in connected
    inorganic={'K','MG','NA','BA','PO4'}
    free={x:c for x,c in groups.items() if x not in connected and c not in inorganic}
    assert free=={lig:ccd}
    counts=Counter(c for c in groups.values() if c in inorganic)
    ic=join(f'{a}*{counts[a]}' for a in sorted(counts) if a!='PO4')
    atoms=rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num')
    models={int(q[-1]) for q in atoms}
    assert sorted(models)==list(range(1,len(models)+1))
    if met=='SOLUTION NMR':assert int(rows(b,'pdbx_nmr_ensemble','conformers_submitted_total_number')[0][0])==len(models)
    else:assert models=={1}
    L={};resolv={};allrna={x:[] for x in asu_RNA};rna_alt=[];rna_partial=[]
    for a,c,i,n,e,alt,occ,x,y,z,model in atoms:
        if model!='1' or e in ('H','D'):continue
        loc=np.array([x,y,z],F)
        assert np.isfinite(loc).all()
        if a==lig:
            assert c==ccd and n not in L
            L[n]=(e,alt,F(occ),loc)
        elif a in asu_RNA and F(occ)>0:
            allrna[a].append(loc)
            if a!=RNA:continue
            assert c==original[int(i)] and (int(i),n) not in resolv
            if alt:rna_alt.append(f'{i}/{n}={alt}')
            if F(occ)<1:rna_partial.append(f'{i}/{n}={occ}')
            resolv[int(i),n]=loc
    missing=[i for i in original if (i,"C1'") not in resolv]
    unobs=rows(b,'pdbx_unobs_or_zero_occ_residues','label_asym_id label_seq_id label_comp_id')
    assert missing==[int(v) for a,v,c in unobs if a==RNA]
    links3=[np.linalg.norm(resolv[i,"O3'"]-resolv[i+1,'P']) for i in range(1,len(seq)) if (i,"O3'") in resolv and (i+1,'P') in resolv]
    breaks=sum(bool(v<F(1.3) or v>F(2)) for v in links3)
    formula=dict(rows(b,'chem_comp','id formula'))[ccd]
    want=Counter()
    for token in formula.split():
        el,q=re.fullmatch(r'([A-Za-z]+)(\d*)',token).groups()
        if el.upper() not in ('H','D'):want[el.upper()]+=int(q or 1)
    visible={n:y for n,y in L.items() if y[2]>0}
    alt=join(n for n,v in L.items() if v[1])
    low=join(f'{n}={v[2]:.3f}' for n,v in L.items() if v[2]!=1)
    assert Counter(v[0] for v in L.values())==want
    complete=Counter(v[0] for v in visible.values())==want and not alt and not low
    allrna={a:np.stack(coords,axis=0) for a,coords in allrna.items()}
    ligpos=np.stack([v[3] for v in visible.values()])
    near=distance(ligpos,allrna[RNA]);assert near.dtype==F
    mate45,mate35,mmin,sg=mates(b,ligpos,allrna,RNA,met)
    asu45=int((near<=F(4.5)).sum())
    reasons=[]
    if mods:reasons.append('noncanonical_polymer')
    if cap and cap[0]=='external_5prime_GTP':reasons.append('covalent_external_5prime_GTP')
    if not complete:reasons.append('ligand_incomplete_or_occupancy')
    if overlap:reasons.append('W0_broad_family')
    if rna_alt:reasons.append('RNA_altloc')
    shared={}
    for panel,pool in panels.items():
        total=exact=matches=0
        union=set()
        for key,chain,s in pool:
            if panel=='candidate' and key==k:continue
            hit=km(s)&km(seq);total+=1;exact+=int(seq==s)
            matches+=int(bool(hit));union|=hit
            if panel in ('candidate','W0') and (panel!='candidate' or k<key):
                matrix.append(dict(query=k,panel=panel,other=key,exact=int(s==seq),n_shared_20=len(hit)))
        assert total
        intersections.append(dict(id=k,panel=panel,panel_chains=total,exact_chains=exact,shared20_chains=matches,unique_shared20=len(union)))
        shared[panel+'_20mer']=len(union)
        if matches or exact:reasons.append(panel+'_overlap')
    state='EXCLUDE' if reasons else 'PROPOSE'
    if not reasons:
        proposal.append(dict(id=k,seq=seq,ccd=ccd))
    extras=dict(ccd=ccd,decision=state,reasons=join(reasons),family_conflict_W0=overlap,
                method=met,model=1,ensemble_models=len(models),assembly_detail=desc[2],
                asym_id_list=gen[2],identity_operation=1,ASU_RNA=len(asu_RNA),assembly_RNA=1,
                assembly_ligands=join(f'{c}@{a}' for a,c in free.items()),ligand_covalent=0,polymer_modifications=join(mods),
                gtp_link=join(cap),assembly_covale=join(connections),other_nonpoly=join(f'{c}@{x}' for x,c in groups.items() if x!=lig),
                C1=len(seq)-len(missing),coverage=f'{len(seq)-len(missing)}/{len(seq)}',RNA_alt=join(rna_alt),
                RNA_partial=join(rna_partial),adjacent_O3P=len(links3),O3P_outside=breaks,
                heavy_formula=sum(want.values()),observed_positive=len(visible),ligand_alt=alt,ligand_occupancy_flags=low,
                ligand_atoms_sha256=sha(join(sorted(f'{n}:{v[0]}' for n,v in visible.items()))),ligand_composition_complete=int(complete),
                asu35=int((near<=F(3.5)).sum()),asu_min=f'{near.min():.4f}',space_group=sg,
                pdb_sha256=metadata[k]['sha256'],**shared)
    info={z:prior[k][z] for z in ('Pre_exact','Pre_shared20','Pre_HW','Pre_HW_PDB','conservative_signal','Scr_exact','V21_exact')}
    base=dict(id=k,assembly='1',RNA=RNA,lig_asym=lig,family=family,ordinal1=dates[k],length=len(seq),sequence_sha=sha(seq),ion=ic,
              **info,missC1=join(missing),asu45=asu45,mate45=mate45,mate35=mate35,mate_min=mmin)
    assert list(base)==list(wa[0])
    audit.append(dict(**base,**extras))
    print(k,state,join(reasons),len(seq),len(seq)-len(missing),breaks,asu45,mate35,low,flush=True)
for k,c in TARGETS.items():gate(k,c)
assert len(matrix)==92 and len(audit)==8 and len(intersections)==32
products={'proposed_inputs.tsv':tabulate(proposal),'audit.tsv':tabulate(audit),'overlap.tsv':tabulate(intersections),
          'mutual.tsv':tabulate(matrix),'families.tsv':tabulate(families),'connections.tsv':tabulate(covalent),
          'sources.sha256':''.join(f'{v}  {k}\n' for k,v in sorted(inputs.items()))}
for name,z in products.items():
    p=D/name
    if len(sys.argv)>1:
        assert not (D/'SHA256SUMS').exists()
        with p.open('xb') as f:f.write(z.encode())
    else:assert p.read_bytes()==z.encode(),name
print('proposed',join(z['id'] for z in proposal),'inputs',len(inputs),'gemmi',gemmi.__version__,'numpy',np.__version__)
