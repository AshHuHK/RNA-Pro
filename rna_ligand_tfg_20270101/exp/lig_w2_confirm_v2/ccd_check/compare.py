"""Audit existing v2 features and conformer-free CCD graphs against assembly 1, model 1."""
import csv,json,collections,math
from rdkit import Chem,rdBase
from eligibility import D,allowed,release,rows,sha,targets
from inputs import cpu_inputs
def get(path):return json.loads((D/path).read_text())
def compare(pdb,c,date,b,p,g,f):
    (method,)=rows(b,'exptl','method')[0]
    assert [q for i,q in rows(b,'pdbx_struct_assembly','id oligomeric_count') if i=='1']==['1']
    assert [q for i,q in rows(b,'pdbx_struct_oper_list','id type') if i=='1']==['identity operation']
    ((op,asym),)=[(op,ids) for i,op,ids in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if i=='1']
    assert op=='1'
    asym=asym.split(',')
    assert len(asym)==len(set(asym))
    entities=dict(rows(b,'struct_asym','id entity_id'))
    nonpoly=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    ((eid,kind,seq,can),)=rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can')
    seq,can=[''.join(s.split()) for s in (seq,can)]
    assert kind=='polyribonucleotide' and set(can)<=set('ACGU')
    (rna,)=[a for a in asym if entities[a]==eid]
    labels={a:nonpoly[entities[a]] for a in asym if a!=rna}
    (lig,)=[a for a in labels if labels[a]==c]
    assert set(labels.values()) <= {c,'HOH','NA','MG','BA','K','PO4','GTP'}
    poly=rows(b,'entity_poly_seq','num mon_id')
    assert [int(i) for i,v in poly]==list(range(1,len(can)+1))
    mods=[i+'='+v for i,v in poly if v not in ('A','C','G','U')]
    assert (seq==can)==(not mods)
    keys='pdbx_PDB_model_num label_asym_id label_comp_id label_seq_id label_atom_id type_symbol label_alt_id occupancy auth_seq_id Cartn_x Cartn_y Cartn_z'
    site=rows(b,'atom_site',keys)
    models={int(row[0]) for row in site}
    assert models==set(range(1,len(models)+1))
    heavy=[r[1:] for r in site if r[0]=='1' and r[1] in asym and r[5].upper() not in ('H','D','T')]
    rna_obs={int(i) for a,s,i,n,e,alt,occ,*_ in heavy if a==rna and float(occ)>0}
    missing=[i for i,v in poly if int(i) not in rna_obs]
    instance=set()
    atommap={}
    occupancy={}
    for a,s,i,n,e,alt,occ,auth,x,y,z in heavy:
        if a!=lig:continue
        assert s==c and not alt and n not in atommap and all(math.isfinite(float(t)) for t in (x,y,z))
        instance.add(auth)
        atommap[n]=e.upper()
        occupancy[n]=float(occ)
    assert len(instance)==1
    zero=sorted(n for n,o in occupancy.items() if o<=0)
    low=sorted(n+'='+str(o) for n,o in occupancy.items() if 0<o<1)
    zinfo=rows(b,'pdbx_unobs_or_zero_occ_atoms','PDB_model_num label_asym_id label_comp_id label_atom_id')
    assert sorted(n for m,a,s,n in zinfo if m=='1' and a==lig and s==c)==zero
    comp={n:e.upper() for s,n,e in rows(b,'chem_comp_atom','comp_id atom_id type_symbol') if s==c and e.upper() not in ('H','D','T')}
    assert atommap==comp
    assert set(g)==set('graph names elements smiles perms ref_conf_id rdkit'.split())
    assert g['rdkit']==rdBase.rdkitVersion
    mol=Chem.Mol(bytes.fromhex(g['graph']))
    assert mol.GetNumConformers()==0 and mol.GetNumHeavyAtoms()==mol.GetNumAtoms()==len(atommap)
    assert len(Chem.GetMolFrags(mol))==1 and g['smiles']==Chem.MolToSmiles(mol,True)
    assert g['perms']==list(map(list,mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=10001)))
    assert g['elements']==[t.GetSymbol() for t in mol.GetAtoms()]
    assert g['ref_conf_id']==f['ref_conf_id']>=0 and f['ref_conf_type']=='rdkit'
    for obj in [g,f]:
        assert list(atommap)==obj['names'] and list(atommap.values())==[e.upper() for e in obj['elements']]
    assert f['ref_mask']==[1]*len(atommap)
    names=g['names']
    edges=sorted(sorted([names[t.GetBeginAtomIdx()],names[t.GetEndAtomIdx()]]) for t in mol.GetBonds())
    cifedges=sorted(sorted([x,y]) for s,x,y in rows(b,'chem_comp_bond','comp_id atom_id_1 atom_id_2') if s==c and x in atommap and y in atommap)
    assert edges==cifedges==f['bonds']
    connections=rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_atom_id ptnr1_label_seq_id ptnr1_symmetry ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_atom_id ptnr2_label_seq_id ptnr2_symmetry pdbx_dist_value')
    assert len(connections)==len(list(b.find_values('_struct_conn.conn_type_id')))
    cov=[];metal=[]
    for typ,a1,s1,n1,i1,sym1,a2,s2,n2,i2,sym2,dist in connections:
        if lig in (a1,a2):assert typ in ('metalc','hydrog'),(pdb,typ)
        if a1 not in asym or a2 not in asym:continue
        record=f'{a1}/{s1}{i1}/{n1}-{a2}/{s2}{i2}/{n2}@{dist}'
        if typ.startswith('coval'):
            assert sym1==sym2=='1_555'
            cov.append(record)
        if typ=='metalc' and lig in (a1,a2):metal.append(record)
    if 'GTP' in labels.values():
        assert pdb=='9IWF' and rna=='A' and lig=='L' and labels['C']=='GTP'
        assert cov==["A/G1/P-C/GTP/O3'@1.560"]
        assert (rna,'G','1','P') in {tuple(r[:4]) for r in heavy if float(r[6])>0}
        assert ('C','GTP','',"O3'") in {tuple(r[:4]) for r in heavy if float(r[6])>0}
    reason=list(mods)+[n+'=zero_occupancy' for n in zero]
    status='REVIEW_cap' if 'GTP' in labels.values() else ('EXCLUDE' if reason else 'PASS')
    return dict(pdb=pdb,ccd=c,release=date,ordinal1=date,method=method,models=len(models),model=1,assembly=1,
        RNA=rna,ligand=lig,polymer_length=len(can),observed_RNA=len(rna_obs),missing_RNA=','.join(missing),
        modified_RNA=','.join(mods),nonpolymers=json.dumps(dict(collections.Counter(labels.values())),sort_keys=True),
        covalent='|'.join(cov),ligand_metal='|'.join(metal),ligand_covalent=0,heavy=len(atommap),ref_mask=sum(f['ref_mask']),
        positive_occ=len(atommap)-len(zero),zero=','.join(zero),partial=','.join(low),name_element_order='PASS',
        adjacency='PASS',heavy_bonds=len(edges),stereo_perms=len(g['perms']),conformers=mol.GetNumConformers(),
        native_ACGU_and_ligand_screen=status,reason=','.join(reason) or ('external_GTP' if 'GTP' in labels.values() else ''))
if __name__=='__main__':
    assert get('cpu_inputs.json')==cpu_inputs()
    graphs=get('graphs.json');features=get('features.json')
    assert set(graphs)==set(features)==set(allowed.values())
    records=[];src=[release]
    for k,c,d,b,p in targets():
        result=compare(k,c,d,b,p,graphs[c],features[c])
        src.append(p);records.append(result)
        print(k,c,result['native_ACGU_and_ligand_screen'],result['reason'],result['missing_RNA'])
    print('Totals', {n:sum(r[n] for r in records) for n in ('heavy','ref_mask','positive_occ','heavy_bonds')})
    with (D/'audit.tsv').open('x') as fo:
        writer=csv.DictWriter(fo,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    with (D/'structure.sha256').open('x') as fo:
        for path in src:print(sha(path),path,sep='  ',file=fo)
