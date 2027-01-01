"""Reconcile assembly copies against predicted-input layout without writing reference poses."""
import csv,json,math
import gemmi
from rdkit import Chem
from eligibility import D,allowed,release,sha,rows,targets
from input_xray import describe_xray

def table(name):
    with (D/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def load(name):return json.loads((D/name).read_text())

def write(name,records):
    with (D/name).open('x') as out:
        wr=csv.DictWriter(out,list(records[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader();wr.writerows(records)

def parse(b):
    st=gemmi.make_structure_from_block(b)
    [asm]=[a for a in st.assemblies if a.name=='1']
    copies=[(z,op.name) for gen in asm.generators for op in gen.operators for z in gen.subchains]
    assert copies and len(copies)==len(set(copies))
    assert rows(b,'exptl','method')==[['X-RAY DIFFRACTION']]
    assert {n for n, in rows(b,'atom_site','pdbx_PDB_model_num')}=={'1'}
    entity=dict(rows(b,'struct_asym','id entity_id'))
    polymer={i:(k,''.join(s.split()),''.join(t.split())) for i,k,s,t in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can')}
    small=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    n=[int(count) for i,count in rows(b,'pdbx_struct_assembly','id oligomeric_count') if i=='1']
    assert n==[sum(entity[a] in polymer for a,_ in copies)]
    assert all(entity[a] in polymer or entity[a] in small for a,_ in copies)
    return copies,entity,polymer,small

def check(k,c,day,b,gr,lig,feat,cpu):
    copies,entity,polymer,small=parse(b)
    rec=[(a,op,*polymer[entity[a]]) for a,op in copies if entity[a] in polymer]
    ligcopies=[(a,op) for a,op in copies if small.get(entity[a])==c]
    assert ligcopies
    assert all(t in ('polyribonucleotide','polypeptide(L)') for a,op,t,s,v in rec)
    chains=sorted(rec,key=lambda e:e[2]!='polyribonucleotide')
    mods=[a for a,op,t,s,v in rec if s!=v]
    info=rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol label_alt_id occupancy auth_seq_id Cartn_x Cartn_y Cartn_z')
    heavy=[row for row in info if row[4].upper() not in ('H','D','T')]
    # Flag near covalent first-to-last closure in unmodified RNA metadata.
    closure=[]
    for a,op,t,s,v in rec:
        if t!='polyribonucleotide' or s!=v:continue
        atoms={(i,n):list(map(float,xyz)) for z,comp,i,n,e,alt,o,auth,*xyz in heavy if z==a and not alt and float(o)>0}
        first=atoms.get(('1','P'))
        last=atoms.get((str(len(s)),"O3'"))
        if first and last and math.dist(first,last)<1.85:closure.append(f'{a}@{op}={math.dist(first,last):.3f}')
    key='conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_atom_id ptnr1_label_seq_id ptnr1_symmetry ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_atom_id ptnr2_label_seq_id ptnr2_symmetry pdbx_dist_value'
    con=rows(b,'struct_conn',key)
    assert len(con)==len(list(b.find_values('_struct_conn.conn_type_id')))
    disulf=[f'{a}/{s}{j}-{a2}/{s2}{j2}@{d}' for t,a,s,n,j,sym,a2,s2,n2,j2,sym2,d in con if t=='disulf' and (a,sym)==(a2,sym2)]
    graph=gr[c];form=lig[c]
    names=graph['names'];expected={n:e.upper() for n,e in zip(names,graph['elements'],strict=True)}
    assert len(names)==len(expected)==sum(form['ref_mask'])==len(form['ref_mask'])
    m=Chem.Mol(bytes.fromhex(graph['graph']))
    assert m.GetNumConformers()==0 and m.GetNumHeavyAtoms()==m.GetNumAtoms()==len(names)
    assert m.GetNumBonds()==len(form['bonds']) and Chem.MolToSmiles(m,True)==graph['smiles']
    assert graph['perms']==list(map(list,m.GetSubstructMatches(m,uniquify=False,useChirality=True,maxMatches=10001)))
    chem={n:e.upper() for s,n,e in rows(b,'chem_comp_atom','comp_id atom_id type_symbol') if s==c and e.upper() not in ('H','D','T')}
    assert chem==expected
    bonds=sorted(sorted([n,v]) for s,n,v in rows(b,'chem_comp_bond','comp_id atom_id_1 atom_id_2') if s==c and n in expected and v in expected)
    assert bonds==form['bonds']
    multi=[];failure=[]
    for a,op in ligcopies:
        occ={};atoms={};residues=set()
        for z,s,i,n,e,alt,o,auth,*xyz in heavy:
            if z!=a:continue
            assert s==c and not alt and n not in atoms and all(math.isfinite(float(x)) for x in xyz)
            residues.add(auth);atoms[n]=e.upper();occ[n]=float(o)
        assert len(residues)==1 and all(expected[n]==e for n,e in atoms.items())
        missing=sorted(set(expected)-set(atoms))
        flags=sorted(n for model,z,s,n in rows(b,'pdbx_unobs_or_zero_occ_atoms','PDB_model_num label_asym_id label_comp_id label_atom_id') if model=='1' and z==a and s==c and n in expected)
        assert flags==missing
        if missing:failure.append('missing_atoms')
        if min(occ.values())!=1.0 or max(occ.values())!=1.0:failure.append('partial_occupancy')
        direct=[r for r in con if a in (r[1],r[6])]
        assert all(r[0] in ('hydrog','metalc') for r in direct)
        assert list(atoms)==[n for n in names if n in atoms]
        multi.append(dict(id=k,ccd=c,asym=a,op=op,expected=len(names),observed=len(atoms),positive=sum(v>0 for v in occ.values()),
            mask=sum(form['ref_mask']),ordered_match=int(not missing),missing=','.join(missing),occ_min=min(occ.values()),occ_max=max(occ.values()),
            partial_count=sum(0<v<1 for v in occ.values()),heavy_edges=len(bonds),ligand_covalent=0,ligand_metal=sum(r[0]=='metalc' for r in direct)))
    nres=sum(len(v) for a,op,t,s,v in rec)
    if nres>350 and any(t=='polypeptide(L)' for a,op,t,s,v in rec):failure.append('over_350')
    if mods:failure.append('modified_polymer')
    if closure:failure.append('RNA_ring')
    if k in cpu:
        row=cpu[k]
        assert row['ccd']==c and int(row['n_lig'])==len(ligcopies)
        def sequence(kind):return ','.join(s for a,op,t,s,v in rec if t==kind)
        assert row['seq']==sequence('polyribonucleotide') and row['protein']==sequence('polypeptide(L)')
        t=feat[k]
        assert len(t['chains'])==len(chains)+len(ligcopies)
        assert t['tokens']==nres+len(names)*len(ligcopies)
        start=0
        for h in t['chains']:
            assert h['atoms'][0]==start and h['mask']==h['atoms'][1]-start
            start=h['atoms'][1]
        assert t['atoms']==start
        for h in t['chains'][len(chains):]:
            assert h['kind']=='ligand' and h['mask']==len(names)
    else:assert mods
    s=dict(id=k,ccd=c,ordinal1=day,polymers=','.join(f'{a}@{op}' for a,op,*_ in chains),residues=nres,
        ligands=','.join(f'{a}@{op}' for a,op in ligcopies),modified=','.join(mods),closure_A=','.join(closure),
        receptor_disulfide='|'.join(disulf),cpu_atoms=feat.get(k,{}).get('atoms',''),cpu_tokens=feat.get(k,{}).get('tokens',''),
        screen=';'.join(sorted(set(failure))) or 'PASS')
    return s,multi

if __name__=='__main__':
    assert sha(D/'panel.tsv')=='1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec'
    panel=table('panel.tsv');rows_cpu=table('allcpu.tsv')
    assert rows_cpu[:len(panel)]==panel and panel[:-1]==table('priority.tsv')
    cpu={r['id']:r for r in rows_cpu}
    gr,lig,feat=[load('allcpu/'+n+'.json') for n in ('graphs','ligands','features')]
    assert set(gr)==set(lig)==set(allowed.values()) and set(feat)==set(cpu)
    for name,obj in [('graphs',gr),('ligands',lig),('features',feat)]:
        older=load('priority/'+name+'.json')
        assert all(obj[k]==v for k,v in older.items())
    records=[];dst=[];source=[release]
    for k,c,day,b,p in targets():
        summary,multi=check(k,c,day,b,gr,lig,feat,cpu)
        print(k,c,summary['screen'],summary['ligands'])
        records.append(summary);dst+=multi;source.append(p)
    keep={r['id'] for r in panel}
    assert keep=={r['id'] for r in records if r['screen']=='PASS'}
    print('panel totals',len(keep),sum(r['id'] in keep for r in dst),{name:sum(r[name] for r in dst if r['id'] in keep) for name in ('expected','observed','positive','mask','heavy_edges','ligand_covalent','ligand_metal')})
    write('assembly.tsv',records);write('copies.tsv',dst)
    with (D/'structure.sha256').open('x') as out:
        for path in source:print(sha(path),path,sep='  ',file=out)
    for name,subject in (('graphs',gr),('features',feat)):
        with (D/(name+'.json')).open('x') as out:json.dump({r['ccd' if name=='graphs' else 'id']:subject[r['ccd' if name=='graphs' else 'id']] for r in panel},out,sort_keys=True)
