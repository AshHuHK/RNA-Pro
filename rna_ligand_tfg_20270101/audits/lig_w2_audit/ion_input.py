"""Strict roster for fixed Type-D2 perturbation. No native ion coordinates are exported."""
from pathlib import Path
import csv,hashlib,json,os,gemmi,numpy as np
X=Path(__file__).resolve().parent;T=X.parents[1];A=T/'exp/lig_a42_audit';B=X.parent/'lig_b43_review'
p=T/'exp/lig_w2_ion_d2/ion_inputs.tsv'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not p.exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(b,t,c):return [tuple(map(gemmi.cif.as_string,x)) for x in b.find('_'+t+'.',c.split())]
def read(f):return list(csv.DictReader(f.open(),delimiter='\t'))
assert sha(A/'candidates.tsv')=='a7834fdc2461ea0e53fb7c610421843f6647c3e841ebf00064fd31cad6d7d5b5'
out=[];rec={}
for k,n in [('8ITS',46),('7EQJ',76),('8K2Z',57)]:
    a=next(r for r in read(A/'candidates.tsv') if r['pdb']==k)
    ass=next(r for r in read(B/'assemblies.tsv') if r['pdb']==k and r['assembly']=='1')
    q=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(k+'.cif')
    assert sha(q)==a['sha256'] and '2021-09-30'<a['ordinal1']<='2025-06-30'
    b=gemmi.cif.read_file(str(q)).sole_block()
    assert [v for i,v in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[a['ordinal1']]
    assert [v for i,v in rows(b,'pdbx_struct_assembly','id oligomeric_details') if i=='1']==['monomeric']
    chains=[(h,op) for aid,op,cs in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if aid=='1' for h in cs.split(',')]
    assert all(op=='1' for h,op in chains)
    ops=rows(b,'pdbx_struct_oper_list','id '+' '.join('matrix[%s][%s]'%(i,j) for i in [1,2,3] for j in [1,2,3])+' vector[1] vector[2] vector[3]')
    assert np.array_equal(np.array(next(r[1:] for r in ops if r[0]=='1'),float),np.r_[np.eye(3).ravel(),[0,0,0]])
    assert ass['RNA']=='A@1' and ass['N_RNA']=='1' and ass['N_Lig']=='0' and int(ass['C1'])==n
    codes=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'));entities=dict(rows(b,'struct_asym','id entity_id'))
    raw={h:codes.get(entities[h],'RNA') for h,op in chains}
    assert [j for j in raw if raw[j]=='RNA']==['A'] and set(raw.values())<={'RNA','HOH','MG','NA'}
    ion={h:t for h,t in raw.items() if t in ('MG','NA')}
    assert len(ion)==int(ass['N_Ion'])
    seq=''.join(c for e,i,c in rows(b,'entity_poly_seq','entity_id num mon_id') if e==entities['A'])
    assert seq==a['seq'] and set(seq)<=set('ACGU') and len(seq)==n
    assert not [t for t,*z in rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id') if t.startswith('covale')]
    out.append([k,seq])
    rec[k]=dict(id=k,release=a['ordinal1'],length=n,seq_sha=hashlib.sha256(seq.encode()).hexdigest(),file_sha=sha(q),rna='A',ion=ion,assembly='1',L=n)
    print(k,rec[k]['release'],n,ion)
with p.open('x') as f:csv.writer(f,delimiter='\t',lineterminator='\n').writerows([['id','seq']]+out)
with (X/'ion_inventory.json').open('x') as f:json.dump(rec,f,sort_keys=True)
print(sha(p))
