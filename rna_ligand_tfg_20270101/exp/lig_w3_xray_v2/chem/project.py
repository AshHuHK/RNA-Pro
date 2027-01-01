"""CPU chemistry layout check for primary and supplemental cases plus excluded controls."""
import csv
from eligibility import D,targets,rows,allowed
with (D/'priority.tsv').open() as f:
    primary=list(csv.DictReader(f,delimiter='\t'))
controls=[]
for k,c,date,b,p in targets():
    if k in ('8KBF','7V2Z','9BUN'):
        polys={i:(t,''.join(s.split())) for i,t,s in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code')}
        entities=dict(rows(b,'struct_asym','id entity_id'))
        nonpoly=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
        [ids]=[sub.split(',') for i,op,sub in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if i=='1' and op=='1']
        def text(kind):return ','.join(polys[entities[i]][1] for i in ids if entities[i] in polys and polys[entities[i]][0]==kind)
        rec=dict(id=k,seq=text('polyribonucleotide'),protein=text('polypeptide(L)'),ccd=c,n_lig=str(sum(nonpoly.get(entities[i])==c for i in ids)))
        (primary if k=='9BUN' else controls).append(rec)
with (D/'allcpu.tsv').open('x') as f:
    w=csv.DictWriter(f,list(primary[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(primary+controls)
