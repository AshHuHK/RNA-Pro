"""Sequence metadata only. Canonical-only projections also test rejected candidates' ligand features."""
import json
from eligibility import D, targets, rows
def cpu_inputs():
    specs=[]
    for k,c,day,b,p in targets():
        ((seq,),)=rows(b,'entity_poly','pdbx_seq_one_letter_code_can')
        seq=''.join(seq.split())
        assert set(seq)<=set('ACGU')
        specs.append(dict(name='rna_ligand',sequences=[dict(rnaSequence=dict(sequence=seq,count=1)),dict(ligand=dict(ligand='CCD_'+c,count=1))]))
    return specs
if __name__=='__main__':
    with (D/'cpu_inputs.json').open('x') as fp:json.dump(cpu_inputs(),fp,sort_keys=True)
