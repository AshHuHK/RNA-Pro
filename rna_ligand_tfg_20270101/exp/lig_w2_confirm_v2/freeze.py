"""Join physical eligibility and independent host-CCD review; produce blind roster only."""
import csv,hashlib,os,json
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader((D/p).open(),delimiter='\t'))
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
assert sha('curation/audit.tsv')=='211c631fbfad7f4e3381c8fa364444e6420a6293478530a1fe92884de2c8ec1d'
assert sha('ccd_check/graphs.json')=='58ff158982cee2cea1e02df6915d1f1ef2bcf754b6900b5a7e5a1ca4beb2c353'
A=read('curation/audit.tsv')
F,G=[json.loads((D/'ccd_check'/(s+'.json')).read_bytes()) for s in ('features','graphs')]
Q={q['id']:q for q in read('curation/proposed_inputs.tsv')}
assert len(A)==8 and {r['id'] for r in A if r['decision']=='PROPOSE'}==set(Q)
for r in A:
    k=r['id'];ccd=r['ccd']
    x=F[ccd];g=G[ccd]
    assert x['ref_conf_type']=='rdkit' and all(v==1 for v in x['ref_mask']) and len(x['ref_mask'])==len(g['names'])
    assert set(zip(g['names'],g['elements']))==set(zip(x['names'],x['elements']))
    if k not in Q:
        print(k,'EXCLUDE',r['reasons'])
        continue
    q=Q[k];n=len(q['seq'])
    assert list(q)==['id','seq','ccd'] and ccd==q['ccd'] and n==int(r['length']) and set(q['seq'])<=set('ACGU')
    assert hashlib.sha256(q['seq'].encode()).hexdigest()==r['sequence_sha']
    assert '2021-10-01'<=r['ordinal1']<='2025-06-30' and r['assembly']==r['model']==r['assembly_RNA']=='1'
    assert not any(r[f] for f in ('reasons','polymer_modifications','gtp_link','assembly_covale','ligand_alt','ligand_occupancy_flags'))
    assert all(int(r[f])==0 for f in ('train_20mer','dev_20mer','W0_20mer','candidate_20mer','ligand_covalent','O3P_outside'))
    assert int(r['observed_positive'])==len(g['names']) and r['ligand_composition_complete']=='1'
    assert not r['family_conflict_W0'] and r['assembly_ligands']==ccd+'@'+r['lig_asym']
    print(k,'KEEP',ccd,n,r['method'],r['coverage'],r['ensemble_models'],r['family'])
assert len({r['family'] for r in A if r['id'] in Q})==len(Q)
with (D/'confirm_inputs.tsv').open('xb') as h:h.write((D/'curation/proposed_inputs.tsv').read_bytes())
with (D/'graphs.json').open('x') as h:json.dump({r['ccd']:G[r['ccd']] for r in Q.values()},h,sort_keys=True)
print('N',len(Q),'smallest attainable two-sided sign flip when no ties',2/2**len(Q))
print('SHA',sha('confirm_inputs.tsv'),sha('graphs.json'))
