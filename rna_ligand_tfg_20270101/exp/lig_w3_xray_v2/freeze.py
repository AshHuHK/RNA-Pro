from pathlib import Path as P
import hashlib,json,csv
def table(p):return list(csv.DictReader(open(p),delimiter='\t'))
def kmers(row):
    return {a[i:i+20] for a in row['seq'].split(',') for i in range(len(a)-19)}
roster=table('xray_confirm_inputs.tsv')
assert len(roster)==5
old=table('../../audits/lig_b43_review/w0_inputs.tsv')+table('../lig_w2_confirm_v2/confirm_inputs.tsv')
assert len(old)==12
g=json.load(open('graphs.json'))
feat=json.load(open('chem/features.json'))
for r in roster:
    assert not any(kmers(q)&kmers(r) for q in old+roster if r!=q)
    assert r['id'] not in [q['id'] for q in old]
    assert set(r['seq'])<=set('ACGU,') and len((r['seq']+r['protein']).replace(',',''))<=350
    k=r['ccd'];f=feat[r['id']]
    assert g[k]['ref_conf_id']>=0
    assert all(c['mask']==c['atoms'][1]-c['atoms'][0] for c in f['chains'][-int(r['n_lig']):])
    print(r['id'],k,r['n_lig'],f['atoms'],f['tokens'],len(kmers(r)))
for a,b in [('input_xray.py','chem/input_xray.py'),('xray_confirm_inputs.tsv','curation/proposed_inputs.tsv'),('graphs.json','chem/graphs.json')]:
    assert P(a).read_bytes()==P(b).read_bytes()
