"""One to one crosscheck with the panel actually given to the other generator."""
from common import *
a=read(U/'curation/audit.tsv')
b={q['id']:q for q in load(X/'curation.json')}
assert len(a)==len(b)==8 and set(b)=={q['id'] for q in a}
assert sha(C/'graphs.json')==sha(U/'graphs.json')
assert sha(X/'candidate_inputs.tsv')==sha(U/'confirm_inputs.tsv')==sha(C/'confirm_inputs.tsv')
review=[]
for s in a:
    k=s['id'];r=b[k]
    matches={key:str(r[col]) for key,col in dict(ordinal1='release',assembly='assembly',RNA='chain',lig_asym='lig_chain',
       pdb_sha256='filename_sha',sequence_sha='sequence_sha',length='n_nt',C1='n_C1',ccd='ccd',ensemble_models='models',
       train_20mer='train_k20',dev_20mer='dev_k20',W0_20mer='w0_k20',asu45='native45',observed_positive='ligand_found',
       adjacent_O3P='n_links',heavy_formula='ligand_ccd').items()}
    matches.update(missC1=','.join(map(str,r['missing'])),decision='PROPOSE' if r['eligible'] else 'EXCLUDE',
                   model='1',candidate_20mer=str(len(r['candidate_k20'])),ligand_covalent=str(int(r['ligand_linked'])))
    for key,value in matches.items():assert s[key]==value,(k,key,value,s[key])
    review.append(dict(id=k,fields=len(matches),**matches))
assert sum(r['decision']=='PROPOSE' for r in review)==4
if __name__=='__main__':
    print('panel parity',len(review),sum(r['fields'] for r in review))
    if not (X/'SHA256SUMS').exists() and not (X/'panel_parity.tsv').exists():table(X/'panel_parity.tsv',review)
