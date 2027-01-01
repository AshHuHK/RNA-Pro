"""Conservative title-based family grouping and shortlist provenance."""
from gate import *
assert sys.argv[1:] in ([],['--emit'])
W=read(T/'audits/lig_b43_review/w0_audit.tsv','8a66ad808fa7955dbc7aa127d88f4e55d35645607c74f8e397bc0aa4c8419b93')
C=read(T/'exp/lig_w2_confirm_v2/curation/audit.tsv','211c631fbfad7f4e3381c8fa364444e6420a6293478530a1fe92884de2c8ec1d')
past={r['family']:r['id'] for r in W+C if r['id'] in {t['id'] for t in w0+c4}}
assert len(past)==12 and past['ZTP']=='9BZC' and past['preQ1-I']=='7E9I' and past['Mango-III']=='8U5J'
audit={r['id']:r for r in read(D/'audit.tsv')}
rowscan={r['id']:r for r in read(D/'supplement_candidates.tsv')}
kept={r['id'] for r in read(D/'proposed_inputs.tsv')}
evidence={'8HB8':'nad-ii riboswitch','8K7W':'broccoli aptamer','7EDL':'ribosomal decoding site','8TG4':'tpt1','9BUN':'rhobast'}
assert kept==set(evidence)
for k,t in evidence.items():
    assert t in rowscan[k]['title'].lower()
    assert rowscan[k]['title']==audit[k]['title'] and not rowscan[k]['fails']
    assert audit[k]['family'] not in past
assert len({audit[k]['family'] for k in kept})==len(kept)
candidates=[]
for k,r in rowscan.items():
    title=r['title'].lower()
    anchor=''
    if k in audit:
        why=audit[k]['status']
        anchor='8K7W' if k=='8K85' else ''
    elif r['fails']:
        why='header_exclusion'
    elif 'ztp riboswitch' in title:
        why='prior_broad_group';anchor=past['ZTP']
    elif 'mango ii' in title:
        why='prior_broad_group';anchor=past['Mango-III']
    elif 'preq1' in title:
        why='prior_broad_group';anchor=past['preQ1-I']
    elif 'rhobast' in title:
        why='repeat_family';anchor='9BUN'
    elif 'ribosomal decoding site' in title:
        why='repeat_family';anchor='7EDL'
    elif r['ligand'].split(',')[0] in ('AU','NI4'):
        why='metal_or_inorganic'
    else:
        why='not_advanced'
    candidates.append(dict(id=k,panel=r['panel'],status=why,group_anchor=anchor,title=r['title']))
assert [r['group_anchor'] for r in candidates if r['id'] in ('8VQV','8VVJ')]==['9BZC','9BZC']
assert {r['id'] for r in candidates if r['status']=='PROPOSE'}==kept
put('family_triage.tsv',table(candidates))
print('B header records',sum(r['panel']=='B' for r in candidates))
print('all',dict(Counter(r['status'] for r in candidates)))
