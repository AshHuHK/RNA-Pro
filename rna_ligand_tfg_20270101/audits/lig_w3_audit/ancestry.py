"""Time-separated same-sequence evidence for 7EDL. Metadata only, never part of a prediction or score."""
from tools55 import *
src=T.parent/'work_rfm_lw_ssadapter_20261221/wave13_omni_data_20261222/OMNI_TEMPORAL_MANIFEST.jsonl'
checkp(src,'664a58461cf17d175fee1ff49788a19652783599e227cc6c770388a296e51ebd')
q=next(r['seq'].split(',')[0] for r in read(D/'eligible.tsv') if r['id']=='7EDL')
old={r['pdb'].upper():r['release_date'] for r in map(json.loads,src.open()) if '1900-01-01'<r['release_date']<='2021-09-30' and q in [v.upper().replace('T','U') for v in r['sequences']]}
assert set(old)=={'4PDQ','5Z1H','6JBF','6JBG'}
cal={r['Entry ID']:r['Release Date'] for r in csv.DictReader(CAL.open()) if r['Entry ID'] in old};assert old==cal
report=[]
for k,d in sorted(old.items()):
    fp=MM/(k+'.cif')
    if not fp.exists():fp=CAL.parent/(k.lower()+'.cif')
    b=gemmi.cif.read_file(str(fp)).sole_block()
    assert [v for i,v in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[d]
    pol=[''.join(s.split()) for t,s in rows(b,'entity_poly','type pdbx_seq_one_letter_code_can') if t=='polyribonucleotide']
    codes={s for s, in rows(b,'pdbx_entity_nonpoly','comp_id')}
    assert q in pol
    report.append(dict(pre=k,date=d,equal_RNA=q in pol,same_CCD='GET' in codes,nonpoly=sorted(codes),sha=sha(fp)))
    print(k,d,report[-1]['equal_RNA'],report[-1]['same_CCD'],sorted(codes))
table(D/'pre7EDL.tsv',report)
