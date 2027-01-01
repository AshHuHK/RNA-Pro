"""Compare only the requested public IDs to frozen training metadata. Never ingest legacy structural labels."""
from inventory import *
import re
t=load(root/'inventory.json');want={r['pdb'] for r in t};pin=E/'lig_w1_rfm_pure21/prep/ids.jsonl'
ids=list(map(json.loads,pin.read_text().splitlines()))
fam={u['id']:set(u['fams']) for u in ids};assert len(fam)==712
out0=[];manifest=T.parent/'work_rfm_lw_ssadapter_20261221/wave13_omni_data_20261222/OMNI_FULL_MANIFEST.jsonl'
fmap={}
with manifest.open('rb') as f:
    for line in f:
        sub=line[9:13].decode('ascii').upper()
        if sub not in want and sub not in fam:continue
        z=json.loads(line);assert z['pdb'].upper()==sub
        rr=set(z['chain_family_ids'])|{z['primary_family_id']}
        if sub in fam:
            assert fam[sub]==rr
            fmap[sub]=True
        else:
            assert len(rr)==1 and 'F_NONE' not in rr and sub not in fmap
            fmap[sub]=(next(iter(rr)),hashb(line),z['release_date'],z['chain_lengths'])
assert set(fmap)==(want|set(fam)) and len(fmap)==727
prev={r['id']:r for r in read(root/'strata.tsv')}
for r in t:
    k=r['pdb'];ff,h,dt,lens=fmap[k];assert dt==r['ordinal1'];z=prev[k]
    train=[q['id'] for q in ids if q['split']=='train' and ff in q['fams']]
    dev=[q['id'] for q in ids if q['split']=='dev' and ff in q['fams']]
    match=bool(train or dev or int(z['train20']) or int(z['dev20']))
    tier='omit' if not r['name'] else 'declared_overlap' if match else 'normalized' if r['scope']!='standard' else 'declared_clean'
    joint=tier=='declared_clean' and z['tier']=='proxy_primary'
    out0.append(dict(id=k,name=r['name'],family=r['family'],declared=ff,train=train,dev=dev,train20=z['train20'],dev20=z['dev20'],id_tier=tier,title_screen=z['tier'],joint_primary=joint,meta_lens=lens,mmcif_L=r['L'],line_sha=h))
    print(k,ff,tier,z['tier'],joint)
tab('declared.tsv',out0)
out('declared.json',out0)
