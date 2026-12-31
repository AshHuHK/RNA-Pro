"""Deduplicate after all arms are locked. No selection or scoring."""
from pathlib import Path
import os,hashlib,json,csv
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sets={k:read(root/f'inputs_{k[:2].lower()}/{k}.json') for k in ['A1_ext','A1_7Q48_8','A2_RFM_m','A2_RFM_Slot1']}
seqfile=root.parents[1]/'audits/b03_panel_audit/runlist_Post21.tsv'
assert sha(seqfile)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
with seqfile.open() as f:seq={v['id']:v['sequence'] for v in csv.DictReader(f,delimiter='\t')}
frozen=read(root/'verify/frozen.json')
assert frozen.keys()==seq.keys()==sets['A1_ext'].keys()==sets['A2_RFM_m'].keys()==sets['A2_RFM_Slot1'].keys()
mapping={k:{} for k in sets};entries=[]
for k in sorted(seq):
    ss=sorted(set(tuple(v[k]) for v in sets.values() if v.get(k)))
    tags={s:f'u{len(entries)+n:02d}' for n,s in enumerate(ss,1)}
    for s,tag in tags.items():
        assert len(s) in (8,12) and sorted(set(s))==list(s) and all(0<=i<len(seq[k]) and seq[k][i]=='G' for i in s)
        entries.append(dict(uid=tag,id=k,seed=20261231,entity='K2',tape_sha=frozen[k]['tape_sha'],S=list(s)))
    for branch,v in sets.items():
        if k in v:
            if not v[k]:assert k=='8FYH' and branch.startswith('A2')
            mapping[branch][k]=tags[tuple(v[k])] if v[k] else 'F'
assert sum(i!='F' for v in mapping.values() for i in v.values())==35
sentinels=[mapping['A1_ext'][n] for n in ('8K7W_A','8U5R_A')]
assert [len(v['S']) for v in entries if v['uid'] in sentinels]==[8,12]
plan=dict(entries=entries,sentinels=sentinels)
for name,obj in [('unique_sets.json',plan),('logical_map.json',mapping)]:
    with (root/name).open('x') as f:print(json.dumps(obj,sort_keys=True),file=f)
    print(name,sha(root/name))
print(len(entries),'unique',len(entries)*2,'C,T',sentinels)
print(mapping)
