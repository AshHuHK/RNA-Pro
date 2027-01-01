"""Disclosure only. The history table does not choose entries."""
from gate import *
assert sys.argv[1:] in ([],['--emit'])
panel=read(D/'proposed_inputs.tsv','1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec')
past={r['pdb']:r for r in read(T/'audits/lig_b43_review/screen.tsv','50924baf66bd79fb45278145a3be8caba084c7324681cb8219fdd24bb84b90ea')}
src=T/'exp/lig_w1_rfm_pure21/prep/ids.jsonl'
pin(src,'80017bc1e086a46ded6b1f6f1b9d28f0222317b4127338329144c9a4933dc09c')
items=list(map(json.loads,src.read_text().splitlines()))
assert Counter(r['split'] for r in items)=={'train':681,'dev':31} and max(r['ordinal1'] for r in items)<='2021-09-29'
result=[]
for r in panel:
    k=r['id'];seq=set(r['seq'].split(','))
    info=dict(id=k,Pre_exact=past.get(k,{}).get('Pre_exact',''),Pre_shared20=past.get(k,{}).get('Pre_shared20',''))
    for p in ['train','dev']:
        info[p+'_20mer']=','.join(t['id']+':'+c for t in items if t['split']==p for c,s in zip(t['chain'],t['seq']) if any(words(s)&words(q) for q in seq))
        info[p+'_exact']=','.join(t['id']+':'+c for t in items if t['split']==p for c,s in zip(t['chain'],t['seq']) if s in seq)
    result.append(info)
put('historical.tsv',table(result))
print(table(result),end='')
