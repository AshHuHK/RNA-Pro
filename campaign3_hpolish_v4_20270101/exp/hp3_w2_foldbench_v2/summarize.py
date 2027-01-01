"""Aggregate the immutable production receipts only. All ranks were frozen on raw confidence."""
from pathlib import Path
from collections import Counter
from statistics import mean,median
import csv,json,io,os
D=Path(__file__).resolve().parent
assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
def read(path):
    with (D/path).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def save(path,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(rows)
    p=D/path
    if p.exists():assert p.read_text()==s.getvalue(),p
    else:
        with p.open('x') as f:f.write(s.getvalue())

fields='safe rr15 rr20 rp15 rp20 nb15 nb20 bond_bad flipped link_bad narrow'.split()
modes=['v31','v4_allh']
native=read('matrix.tsv')
checked=read('check/pairs.tsv')
invocations=read('check/outputs.tsv')
pairs={(x['id'],x['seed'],x['mode']):x for x in checked}
assert len(pairs)==len(checked)==54 and len(native)==27 and len(invocations)==108
decisions=[]
for n in native:
    id,seed=n['name'],n['seed']
    group='primary_'+n['kind'] if n['group']=='primary' else id
    for mode in modes:
        p=pairs[id,seed,mode]
        folder=D/'cli/outputs'/id/seed/mode
        a=(folder/'first/receipt.json').read_bytes()
        assert a==(folder/'repeat/receipt.json').read_bytes()
        j=json.loads(a)
        assert j['status']==p['status'] and n['cif_sha']==p['input_sha256']
        assert j['pb_policy']==j['probe_policy']=='off'
        d=dict(id=id,seed=seed,rank=int(n['rank']),group=group,mode=mode,status=j['status'],
               reasons=json.dumps(j['reasons'],ensure_ascii=False),rc=int(p['returncode']),
               seconds=float(p['elapsed_s']),repeat_seconds=float(p['repeat_elapsed_s']),
               protein_max_diff=p['protein_max_diff'],max_move=float(p['max_move']))
        for side in ['before','after']:
            q=j[side]
            for k in fields:d[side+'_'+k]=int(q[k])
            assert q['nb15']==q['rr15']+q['rp15'] and q['nb20']==q['rr20']+q['rp20']
            assert q['frozen_move']==0 and not q['chem']['applicable']
        candidate=j.get('candidate') or {}
        for k in ['safe','rr15','rr20','rp15','rp20','rr_min','extra_min','link_bad','narrow','flipped','bond_bad','max_move']:
            d['candidate_'+k]=candidate.get(k)
        d['after_extra_min']=j['after']['extra_min']
        if d['status']=='rollback':
            assert j['after']==j['before'] and d['rc']==1
        decisions.append(d)
    assert all(decisions[-1]['before_'+k]==decisions[-2]['before_'+k] for k in fields)
summary=[]
for group,nt in [('primary_rna',2),('primary_rnp',5),('primary',7),('fb03',1),('fb09',1)]:
    for which in ['all','top1']:
        for mode in modes:
            rows=[q for q in decisions if q['mode']==mode and (which=='all' or q['rank']==1)
                and (q['group']==group or group=='primary' and q['group'].startswith('primary_'))]
            assert len(rows)==nt*(3 if which=='all' else 1) and len({q['id'] for q in rows})==nt
            c=Counter(q['status'] for q in rows)
            d=dict(group=group,selection=which,mode=mode,n=len(rows),accepted=c['accepted'],
                   unchanged=c['unchanged'],rollback=c['rollback'])
            for k in fields:
                for t in ['before','after']:d[t+'_'+k]=sum(q[t+'_'+k] for q in rows)
            f=[float(q['protein_max_diff']) for q in rows if q['protein_max_diff']!='']
            d.update(protein_max_diff=max(f) if f else None,max_move=max(q['max_move'] for q in rows))
            summary.append(d)
            print(group,which,mode,len(rows),dict(c),'raw -> final',*(k+'='+str(d['before_'+k])+'->'+str(d['after_'+k]) for k in fields if d['before_'+k] or d['after_'+k]))
for m in modes+['both']:
    s=[q for q in invocations if q['mode']==m or m=='both']
    a=[float(q['elapsed_s']) for q in s]
    print('timing',m,len(s),'mean median min max',mean(a),median(a),min(a),max(a),
        'returncode',dict(Counter(q['returncode'] for q in s)),'protein atoms checked',sum(int(q['n_protein']) for q in s),
        'noncoord fields',sum(int(q['n_noncoord_fields']) for q in s),'pLDDT max err',max(float(q['plddt_max_error']) for q in s))
for q in decisions:
    if q['status']=='rollback' or not q['after_safe']:
        print('review',q['id'],q['seed'],q['rank'],q['mode'],q['status'],q['reasons'],q['after_safe'])
save('decisions.tsv',decisions);save('summary.tsv',summary)
