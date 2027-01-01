"""Numerical cross-check of the development evidence and repeat timings."""
import csv,json,hashlib,statistics
from pathlib import Path as P
from collections import Counter
assert __debug__
def read(path):return list(csv.DictReader(open(path),delimiter='\t'))
def sha(path):return hashlib.sha256(P(path).read_bytes()).hexdigest()
def key(r):return tuple(r[k] for k in ('mode','base','target','seed'))
t={key(r):r for f in ['v4time.tsv','v42time.tsv'] for r in read(f)}
z={key(r):r for r in read('repeat/time.tsv')}
cold={key(r):r for r in read('cold.tsv')}
assert len(t)==len(z)==234 and set(t)==set(z) and len(cold)==60
for k,r in t.items():
    p=P('poses').joinpath(*k)
    q=json.loads((p/'receipt.json').read_text())
    assert q['output_sha256']==sha(p/'polished.cif')==r['sha256']==z[k]['sha256']
    assert r['status']==z[k]['status']==q['status']
    for name in ['polished.cif','receipt.json']:
        assert sha(p/name)==sha('repeat'/p/name)
        if k in cold:
            assert sha(p/name)==sha(P('cold').joinpath(*k)/('output.cif' if name=='polished.cif' else 'report.json'))
    if r['mode'].startswith('v42_') and r['status']=='accepted':
        assert q['stages'][1]['oh_rescanned']>0 and len(q['stages'])==3
print('PASS repeat 234, cold 60, every output and receipt exact')
for mode in ['v4_allh','v42_allh','v42_rnp']:
    for panel in ['w0','rnp']:
        group=[k for k in t if t[k]['mode']==mode and t[k]['panel']==panel]
        for name,run in [('main',t),('repeat',z),('cold',cold)]:
            vals=[float(run[k]['seconds']) for k in group if k in run]
            if vals:print(mode,panel,name,len(vals),statistics.median(vals))
for p in ['dev_a','dev_b']:
    s=read(p+'/probe.tsv')
    for subset in ['1','all']:
        items=[i for i in s if subset=='all' or i['rank']==subset]
        print(p,subset,len(items),{k:sum(int(i[k]) for i in items) for k in ['safe','new','raised']})
hits=[q.split(':') for q in P('dev_a/pair.tsv').read_text().splitlines()]
print('dev_a probe heavy',sum('H' not in q[3][10:]+q[4][10:] for q in hits),'of',len(hits))
for r in read('eval/main/summary.tsv'):
    if r['panel']=='w0' and r['base']=='v2' and r['scope']=='top1' and r['mode']=='v42_allh':
        print('w0 v2 top',*[r[k] for k in ('n','safe','valid','probe_clashes','d_probe_up')])
