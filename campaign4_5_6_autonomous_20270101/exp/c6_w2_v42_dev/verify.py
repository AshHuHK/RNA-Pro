"""Validate the frozen package, enumerate failures and compare individual trajectories."""
import csv,hashlib,json,zipfile
from pathlib import Path as P
from statistics import median
from math import comb
from collections import Counter
assert __debug__ and not any(P('../..',f).exists() for f in ('PAUSE','STOP'))
def read(name):return list(csv.DictReader(P(name).open(),delimiter='\t'))
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def verify(p,root=None):
    p=P(p)
    for line in p.read_text().splitlines():
        h,k=line.split('  ',1)
        assert sha((P(root) if root else p.parent)/k)==h,k
for p in ('inputs.sha256','candidate_c.sha256','predictions.sha256','distribution.sha256','pkg_hpolish_rna_v020/SHA256SUMS'):verify(p)
pkg=P('pkg_hpolish_rna_v020')
with zipfile.ZipFile(next(P('dist').glob('*.whl'))) as f:
    assert all(f.read(q.relative_to(pkg).as_posix())==q.read_bytes() for q in (pkg/'hpolish_rna').rglob('*') if q.is_file())
with zipfile.ZipFile(next(P('dist').glob('*.zip'))) as f:
    assert all(f.read(str(q))==q.read_bytes() for q in pkg.rglob('*') if q.is_file())
rows=read('eval/main/poses.tsv')
s=read('eval/main/summary.tsv')
assert len(rows)==312 and all(r['report_disagrees']=='0' for r in rows)
print('W0 or RNP pooled each mode',flush=True)
for r in s:
    if r['base']!='pooled':continue
    fields='panel scope mode n accepted unchanged rollback safe valid pb_pass probe_clashes d_probe_up d4_probe_up d4_lost_safe d4_gained_safe'.split()
    fields+=('d_pli d_lrms d_min_pli' if r['panel']=='w0' else 'd_i15 d4_i15 d_min_i15 d_fnat side_max frozen_max new_pp_all20 safe_plus_pp prot_bond_max_change ring_plane_delta').split()
    print(' '.join(k+'='+r[k] for k in fields if r.get(k)))
for p in ('w0','rnp'):
    sel=[r for r in rows if r['mode']=='v42_rnp' and r['panel']==p]
    for r in sel:
        if p=='w0':
            z=next(q for q in rows if all(q[k]==r[k] for k in ('base','target','seed')) and q['mode']=='v42_allh')
            assert r['output_sha']==z['output_sha']
        else:assert r['protein_ok']=='1'
    for m in ['v4_allh','v42_allh','v42_rnp']:
        t=[float(r['seconds']) for r in read('v4time.tsv')+read('v42time.tsv') if r['panel']==p and r['mode']==m]
        assert len(t)==len(sel)
        print('timing',p,m,len(t),median(t))
    print('rises vs raw',p,[(r['base'],r['target'],r['seed'],r['d_probe_clashes']) for r in sel if int(r['d_probe_clashes'])>0])
    print('OH',p, Counter({key:sum(st[key] for r in sel for st in json.loads((P('../..')/r['source']/'receipt.json').read_text()).get('stages',[])) for key in ('oh_changed','oh_rescanned')}))
for b in ('v1def','v2'):
    a=[r for r in rows if r['mode']=='v42_rnp' and r['panel']=='rnp' and r['base']==b]
    changes=[int(r['d4_safe']) for r in a if r['rank']=='1']
    n=sum(abs(x) for x in changes)
    p=min(1,2*sum(comb(n,i) for i in range(min(changes.count(1),changes.count(-1))+1))/2**n)
    print('primary independent targets paired exact sign',b,'discordant',n,'two-sided',p)
    print('worst i15 loss',min((float(r['d_i15']),r['target'],r['seed']) for r in a))
print('All input, artifact and output integrity checks passed')
