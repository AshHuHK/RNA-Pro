"""Read only the sealed TSVs. Emit a deterministic independent report check on stdout."""
import csv, hashlib, json, statistics
from itertools import product
from pathlib import Path
from collections import Counter
A = Path(__file__).resolve().parents[1]
d3,d12,d15,d18 = (A/name for name in ('b03_panel_audit','b12_w1b_audit','b15_w1c_audit','b18_w2_w3_audit'))
used={}
def rows(folder,name):
    p=folder/(name+'.tsv')
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    assert {h+'  '+p.name,h+'  ./'+p.name} & set((folder/'SHA256SUMS').read_text().splitlines()),p
    used[str(p.relative_to(A))]=h
    with p.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))
def avg(x):return statistics.mean(x)
def two_sided(x):
    # Descriptive sensitivity only. Fixed pairs and all sign choices, including zero differences.
    return avg(abs(sum(a*b for a,b in zip(s,x)))>=abs(sum(x))-1e-11
               for s in product((-1,1),repeat=len(x)))
def yes(r,k):
    assert r[k] in ('True','False')
    return int(r[k]=='True')
def perarm(rs):
    return [avg(float(r['rms_core_AA']) for r in rs),sum(int(r['safe_valid_full']) for r in rs),
            sum(yes(r,'safe_path_full') for r in rs)]
panel=rows(d3,'Post21')
assert len(panel)==12 and all('2021-09-30'<r['ordinal1']<='2025-06-30' for r in panel)
print('Post21 methods:',dict(Counter(r['method'] for r in panel)))
print('Post21 partial C1:',[(r['id'],r['c1'],r['length']) for r in panel if r['c1']!=r['length']])
x12=rows(d12,'all')
ions=rows(d12,'ion_summary')
arms={'RNA':'RepairOnlyV2','K2':'NoForceV2','LI2':'NoForceV2'}
for stage in ('raw','polished'):
    g={}
    for e,arm in arms.items():
        x=sorted((r for r in x12 if r['id']=='7SXP' and r['stage']==stage and
                  r['entity']==e and r['arm']==arm),key=lambda r:r['seed'])
        assert [int(r['seed']) for r in x]==[20261231,20261232,20261233]
        z,=[r for r in ions if r['stage']==stage and r['id']=='7SXP' and r['entity']==e and r['arm']==arm]
        q=perarm(x)
        assert abs(q[0]-float(z['rms_core_AA']))<5.1e-7
        assert q[1:]==[int(z['safe_valid_full']),int(z['safe_path_full'])]
        print('7SXP',stage,e,'rms / safe rings / safe paths',q,'rings by seed',[int(r['safe_valid_full']) for r in x])
        g[e]=x
    for i in range(3):
        assert all(len(g[e][i][k])==64 for e in arms for k in ['ref_tape','tape'])
        assert len({g[e][i]['ref_tape'] for e in arms})==1
        assert g['K2'][i]['tape']==g['LI2'][i]['tape']
    if stage=='polished':
        for k in ('rms_core_AA','safe_valid_full','safe_path_full'):
            def value(r):return yes(r,k) if k=='safe_path_full' else float(r[k])
            diffs=[value(l)-value(r) for l,r in zip(g['LI2'],g['K2'])]
            print('7SXP polished LI2 minus K2',k,diffs,'posthoc exact two-sided',two_sided(diffs))
survey=[r for r in rows(d12,'survey') if r['stage']=='polished']
assert {r['id'] for r in panel}=={r['id'] for r in survey} and len(survey)==12
for e in ('RNA','LI2'):
    f=sorted({r['family'] for r in survey})
    diffs=[float(r[e+'_rms_core_AA'])-float(r['K2_rms_core_AA']) for r in survey]
    fam=[avg(a for a,r in zip(diffs,survey) if r['family']==k) for k in f]
    print('Post21',e,'minus K2 RMSD. Target, family (n, mean, better, posthoc two-sided)',
          [(len(d),avg(d),sum(a>0 for a in d),two_sided(d)) for d in (diffs,fam)])
    print('K2 extra paths versus',e,[r['id'] for r in survey if yes(r,'K2_safe_path_full')>yes(r,e+'_safe_path_full')])
x15=rows(d15,'endpoints')
controls=rows(d15,'controls')
for arm in ('CoordHog','CoordTwoStage'):
    x=[r for r in controls if r['arm']==arm and r['stage']=='polished' and r['metric']=='safe_valid_full']
    assert len(x)==5 and all(r['control']!='K2_ExplicitCoord' for r in x)
    print('7Q48',arm,[(r['control'],r['p_greater'],r['p_two']) for r in x])
for e,arm in [('RNA','TwoStage'),('K2','ExplicitCoord'),('K2','CoordTwoStage')]:
    xs=sorted((r for r in x15 if r['target_group']=='new5' and r['stage']=='polished' and r['id']=='7Q48'
               and r['arm']==arm and r['entity']==e),key=lambda r:r['seed'])
    assert [int(r['seed']) for r in xs]==list(range(20261234,20261239))
    print('7Q48',e,arm,[(r['seed'],int(r['safe_valid_full'])) for r in xs],perarm(xs))
x18=rows(d18,'endpoints')
neg=rows(d18,'negative_deltas')
split={r['id']:r['panel'] for r in neg}
waves={'1B':x12,'1C':[r for r in x15 if r['queue']!='baseline'],
       '2A':[r for r in x18 if r['phase']=='oof' and r['variant'] not in ('K2','RNA')],
       '2B':[r for r in x18 if r['phase']=='family']}
for sub in ('Post21','Pre21'):
    waves['3 '+sub]=[r for r in x18 if r['phase']=='negative' and split[r['id']]==sub]
    s=[r for r in neg if r['panel']==sub and r['stage']=='polished' and r['representative']=='True']
    print('W3',sub,'per-sequence C1 (observed)',[avg(float(r['rms_C1_'+e]) for r in s) for e in ('RNA','K2')])
print('W2B 8Q4O K2 NoForce polished RMSD',perarm([r for r in waves['2B'] if r['id']=='8Q4O'
    and r['stage']=='polished' and r['variant']=='K2'])[0])
for stage in ('raw','polished'):
    tested=set()
    for w,rs in waves.items():
        q=[r for r in rs if r['stage']==stage]
        for r in q:
            assert len(r['pred_sha'])==64 and r['pred_sha'] not in tested
            tested.add(r['pred_sha'])
        print('Seven gates',w,stage,len(q),sum(yes(r,'safe7_full') for r in q),
              'clashes, breaks',*[sum(int(r[k]) for r in q) for k in ('full_lt15','full_lt20','break_gt2')])
    assert len(tested)==397
oo=rows(d18,'w2a_groups')
print('R0 Jrev polished RMSD all12',next(r['rms_core_AA'] for r in oo if r['stage']=='polished' and r['panel']=='all12' and r['rule']=='R0_Slot1_Jrev'))
print('Files checked against existing per-directory SHA256SUMS:',json.dumps(used,sort_keys=True,indent=2))
