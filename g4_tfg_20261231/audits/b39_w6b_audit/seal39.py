"""Finalize the two new directories in order. Never modify existing manifests."""
from execution import *
def seal(p):
    assert not (p/'SHA256SUMS').exists()
    files0=sorted(x for x in p.rglob('*') if x.is_file())
    assert not any(x.is_symlink() or x.is_relative_to(p/'runtime') for x in files0)
    data={str(x.relative_to(p)):sha(x) for x in files0}
    with (p/'SHA256SUMS').open('x') as f:
        for name,h in data.items():print(h,name,sep='  ',file=f)
    assert checked(p)==data
    print('SEALED',p.name,len(data),sha(p/'SHA256SUMS'))
def gpu():
    check_process()
    assert (E/'v1run1.log').read_text().strip().endswith('COMPLETE v1run1 38')
    assert (E/'oracleRun1.log').read_text().strip().endswith('COMPLETE oracleRun1 18')
    assert len((E/'v1run1.log').read_text().split('DONE '))==39 and len((E/'oracleRun1.log').read_text().split('DONE '))==19
    checked(E,'oracle.sha256');checked(D,'oracle_pre.sha256')
    assert {p.parent for p in (E/'results').rglob('SHA256SUMS')}=={arm(*j) for j in grid('b')+grid('sentinel')}
    assert {p.parent for p in (E/'oracle').rglob('SHA256SUMS')}=={arm(*j) for j in grid('oracle')}
    assert len(list(E.rglob('SHA256SUMS')))==59
    for p in E.rglob('SHA256SUMS'):files(p.parent)
    assert len(list(cross()))==16
    seal(E)
def verify_counts():
    totals=dict(release=31,independent_draws=108,sentinels=16,gates=4,a_execution=98,b_execution=38,oracle_execution=18,
                endpoints=216,panels=96,equal_family=24,rates_by_family=192,rates_by_target=288,paired_macro=960,
                paired_groups=48,paired_targets=144,paired_families=96,joint_comparison=72,contacts=2160,off_reference=216,
                scale_limits=432,scale_fit=144,distance_sensitivity=1296,negative_chains=76,negative_groups=16,negative_delta=38,
                links=304,oracle_arms=48,oracle_trace=18,oracle_decisions=4,oracle_scaling=72,stereo_review=304,ion_geometry=144)
    for f,n in totals.items():
        got=len(rows(D/(f+'.tsv')))
        assert got==n,(f,got,n)
    for scope,n in [('a',196),('b',72),('oracle',36)]:
        p=D/(scope+'_graded.json')
        assert sha(p) in (D/(scope+'_repeat.log')).read_text()
        assert len(load(p))==len(rows(D/(scope+'_sugar_precision.tsv')))==n
    assert {(r['id'],int(r['seed']),r['version'],r['stage'],r['view']) for r in rows(D/'oracle_scaling.tsv')}==set(product(TWO,SEEDS,ORA,STAGES,('main','extended')))
    return totals
def audit():
    check_process()
    for f in ['analysis.sha256','methods.sha256','prereg.sha256','oracle_pre.sha256','resume.sha256','parents.sha256']:
        checked(D,f)
    checked(E)
    assert sha(A/'SHA256SUMS')=='7939a3b661d58a42f942382cb64829b5c0e251ea33f68329e4c68767b23dabef'
    verify_counts()
    import re
    for f in [*D.glob('*.md'),E/'README.md']:
        assert not [q for q in re.findall(r'\]\(([^)]+)\)',f.read_text()) if not (f.parent/q).is_file()],f
    assert all((D/f).is_file() for f in ['README.md','CONFIRM.md','VERDICT.md','PLAN.md'])
    seal(D)
if __name__=='__main__':{'gpu':gpu,'audit':audit}[sys.argv[1]]()
