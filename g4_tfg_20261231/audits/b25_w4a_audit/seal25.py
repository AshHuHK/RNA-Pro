"""Immutable archive creation. The checks in this program are read-only until manifest creation."""
from shared import *
def check_archive():
    checked(D,'endpoint_method.sha256');checked(D,'dynamics_method.sha256');checked(D,'reports_method.sha256')
    assert len(load(D/'main_endpoints.json'))==132 and len(load(D/'controls_endpoints.json'))==58
    for name,n in [('groups',290),('membership_groups',20),('decisions',6),('members',25),('promotion',8),
                   ('unmasked_scan',190),('endpoints',190),('prefix',32),('cross_safety',100),
                   ('dynamic_endpoints',158),('dynamic_targets',158),('step_checks',5214),
                   ('historical_oracle',8),('historical_8G_steps',66)]:
        assert len(tab(D/(name+'.tsv')))==n,name
    assert 'exact repeat 190 endpoints' in (D/'repeat.log').read_text()
    assert all((D/name).is_file() for name in ('README.md','VERDICT.md','execution.json','cross.json'))
def seal(dest):
    assert dest in (D,E) and not (dest/'SHA256SUMS').exists()
    files=sorted(p for p in dest.rglob('*') if p.is_file() and
                 not set(p.relative_to(dest).parts)&{'__pycache__','runtime'})
    assert not any(p.is_symlink() for p in files)
    now={str(p.relative_to(dest)):sha(p) for p in files}
    with (dest/'SHA256SUMS').open('x') as fp:
        for rel,digest in now.items():print(digest,rel,sep='  ',file=fp)
    assert checked(dest)==now
    print(dest.name,len(now),sha(dest/'SHA256SUMS'))
def main(what):
    locks(what!='exp')
    if what=='exp':
        assert (E/'gpu1.log').read_text().strip().splitlines()[-1].startswith('COMPLETE 31 runs')
        for p in (E/'gpu1',E/'gpu1/gate'):checked(p)
        assert len(list((E/'results').rglob('SHA256SUMS')))==31
        for j in grid():read_job(j)
        seal(E)
    elif what=='audit':
        check_archive();seal(D)
    elif what=='verify':
        check_archive();checked(D)
    else:raise ValueError(what)
if __name__=='__main__':main(sys.argv[1])
