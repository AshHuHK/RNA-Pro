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
    assert (E/'v1run1.log').read_text().strip().endswith('COMPLETE v1run1 60')
    assert (E/'v2run1.log').read_text().strip().endswith('COMPLETE v2run1')
    assert len((E/'v1run1.log').read_text().split('DONE '))==61
    assert not any(x.is_symlink() for x in E.rglob('*'))
    assert not (E/'SHA256SUMS').exists()
    checked(D,'methods.sha256')
    assert len(cross())==8 and len(gates('v1'))==4
    assert {p.parent for p in (E/'results').rglob('SHA256SUMS')}=={arm(*j) for j in grid('v1')}
    for p in E.rglob('SHA256SUMS'):files(p.parent)
    assert len([q for q in E.rglob('SHA256SUMS')])==67
    seal(E)
def audit():
    check_process()
    for x in ('methods.sha256','archive_inputs.sha256','analysis.sha256','prereg.sha256'):
        checked(D,x)
    checked(E)
    assert all(len(rows(D/(v+'_execution.tsv')))==len(list(grid(v))) for v in ('v05','v1','v2'))
    for v in ['v05','v1','v2']:
        assert sha(D/(v+'_graded.json')) in (D/(v+'_repeat.log')).read_text()
    required={'endpoints':360,'target_matrix':120,'panels':120,'families':240,'paired_targets':576,'paired_groups':192,
              'negative_chains':48,'negative_groups':16,'off_reference':360,'contacts':3600,'ion_geometry':216,
              'rank_between':336,'rank_within':144,'links':384,'scale_limits':720,'scale_fit':216,'distance_sensitivity':2160,
              'sentinel':8,'v1_gates':4,'v2_gates':4,'release':18,'counterexample_8U5R':6}
    for name,n in required.items():
        got=len(rows(D/(name+'.tsv')))
        assert n==got,(name,n,got)
    assert all((D/p).is_file() for p in ('MATRIX.md','README.md','VERDICT.md'))
    seal(D)
if __name__=='__main__':{'gpu':gpu,'audit':audit}[sys.argv[1]]()
