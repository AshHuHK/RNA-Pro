"""Complete paired tables after fixing the missing metric list. Preserve all existing records."""
from comparison import metric_grid,gains
from paired_checked import *
def fmt(x):
    if x is None:return ''
    return dumps(x) if isinstance(x,(list,tuple,dict)) else str(x)
check_process()
checked(D,'analysis.sha256');checked(D,'resume.sha256')
b=confirm()
assert sha(D/'b_graded.json') in (D/'b_repeat.log').read_text()
for name,rs in metric_grid(b):
    existing=rows(D/(name+'.tsv'))
    assert len(rs)==len(existing)
    for x,y in zip(rs,existing):
        assert all(fmt(w)==y[k] for k,w in x.items()),name
    print('identical',name,len(rs))
for name,groups in [('groups',PANELS),('targets',{k:[k] for k in IDS}),('families',FAMILIES)]:
    out('paired_'+name,compare(b,VERSIONS,groups))
out('joint_comparison',gains(b))
