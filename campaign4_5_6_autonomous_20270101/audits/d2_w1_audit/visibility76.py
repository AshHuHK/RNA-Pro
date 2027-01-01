"""Post hoc Python-level access audit of A75's training input construction. Only read-only functions."""
from frames76 import *
sys.path.append(str(A))
locks(A/'fit.lock','c14070fe03019877fd84d16511546641c28ae85cc08c188372bccb923a16b12c')
import fit75 as fit
assert Path(fit.__file__).parent==A
def probe():
    accesses=Counter();record=True
    def hook(event,args):
        if event!='open' or not record or not isinstance(args[0],(bytes,str)):return
        p=Path(os.fsdecode(args[0]))
        if p.is_relative_to(T) or p.is_relative_to(RAW):
            if p.suffix in ('.py','.pyc'):return
            assert not (args[-1]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            accesses[str(p.relative_to(T) if p.is_relative_to(T) else p.relative_to(RAW))]+=1
    sys.addaudithook(hook)
    inputs=fit.loadcases()
    record=False
    keys={r['name'] for r in inputs}
    assert len(inputs)==27 and keys=={k for k,r in groups.items() if r['split']=='train'}
    assert {Path(h).stem for h in accesses if h.endswith('.cif')}=={groups[k]['key'] for k in keys}
    assert {Path(h).name for h in accesses if h.endswith('.npz')}=={k+'_ref.npz' for k in keys}
    devmeta='exp/d2_a72_audit/internal_dev.tsv' in accesses
    # Counterfactual: repeat construction with all Dev and W0 records removed after the roster is validated.
    ix=fit.inputs75
    roster,meta=ix._catalog()
    fullset=set(ix._graphs())
    ix._graphs.cache_clear()
    ix._catalog=lambda:({k:r for k,r in roster.items() if k in keys},{k:r for k,r in meta.items() if k in keys})
    sub=fit.loadcases()
    only=set(ix._graphs());assert only<=fullset
    def signature(r):
        c=r['ctx'];result={k:digest(v) for k,v in vars(c).items() if t.is_tensor(v)}
        return (digest(r['x']),dump(r['sel']),r['block'],r['seq'],result)
    assert all(signature(x)==signature(y) for x,y in zip(inputs,sub,strict=True))
    return dict(level='read_only_training_input_replay',n_records=len(inputs),python_open=accesses,dev_summary_seen=devmeta,dev_only_ccd=sorted(fullset-only),changed_after_train_only_filter=0)
if __name__=='__main__':
    r=probe();print(r['dev_summary_seen'],len(r['dev_only_ccd']),r['changed_after_train_only_filter'])
    put(D/'visibility.json',r)
