"""Recompute each reported endpoint from coordinates, with integrity checks at both ends."""
from report import *
import time
def cross_gpu(a,b):
    h0=checked(a);h1=checked(b)
    m0,m1=[load(p/'meta.json') for p in (a,b)]
    for m in [m0,m1]:
        assert m['name']=='7Q48' and m['seed']==20261231 and m['arm']==A2 and m['budget']==.14
        assert m['vjps']==34 and min(m['max_force_grad_dx'])>0
        for t in ('elapsed_s','features_s','trunk_s'):m.pop(t)
    assert m0==m1
    delta={}
    for st in STAGES:
        name=st+'.npz'
        eqnp(a/name,b/name,True)
        with np.load(a/name) as aa,np.load(b/name) as bb:
            x,y=aa['xyz'],bb['xyz']
            delta[st]=dict(sha256=h0[name],shape=list(x.shape),diff_count=int(np.count_nonzero(x!=y)),max_abs_diff=float(np.max(abs(x-y))))
            assert delta[st]['max_abs_diff']==0.
        assert h0[st+'_conf.json']==h1[st+'_conf.json']
    assert h0['tail.json']==h1['tail.json']
    aa,bb=[load(p/'forces.json') for p in (a,b)]
    for q in aa+bb:q.pop('force_s',None)
    assert len(aa)==len(bb)==34 and aa==bb
    assert sha(a.parent/'input.json')==sha(b.parent/'input.json')
    return dict(id=m0['name'],seed=m0['seed'],arm=A2,budget=.14,tape=m0['tape_sha'],force_steps=34,
                tail_steps=43,meta_without_time=True,confidence_exact=True,max_force_grad_dx=m0['max_force_grad_dx'],**delta)
def cross():
    path='7Q48/20261231/Arm2_G4Dir_b14'
    a,b=AD/'results'/path,BD/'sentinel'/path
    return cross_gpu(a,b)
def validate_groups(g):
    previous={(x['id'],x['seed']):x for x in load(B6/'native.json')}
    fields='pred_sha rms_C1 rms_core_AA hits valid n_ring ext_valid ext_n_ring clashscore lt15 lt20 cww_pred cww_f1'.split()
    pilot=[r for r in g if r['phase']=='pilot']
    assert len(pilot)==110
    for r in g:
        if r['stage']=='raw' and r['arm'] in ('Native',REPAIR,'RNA'):
            old=previous[r['id'],r['seed']]
            assert all(r[k]==old[k] for k in fields),r['source']
    for k in G6:
        assert len({r['tape'] for r in pilot if r['id']==k})==1
    assert all(sum(r['n_ring'] for r in pilot if r['id'] in PILOT and r['arm']==arm and
               r['stage']=='polished' and r['budget']==b)==11 for b in (.14,.25) for arm in (A1,A2,J1,J2))
    assert len({r['pred_sha'] for r in g if r['arm']=='Native'})==6
    assert len({r['tape'] for r in g if r['arm']=='K2'})==9
def provenance(grid):
    roots=[AD,IM,BD]
    manifests={}
    for x in roots:
        h=checked(x)
        manifests[x.name]=dict(n=len(h),sha=sha(x/'SHA256SUMS'))
    recorded=[]
    for ph,k,s,arm,b,f in grid:
        h=checked(f)
        recorded.append(dict(phase=ph,id=k,seed=s,arm=arm,budget=b,folder=str(f.relative_to(T)),
                             sha=sha(f/'SHA256SUMS'),n=len(h),sha_native=sha(p0(k,s)/'native.npz'),
                             sha_tape=sha(p0(k,s)/'tape.npz'),sha_input=sha(f/('input.json' if ph=='ion' else '../input.json')) if arm!='Native' else None))
    return manifests,recorded
def main():
    if (B9/'SHA256SUMS').exists():raise SystemExit('Already archived')
    start=time.monotonic()
    locks()
    gate(AD/'run1');gate(BD/'run1')
    x=cross()
    print('cross-GPU',x)
    g=list(jobs())
    assert len(g)==85 and len({str(r[-1]) for r in g})==85
    before=provenance(g)
    data=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rs in pool.map(score_job,g):
            data.extend(rs)
            v=rs[-1]
            print(len(data),v['id'],v['seed'],v['arm'],v['budget'],v['hits'],v['valid'],v['safe7'],v['outliers'])
    assert len(data)==164
    validate_groups(data)
    locks()
    assert before==provenance(g)
    dump('replication',x);dump('manifest_check',before[0]);out('sources',before[1])
    results=summaries(data)
    print(results)
    print('PASS',len(data),'endpoints, time',time.monotonic()-start)
if __name__=='__main__':main()
