from evaluate import *
from census import save
A=HERE.parents[1]/'work/a02_preflight/trial1'
B=HERE/'replica1'
result={}
for f in ['input.json','tape.npz','native.npz','zero.npz']:
    assert sha(A/f)==sha(B/f),f
    result[f]=sha(B/f)
    if f.endswith('.npz'):
        u,v=np.load(A/f),np.load(B/f)
        assert u.files==v.files
        for k in u.files:
            assert u[k].shape==v[k].shape and u[k].dtype==v[k].dtype and u[k].tobytes()==v[k].tobytes()
            if u[k].dtype.kind=='f':assert np.isfinite(u[k]).all() and u[k].dtype==np.float32
assert result['native.npz']==result['zero.npz']
for r in (A,B):
    m=load(r/'metrics.json')
    assert m['exact_steps']==m['vjps']==m['steps']==200 and m['exact_final'] and m['max_diff']==m['max_step_input_diff']==0
    assert m['verified_after']==m['verified_before']==4092 and m['max_force_grad_dx']==[0,0,0]
    assert m['model']=='protenix_base_default_v0.5.0' and m['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
s=score('7Q48',B/'native.npz')
assert s==score('7Q48',A/'native.npz')
assert (s[0]['lt15'],s[0]['lt20'],s[0]['break_gt2'],s[0]['hits'])==(8,20,0,0)
save('sample.json',s)
save('replication.json',dict(equal=True,steps=200,file_hash=result,verified=m['verified_after']))
print('PASS',result)
