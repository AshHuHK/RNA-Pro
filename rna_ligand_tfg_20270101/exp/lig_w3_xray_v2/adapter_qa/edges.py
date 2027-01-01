"""Extra negative cases covering multiple ligand copies and layout omissions."""
import qa as t
np=t.np
def data():
    arr,meta,row,atom,kw,xyz,legs=t.sample('NMN')
    ind=np.where(arr['token']==0)[0]
    xyz[ind]+=legs[0][np.argmax(legs[0][:,0])]+np.array([3.7,0,0],dtype=t.F)-xyz[ind[np.argmin(xyz[ind,0])]]
    return arr,meta,row,atom,kw,xyz,legs
def adapter(atom,row,kw,xyz):
    arr,meta=t.ly.layout_xray(kw,atom,row)
    p=t.D/'tmp'/'overlap.npz'
    with p.open('wb') as f:np.savez(f,xyz=xyz[None],**arr)
    meta.update(raw_sha=t.sha(p),atoms=len(xyz))
    return t.compute(p,meta,row,'v31')
def malformed():
    for field,value,expected in [('atom_name','ZX',KeyError),('element','BR',AssertionError)]:
        arr,meta,row,atom,kw,xyz,legs=data()
        getattr(atom,field)[-1]=value
        try:adapter(atom,row,kw,xyz)
        except expected:print('altered',field,'rejected downstream',expected.__name__)
        else:raise AssertionError('accepted invalid '+field)
def overlap():
    arr,meta,row,atom,kw,xyz,legs=data()
    xyz[arr['chain_id']=='F']-=np.array([0,0,21.7],dtype=t.F)
    q,states,info=adapter(atom,row,kw,xyz)
    raw=info['raw'];c=raw['chem']
    assert all(r['pb_complete'] and r['pb_pass'] and r['pb_n']==22 for r in c['copies'])
    assert c['pb_pass'] and not raw['safe'] and raw['ll20']>=22 and info['rollback']
    print('inter-ligand 0.3 A offset, both standalone PB pass, geometry ll20',raw['ll20'],'safe',raw['safe'],'rollback',info['rollback'])
    print('raw PB calls',len(c['copies']),'fixed PB calls',len(info['fixed_budget']['chem']['copies']))
if __name__=='__main__':
    malformed();overlap()
