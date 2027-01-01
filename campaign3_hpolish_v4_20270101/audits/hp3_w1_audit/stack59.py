"""Independent stack-height cross-check of the primary endpoint flip. Never alter the cut."""
from score59 import *
def measure_stack():
    r,=[r for r in load(D/'inventory.json') if r['slug']=='p0132']
    assert r['target']=='8U5J_A' and r['seed']==20261242 and r['arm']=='K2'
    p=T/r['path'];pri=json.loads(G[r['target']]['rings0'])
    assert len(pri)==2
    out=[]
    for mode in ('raw','oldV2','v31','v4_allh'):
        z,n=together(p,'polished' if mode=='oldV2' else 'raw')
        if mode in ('v31','v4_allh'):z['xyz']=parse((D/'pred'/mode/(r['slug']+'.cif')).read_bytes())[1][None]
        x={(int(i),str(a)):v.astype(float) for i,a,v in zip(z['token'][:n],z['atom_name'][:n],z['xyz'][0,:n])}
        q=geom.rings(x,pri);st,=q['stacks'];m=load(D/'metrics'/r['slug']/(mode+'.json'))
        assert q['path_ok']==m['path_ok'] and q['hits']==8 and q['valid']==2
        a=[];b=[]
        for ring in pri:
            coords=np.array([x[i,t] for i in ring for t in 'N9 C8 N7 C5 C6 O6 N1 C2 N3 C4'.split()])
            a.append(np.mean([x[i,'O6'] for i in ring],axis=0))
            b.append(np.linalg.eigh(np.cov(coords.T))[1][:,0])
        heights=np.abs(np.array(b)@(a[1]-a[0]))
        assert np.max(np.abs(heights-st['heights']))<1.e-10
        assert min(heights)>=2.7 if mode!='v4_allh' else min(heights)<2.7
        assert max(heights)<4.1 and max(st['offset'])<2.5 and st['tilt']<30.
        out.append(dict(mode=mode,ss1=st['heights'][0],ss2=st['heights'][1],eig1=heights[0],eig2=heights[1],
                        min_margin=min(heights)-2.7,tilt=st['tilt'],max_offset=max(st['offset']),
                        **{k:m[k] for k in ('safe','safe_path','hits','valid','full15','full20','probe_clashes','core_c1','outside_narrow')}))
    table(D/'stack59.tsv',out)
if __name__=='__main__':measure_stack()
