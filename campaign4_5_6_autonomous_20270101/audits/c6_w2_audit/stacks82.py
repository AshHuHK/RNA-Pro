from legacy82 import *
def primary():
    records=[];paths=[];inv0=load(R/'inventory.json')
    for r in inv0:
        if r['panel']!='G4':continue
        k=r['slug'];target=r['target'];pri=json.loads(old.G[target]['rings0'])
        for mode in ['raw','oldV2','v4_allh','v42_allh']:
            z,n=old.together(T/r['path'],'polished' if mode=='oldV2' else 'raw')
            if mode.startswith('v4'):z['xyz']=old.metadata((dst(k,mode)/'final.cif').read_bytes())[1][None]
            x={(int(i),str(a)):v.astype(float) for i,a,v in zip(z['token'][:n],z['atom_name'][:n],z['xyz'][0,:n])}
            s=old.geom.rings(x,pri)
            v=load(L/'metrics'/k/(mode+'.json')) if mode!='oldV2' else past[k,mode]
            assert (s['path_ok'],s['valid'])==(v['path_ok'],v['valid'])
            info=dict(slug=k,target=target,seed=r['seed'],mode=mode,valid=s['valid'],layers=len(pri),hits=s['hits'],path=s['path_ok'],safe=v['safe'],safe_path=v['safe_path'],probe=v['probe_clashes'])
            centers=[];axes=[]
            for q in pri:
                pts=np.array([x[i,u] for i in q for u in 'N9 C8 N7 C5 C6 O6 N1 C2 N3 C4'.split()])
                axes.append(np.linalg.eigh(np.cov(pts.T))[1][:,0]);centers.append(np.mean([x[i,'O6'] for i in q],axis=0))
            xy=np.array([v for (i,a),v in x.items() if a=="C1'"])
            rg=float(np.linalg.norm(xy-xy.mean(0))/np.sqrt(len(xy)))
            far=min([np.linalg.norm(c-e) for j,c in enumerate(centers) for e in centers[j+2:]],default=1e9)
            passing=True
            for j,st in enumerate(s['stacks']):
                w=centers[j+1]-centers[j];u=np.array(axes[j:j+2]);h=np.abs(u@w)
                d=np.sqrt(np.maximum(0,np.dot(w,w)-h*h))
                angle=np.rad2deg(np.arccos(min(1.,abs(np.dot(*u)))))
                err=max(np.max(np.abs(h-st['heights'])),np.max(np.abs(d-st['offset'])),abs(angle-st['tilt']))
                assert err<1.e-8
                failed=[f for f,o in [('low',min(h)<2.7),('high',max(h)>4.1),('off',max(d)>2.5),('tilt',angle>30)] if o]
                assert (not failed)==st['ok'];passing=passing and not failed
                records.append(dict(**info,layer=j+1,h1=h[0],h2=h[1],lateral_1=d[0],lateral_2=d[1],tilt=angle,failed=failed,err=err))
            assert s['path_ok']==(passing and s['valid']==len(pri) and far>=5.)
            paths.append(dict(**info,max_plane=max(s['plane']),far=far if far<1e8 else None,rg_c1=rg,reverse=v['Jrev_path'],swap=v['Jswap_path']))
    assert len(paths)==144
    for mode in ['raw','oldV2','v4_allh','v42_allh']:
        g=[r for r in paths if r['mode']==mode]
        print(mode,[sum(r[v] for r in g) for v in ['safe','path','safe_path','valid','hits','reverse','swap']],statistics.mean(r['rg_c1'] for r in g))
    for v in records:
        if v['slug'] in ('p0128','p0132'):print(v['slug'],v['mode'],v['layer'],v['h1'],v['h2'],v['failed'],v['lateral_1'],v['lateral_2'],v['tilt'])
    tab(D/'stacks.tsv',records);tab(D/'paths.tsv',paths)
if __name__=='__main__':primary()
