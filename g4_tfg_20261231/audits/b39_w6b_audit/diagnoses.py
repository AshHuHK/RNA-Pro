"""Post-lock, descriptive checks. These do not select targets or determine the Oracle verdict."""
from tables import *
from scale39 import coordinates,limit
def continuity(b):
    for k,s,e in product(IDS,SEEDS,ents(0)):
        z,y=[b[V,k,s,e,t] for t in STAGES]
        assert z['tape']==y['tape']
        r=dict(id=k,family=z['family'],seed=s,entity=e)
        for tag,a in zip(('raw','tail'),(z,y)):
            g=limit(a)
            for key in ['safe7_full','valid','path_ok','safe_valid_full','safe_path_full','hits','rms_core_AA','rms_C1','lddt30','clashscore','full_lt20']:
                r[tag+'_'+key]=a[key]
            r[tag+'_contact']=g['contact'];r[tag+'_longest_A']=g['longest_A']
        r.update(geometry_added=y['path_ok'] and not z['path_ok'],geometry_lost=z['path_ok'] and not y['path_ok'],
                 restored_safety=y['safe_path_full'] and z['path_ok'] and not z['safe7_full'],
                 lost_safety=z['safe_path_full'] and y['path_ok'] and not y['safe7_full'])
        yield r
def shape(b):
    for k,t in product(NEG,STAGES):
        with np.load(B18/'references'/(k+'.npz')) as z:y=frozen.atoms(z)
        keys=sorted(key for key in y if key[1]=="C1'")
        assert len(keys)==refs[k]['n_c1']
        for e in ('RNA','K2'):
            r=b[V,k,Y,e,t]
            q=next(v for v in r['chains'] if v['id']==k)
            x,_=coordinates(r)
            assert abs(q['rms_C1']-frozen.rms(x,y,keys))<1.e-8
            row=dict(id=k,panel=refs[k]['panel'],entity=e,stage=t,n=len(keys),rms_C1=q['rms_C1'],
                     cww_f1=q['cww_f1'],lddt30=q['lddt30'],safe7_full=r['safe7_full'])
            for lab,obj in [('ref',y),('pred',x)]:
                xyz=frozen.points(obj,keys);xyz-=xyz.mean(0)
                row[lab+'_rg']=float(np.sqrt(np.mean(np.sum(xyz**2,axis=1))))
                row[lab+'_span']=float(np.linalg.norm(xyz[-1]-xyz[0]))
            left=keys[:len(keys)//2];right=keys[len(keys)//2:]
            for lab,sub in [('left',left),('right',right)]:
                row[lab+'_independent_fit']=float(frozen.rms(x,y,sub))
            i,j=np.meshgrid(np.arange(len(left)),np.arange(len(left),len(keys)),indexing='ij')
            def pairs(obj):
                a=frozen.points(obj,keys);return np.linalg.norm(a[i]-a[j],axis=-1)
            d=pairs(x)-pairs(y)
            row.update(cross_half_median_abs_error=float(np.median(abs(d))),cross_half_rms_error=float(np.sqrt(np.mean(d*d))))
            yield row
if __name__=='__main__':
    check_process();b=read_result(['a','b']);q=list(continuity(b))
    for e in ents(0):
        rs=[r for r in q if r['entity']==e]
        print(e,*[sum(r[k] for r in rs) for k in ['raw_path_ok','tail_path_ok','geometry_added','geometry_lost','restored_safety','lost_safety']])
    out('tail_changes',q)
    z=list(shape(b))
    for r in z:
        if r['id']=='8K30_A' and r['stage']=='polished':print(r)
    out('control_shape',z)
