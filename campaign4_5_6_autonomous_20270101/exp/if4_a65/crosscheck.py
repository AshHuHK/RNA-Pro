"""Post-hoc only, no aligned coordinate written out. Frozen pocket-frame estimates."""
from contacts import *
def test():
    assert not (ROOT/'SHA256SUMS').exists()
    mat=pts([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    assert np.linalg.det(mat)==1.
    def rotate(x):return x@mat+np.array([.125,-.25,1.5],F)
    def verify(key,seq,z):
        x,u=z
        ax,bx,counts=measure(key,seq,x,u)
        ay,by,rc=measure(key,seq,{n:rotate(y) for n,y in x.items()},rotate(u))
        assert ax.keys()==ay.keys() and bx.keys()==by.keys() and counts==rc
        for name in ax:
            assert ax[name]['tag']==ay[name]['tag']
        return counts
    results=[];n=0
    for k,r,key,seq,ref,pr in data():
        b=verify(key,seq,pr);n+=1
        if r['rank']=='1':verify(key,seq,ref);n+=1
        (x,u),(y,v)=pr,ref
        ca=[i for i in x if i[1]=="C1'"]
        cx,cy=[pts([t[i] for i in ca]) for t in (x,y)]
        m=ds(cy,v).min(1)<=10
        f=align(cx[m],cy[m])
        fx=f(pts(list(x.values())));fu=f(u)
        assert abs(rms(fu,v)-float(r['lrms']))<1.e-4
        row=dict(target=k,rank=r['rank'],seed=r['seed'],n_common=len(x))
        for tag,dist in [('ref',ds(pts(list(y.values())),v)),('pred',ds(pts(list(x.values())),u)),('cross',ds(fx,v))]:
            row.update({tag+'_min':float(dist.min()),tag+'_15':int((dist<1.5).sum()),
                    tag+'_20':int((dist<2).sum()),tag+'_lig_atoms20':int((dist.min(0)<2).sum())})
        # Lower bound over translations of norm <=0.22, any graph symmetry, pocket transform held fixed.
        raw=norm(fu.mean(0)-v.mean(0))
        centered=F(rms(fu-fu.mean(0),v-v.mean(0)))
        bound=np.sqrt(np.square(centered)+np.square(np.maximum(F(0),raw-F(.22))))
        assert bound.dtype==F and bound<=float(r['lrms'])+1.e-4
        row.update(fixed_frame_translation_floor_022=bound)
        results.append(row)
    save('crosscheck.tsv',results)
    print('PASS rigid invariance counts, contact sets and donor direction',n)
    print('PASS same-frame prediction, translation floor and crystal/predicted RNA cross-check',len(results))
    assert len(results)==24 and n==32
    for row in results:
        if row['rank']=='1':
            print(row['target'],'ref, pred, projected pair counts below 2.0',*[row[k+'_20'] for k in ('ref','pred','cross')],'projected min',row['cross_min'],'floor',row['fixed_frame_translation_floor_022'])
if __name__=='__main__':test()
