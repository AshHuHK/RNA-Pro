"""Post-lock diagnostic for sequence map support. No coordinates, scores or labels fed back to inference."""
from lig import *
def diagnose(base):
    poses=load(X/(base+'_scores.json'))
    rows=[]
    for m in load(X/'rfm_map_check.json'):
        k=m['id'];key=L.Q[k]['ccd']
        p=W/'blind_preds_w0/extension'/m['filename'];assert sha(p)==m['sha'] and m['bit_equal']
        with np.load(p,allow_pickle=False) as v:
            pred=v['lw18'];th=v['thresholds']
            mask=(pred>=th)&np.triu(np.ones(pred.shape[:2],bool),1)[...,None]
            labels={(int(i)+1,int(j)+1,str(v['classes'][a])) for i,j,a in zip(*np.nonzero(mask))}
        y,u=L.reference(k)
        assert L.stereo(key,L.ligand(key,u))==([],[]),k
        use=L.resolved(k,y)
        def allowed_edges(edges):return {(i,j,c) for i,j,c in edges if i in use and j in use}
        ref=allowed_edges(load(X/'lw'/(k+'.json'))['joint']);signed=allowed_edges(labels)
        score=L.lw_metrics(ref,signed,use,'map_')
        for r in poses:
            if r['target']!=k or r['state']!='raw':continue
            obs=allowed_edges(load(X/'lw'/(r['pose_sha']+'.json'))['joint'])
            detail=load(O/(r['pose_sha']+'.json'))['chem']
            extra={}
            for label in ['cww','nc17']:
                sel=lambda edges:{(i,j,c) for i,j,c in edges if (c=='cWW')==(label=='cww')}
                assert len(sel(ref))==r[label+'_true'] and len(sel(obs&ref))==r[label+'_tp']
                extra.update({label+'_'+n:len(sel(e)) for n,e in [('map_hit_missing',(ref-obs)&signed),
                        ('map_new_wrong',signed-(ref|obs)),('map_missed_native',(ref&obs)-signed),('unsupported',(ref-obs)-signed)]})
            rows.append(dict(base=base,target=k,seed=r['seed'],rank=r['rank'],ref_stereo_ok=True,ligand_inversions=detail['lig_stereo'],
                        map_total=len(labels),map_unresolved=len(labels-signed),map_nc_total=sum(c!='cWW' for i,j,c in labels),
                        cww_f1=r['cww_f1'],nc17_f1=r['nc17_f1'],**score,**extra))
    assert len(rows)==12
    return rows
if __name__=='__main__':
    z=diagnose('v1def')+diagnose('v2')
    table(X/'headroom.tsv',z)
    for r in z:
        if r['rank']==1:print(dump(r))
