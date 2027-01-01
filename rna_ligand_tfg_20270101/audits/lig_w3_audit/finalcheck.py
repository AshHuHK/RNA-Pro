"""Reconcile A's inventories with independent evidence and perform receptor-fit sensitivity."""
from frame import *
from scipy.spatial.transform import Rotation
def archives():
    files={}
    for d,root in [(P,'6461bba789e1c90776dd693acb7abeab281de80b7bbfed8f88f099f9c0e7f6e1'),
                   (B,'c20788f955d5fffea9440e8115c1c63d410468ba0947df094009d96988b47e4d'),
                   (EAR,'d66560d60e5a0427569a8aa0162bc287d7207d820eab15ab68765a910aa5595c')]:
        assert verify(d)==root
        files[d.name]=dict(sha=root,entries=len((d/'SHA256SUMS').read_text().splitlines()))
        assert sha(d/'hpolish_v3.py')==sha(D/'hpolish_v3.py')
        if d!=EAR:
            assert sha(d/'hpolish_v3_1.py')==sha(D/'hpolish_v3_1.py')
            assert sum(' exact ' in s for s in (d/'repeat.log').read_text().splitlines())==21
    for f in ['protocol.sha256','kernel.sha256']:verify(D,f)
    assert sum(r['entries'] for r in files.values())==805
    return files
def inputs():
    proposed={r['id']:r for r in read(P/'curation/audit.tsv')}
    assert set(proposed)==set(IDS)|{'8K85'} and proposed['8K85']['reasons']=='repeat_group'
    for q in load(D/'audit.json'):
        r=proposed[q['id']];assert (r['status']=='PROPOSE')==q['eligible'] and q['release']==r['ordinal1']
    assert {r['id'] for r in proposed.values() if r['status']=='PROPOSE'}==set(Z)
    ranks={(q['id'],int(q['seed'])):q for q in read(P/'matrix.tsv')};assert len(ranks)==15
    atoms=matched=0
    for m in MODELS:
        for r in load(D/f'ranks_{m}.json')['ranks']:
            k,s=r['target'],r['seed'];path=group(F[m],k,s);v=load(path/'meta.json');f=load(path/'features.json')
            a=ranks[k,s];n=v['atoms']
            assert not any(v['template_active'].values()) and v['msa_rows']==1 and v['ref_conf_type']=='rdkit'
            assert f['ref_mask']['sha256']==digest(np.ones(n,dtype=np.int64).tobytes())
            assert f['ref_mask']['shape']==[n] and f['ref_pos']['shape']==[n,3]
            atoms+=n
            expected=dict(atoms=n,n=v['nucleotide_count'],ccd=Z[k]['ccd'],ref_pos=f['ref_pos']['sha256'],ref_mask=f['ref_mask']['sha256'],
                          tape_sha=r['tape_sha'],atom_order_sha=r['order'],input_sha=r['input_sha'],features_sha=r['features'])
            if m=='v2':
                expected.update(rank=r['rank'],rank_score=r['score'],raw_sha=r['raw_sha'],trace_sha=v['trace_sha'])
            for key,z in expected.items():
                assert str(z)==a[key],(k,s,m,key,z,a[key]);matched+=1
    assert atoms==43746
    return matched
def accepted():
    points={(z['target'],z['seed'],z['method'],z['state']):z for z in load(D/'xray_v2.json')}
    src=read(P/'decisions.tsv');assert len(src)==21
    n=0
    for d in src:
        k,s,m=d['id'],int(d['seed']),d['version']
        q=points[k,s,m,'with_rollback'];assert str(q['rank'])==d['rank'] and d['why']==','.join(q['why'])
        assert d['skip']==str(q['skip']) and d['rollback']==str(q['rollback'])
        n+=4
        for t,ver,st in [('raw','raw','raw'),('fixed',m,'fixed_budget'),('accepted',m,'with_rollback')]:
            p=points[k,s,ver,st]
            for w,u in [('nb15','full15'),('nb20','full20'),('narrow','outside_narrow'),('flipped','tetra_fail')]+[(w,w) for w in ['bond_bad','safe','pb_pass','pb_complete','stereo_ok']]:
                assert d[t+'_'+w]==str(p[u]),(k,s,m,t,w,d[t+'_'+w],p[u]);n+=1
    return n
def alternative(q):
    # Independent SciPy fit. Also fit all resolved anchors holding the assignments fixed.
    k,s,m=q['target'],q['seed'],q['base'];r=Z[k];base=F[m]
    path=group(base,k,s)/'raw.npz' if q['state']=='raw' else base/'poses'/k/str(s)/q['method']/(q['state']+'.npz')
    with np.load(checkp(path,q['pose_sha']),allow_pickle=False) as obj:
        x,u=read_model(obj,r,layout(obj,r))
    y,v=reference(k)
    a=sorted((j,i,n) for j,i,n in y if n==("C1'" if specs(r)[j][0]=='r' else 'CA'))
    ex=xyz([x[q['chain_map'][j],i,n] for j,i,n in a]);ey=xyz([y[z] for z in a])
    lig=[u[t['pred']][G[r['ccd']]['perms'][t['perm']]] for t in q['copies']]
    pocket=cdist(ey,np.vstack(v)).min(1)<=10
    out={z:q[z] for z in ('target','seed','rank','base','state','method','lrms','geo2','safe','valid')}
    for name,mask in [('pocket',pocket),('whole',np.ones_like(pocket))]:
        ax,ay=ex[mask],ey[mask];c,d=ax.mean(0),ay.mean(0)
        rot,_=Rotation.align_vectors(ay-d,ax-c)
        vals=[rms(rot.apply(p-c)+d,b) for p,b in zip(lig,v,strict=True)]
        out[name]=vals;out[name+'_hit']=max(vals)<2
        if name=='pocket':
            out['max_abs_error']=max(abs(e-t['lrms']) for e,t in zip(vals,q['copies'],strict=True))
            assert out['max_abs_error']<1.e-6
    return out
def total():
    archives_ok=archives();print(archives_ok);nf=inputs();nm=accepted();print(nf,nm)
    data=sum([load(D/f'xray_{m}.json') for m in MODELS],[]);assert len(data)==114
    a=[alternative(z) for z in data]
    assert all(z['probe_ok'] and z['pb_complete'] for z in data)
    assert all(not z.get(key) for z in load(D/'pairs.json') if z['state']=='with_rollback' and z['method']=='v31'
           for key in ('lost_valid','lost_safe','lost_pb_pass','lost_stereo_ok','introduced_15','introduced_20'))
    for k,n in [('summary',None),('early_summary',135),('early_scores',90),('history_scores',414)]:
        raw=load(D/(k+'.json'));rr=read(D/(k+'.tsv'));assert len(rr)==len(raw) and (not n or len(rr)==n)
    info=dict(archives=archives_ok,matrix=nf,decision_fields=nm,paired=15,mask_total=43746,
              pb_copies=sum(z['pb_count'] for z in data),states=len(data),max_fit_error=max(z['max_abs_error'] for z in a),
              global_hit_changes=sum(z['whole_hit']!=z['geo2'] for z in a))
    print(info)
    table(D/'alignment.tsv',a);put(D/'validation.json',info)
if __name__=='__main__':total()
