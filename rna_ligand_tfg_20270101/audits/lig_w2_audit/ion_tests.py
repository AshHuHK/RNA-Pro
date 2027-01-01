from scoring import *
verify(X,'protocol.sha256')
for p in [I/'v2d2a/RNA_paired',I/'v2d2a/RNA_MG2_paired',I/'v2d2a/RNA_MG2_native']:
    print(gate(p,None)['gate'],'pass')
for k in J:
    ref,ions=ionref(k)
    g,d=ion_physical(ref,L.pts([]),L.pts([v[-1] for v in ions.values()]),J[k]['seq'],'')
    print(k,'ref',g['full20'],g['tetra_fail'],g['outside_narrow'],g['break_link'],g['bond_bad'])
for k in Q:
    r=Q[k];x,u=L.reference(k);z=L.score_frame(x,u,x,u,r['ccd'])
    assert z['lrms']<.001 and z['pli']==1 and z['lddt30']==1
    print(k,'ref self',z['lrms'],z['n_pocket'],z['n_c1'])
