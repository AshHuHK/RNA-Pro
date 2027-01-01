from base82 import *
from Bio import Align
def sequence():
    old={z['id']:z['protein'] for z in read(R/'foldbench_w2_manifest.tsv') if z['panel']=='RNP'}
    proteins={**old,**{z['id']:z['protein'] for z in meta().values()}}
    aligner=Align.PairwiseAligner(mode='global',match_score=1,mismatch_score=-1,open_gap_score=-3,extend_gap_score=-.5)
    out=[]
    for z in read(F/'identity.tsv'):
        p,q=proteins[z['id']],proteins[z['other']]
        a=aligner.align(p,q)[0];npairs=0;matching=0
        for (l,u),(i,j) in zip(*a.aligned,strict=True):
            assert u-l==j-i;npairs+=u-l
            matching+=sum(k==m for k,m in zip(p[l:u],q[i:j],strict=True))
        plen=len(p)+len(q)-npairs
        assert matching/max(len(p),len(q))==float(z['global_identity'])
        out.append(dict(**z,matched=matching,columns=plen,aligned_residue_pairs=npairs,identity_columns=matching/plen,
                    denominator_shorter=matching/min(len(p),len(q)),nongap_fraction=matching/npairs))
    print('ID',len(out),max(float(z['global_identity']) for z in out),max(z['identity_columns'] for z in out),sum(z['denominator_shorter']>.25 for z in out))
    tab(D/'identity_check.tsv',out)
def mono():
    vals=[];ids=load(D/'registry.json');ma=read(OM/'eval/pairs.tsv')
    for k,r in ids.items():
        if k[0] not in 'mo':continue
        n=r['name'];b=r['base'];s=r['seed']
        q=load(D/'fold/cases'/k/'summary.json');raw,om,old,new=(q['rows'] if k[0]=='m' else [q['rows'][0],None,*q['rows'][1:]])
        rec=dict(key=k,name=n,base=b,seed=s,raw_sha=raw['pose'],v4_sha=old['pose'])
        if k[0]=='m':
            z=M/'v4/F'/n/str(s)/'polished.cif'
            y,=[t for t in ma if t['input_sha']==raw['pose']];assert y['output_sha']==om['pose']
            for g,h in [('raw',raw),('out',om)]:
                for f in 'safe sugar1 sugar2 sugar3 sugar4 nb20 nb15 flipped link_bad bond_bad probe_clashes'.split():
                    assert int(y[g+'_'+f])==h[f],(k,g,f,h[f],y[g+'_'+f])
                for f in ['r30','c1']:rec[g+'_'+f+'_diff']=abs(float(y[g+'_'+f])-h[f])
            rec['om_sha']=om['pose']
        else:z=E/('hp3_w2_foldbench_'+b)/'cli/outputs'/n/str(s)/'v4_allh/first/polished.cif'
        check(z,old['pose']);vals.append(rec)
    for f in ['raw_r30_diff','raw_c1_diff','out_r30_diff','out_c1_diff']:print(f,max(q.get(f,0) for q in vals))
    tab(D/'mono_cross.tsv',vals)
if __name__=='__main__':sequence();mono()
